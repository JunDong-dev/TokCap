"""Causal world-grounding, smoothing, token commitment, and SMPL-X -> SMPL helpers for TokCap."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from pytorch3d.transforms import matrix_to_quaternion, quaternion_to_matrix
from tokcap_stage2 import AUX_GROUPS


def normalize_kp2d_to_bbox(kp2d_px, bbx_xys):
    cx = bbx_xys[:, 0:1]
    cy = bbx_xys[:, 1:2]
    s = bbx_xys[:, 2:3].clamp_min(1.0)
    out = kp2d_px.clone().float()
    out[..., 0] = (kp2d_px[..., 0] - cx) / s
    out[..., 1] = (kp2d_px[..., 1] - cy) / s
    return out


def _rodrigues_np(w):
    theta = np.linalg.norm(w)
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64)
    k = w / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def rotation_6d_to_so3(values):
    """Gram-Schmidt with deterministic SO(3) completion for collinear 6D inputs."""
    first = F.normalize(values[..., :3].float(), dim=-1, eps=1e-6)
    first_norm = values[..., :3].float().norm(dim=-1, keepdim=True)
    default = torch.zeros_like(first)
    default[..., 0] = 1
    first = torch.where(first_norm > 1e-6, first, default)
    second = values[..., 3:].float()
    residual = second - (first * second).sum(-1, keepdim=True) * first
    degenerate = residual.norm(dim=-1, keepdim=True) < 1e-5
    axis = F.one_hot(first.abs().argmin(-1), 3).to(first)
    fallback = axis - (axis * first).sum(-1, keepdim=True) * first
    residual = torch.where(degenerate, fallback, residual)
    second = F.normalize(residual, dim=-1, eps=1e-6)
    return torch.stack((first, second, torch.cross(first, second, dim=-1)), -2), degenerate[..., 0]


def causal_so3_ema(R_seq, alpha=0.32):
    """Strictly causal unit-quaternion exponential moving average on SO(3)."""
    if alpha >= 0.999 or len(R_seq) <= 1:
        return R_seq
    q = matrix_to_quaternion(R_seq.float())
    out = [q[0]]
    for t in range(1, len(q)):
        qt = q[t]
        qp = out[-1]
        if float((qt * qp).sum()) < 0.0:
            qt = -qt
        qn = alpha * qt + (1.0 - alpha) * qp
        out.append(qn / qn.norm().clamp_min(1e-8))
    return quaternion_to_matrix(torch.stack(out, dim=0))


def causal_running_mean(x, valid_mask=None):
    """Strictly causal running mean over frames <= t (optionally masked by valid_mask)."""
    n = len(x)
    denom_all = torch.arange(1, n + 1, device=x.device, dtype=x.dtype).view(-1, *([1] * (x.ndim - 1)))
    fallback = x.cumsum(dim=0) / denom_all
    if valid_mask is None:
        return fallback
    m = valid_mask.to(device=x.device, dtype=x.dtype).view(-1, *([1] * (x.ndim - 1)))
    cnt = m.cumsum(dim=0)
    return torch.where(cnt > 0, (x * m).cumsum(dim=0) / cnt.clamp_min(1.0), fallback)


def apply_rigid_from_joints(verts, j_src, j_dst):
    """Transfer per-frame 6-DoF rigid correction from aligned joints to mesh vertices."""
    N = len(verts)
    p0 = j_src[:, :1].double()
    p1 = j_dst[:, :1].double()
    A = j_src.double() - p0
    B = j_dst.double() - p1
    H = torch.einsum("tji,tjk->tik", A, B)
    U, _, Vh = torch.linalg.svd(H)
    R = Vh.mT @ U.mT
    det = torch.det(R)
    neg = det < 0
    if neg.any():
        Vh2 = Vh.clone()
        Vh2[neg, -1, :] *= -1
        R = Vh2.mT @ U.mT
    return (torch.einsum("tij,tvj->tvi", R, verts.double() - p0) + p1).float()


def render_smplx2smpl_local(body_smplx, mapping, pose63, betas):
    """Render neutral SMPL-X mesh and project to 6,890-vertex SMPL topology."""
    b = len(pose63)
    dev = pose63.device
    out = body_smplx(
        global_orient=torch.zeros(b, 3, device=dev),
        body_pose=pose63,
        betas=betas,
        left_hand_pose=torch.zeros(b, 45, device=dev),
        right_hand_pose=torch.zeros(b, 45, device=dev),
        jaw_pose=torch.zeros(b, 3, device=dev),
        leye_pose=torch.zeros(b, 3, device=dev),
        reye_pose=torch.zeros(b, 3, device=dev),
        expression=torch.zeros(b, 10, device=dev),
        transl=torch.zeros(b, 3, device=dev),
    )
    vx = out.vertices.float()
    vs = torch.einsum("sv,bvc->bsc", mapping.to_dense(), vx)
    return vs


def apply_causal_moge_height_anchor(bt_causal, fk, moge_entry, n, gain=1.0, ref_scale=1.08, clamp_lo=-1.8, clamp_hi=0.0):
    """Strictly causal torso-height anchoring of SMPL-X beta[0] from 1.5 Hz MoGe-2 depth."""
    frames = moge_entry["frames"]
    vals = moge_entry.get("torso_m", moge_entry.get("h_torso"))
    if vals is None or len(frames) == 0:
        return bt_causal
    eye22 = torch.eye(3).view(1, 1, 1, 3, 3).expand(1, 1, 22, 3, 3)
    j0 = fk(eye22, torch.zeros(1, 10))[0, 0]
    j1 = fk(eye22, torch.tensor([[1.0] + [0.0] * 9]))[0, 0]

    def _torso(j):
        sh = 0.5 * (j[16] + j[17])
        hp = 0.5 * (j[1] + j[2])
        return float((sh - hp).norm())

    t0 = _torso(j0)
    slope = _torso(j1) - t0
    obs = {int(f): float(v) for f, v in zip(frames, vals) if np.isfinite(v) and 0.28 < v < 0.78}
    out = bt_causal.clone()
    seen = []
    for t in range(n):
        if t in obs:
            seen.append(obs[t])
        if len(seen) >= 2:
            h_med = float(np.median(seen)) / ref_scale
            beta0_moge = float(np.clip((h_med - t0) / slope, clamp_lo, clamp_hi))
            w_m = gain * min(1.0, len(seen) / 5.0)
            out[t, 0] = (1.0 - w_m) * out[t, 0] + w_m * beta0_moge
    return out


def causal_6dof_pnp(j24_c, pcliff, kpt_ray, lam_w=0.12, lam_xy=0.05, lam_z=0.30, ema_w=0.25, ema_t=0.30, max_w=0.30):
    """Causal 2-iteration damped Gauss-Newton 6-DoF image-plane alignment."""
    COCO_IDX = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    SMPL_I = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]
    T0 = j24_c[:, 0].numpy().astype(np.float64)
    Q0 = (j24_c[:, SMPL_I] - j24_c[:, :1]).numpy().astype(np.float64)
    pc = pcliff.numpy().astype(np.float64)
    kp = kpt_ray[:, COCO_IDX].numpy().astype(np.float64)
    N = len(T0)
    w_out = np.zeros((N, 3), dtype=np.float64)
    t_out = np.zeros((N, 3), dtype=np.float64)
    w_ema = np.zeros(3, dtype=np.float64)
    t_ema = np.zeros(3, dtype=np.float64)
    P_prior = np.diag([lam_xy, lam_xy, lam_z, lam_w, lam_w, lam_w])

    for t in range(N):
        conf = kp[t, :, 2]
        ok = (conf > 0.4) & np.isfinite(kp[t, :, :2]).all(-1) & (np.abs(kp[t, :, :2]) < 1.0).all(-1)
        if ok.sum() >= 5 and pc[t, 2] > 0.02 and T0[t, 2] > 0.35:
            u_r = pc[t, 0] + kp[t, ok, 0] * pc[t, 2]
            v_r = pc[t, 1] + kp[t, ok, 1] * pc[t, 2]
            wt = np.clip(conf[ok], 0.0, 1.0)
            q = Q0[t, ok]
            inv_s = 1.0 / max(0.05, T0[t, 2] * pc[t, 2])
            sw = np.sqrt(wt) * inv_s
            M = int(ok.sum())
            dt = np.zeros(3, dtype=np.float64)
            dw = np.zeros(3, dtype=np.float64)
            for it in range(2):
                R = _rodrigues_np(dw)
                qr = q @ R.T
                X = qr[:, 0] + T0[t, 0] + dt[0]
                Y = qr[:, 1] + T0[t, 1] + dt[1]
                Z = np.maximum(0.25, qr[:, 2] + T0[t, 2] + dt[2])
                J = np.zeros((2 * M, 6), dtype=np.float64)
                b = np.zeros(2 * M, dtype=np.float64)
                J[0::2, 0] = 1.0
                J[0::2, 2] = -u_r
                J[0::2, 3] = -u_r * qr[:, 1]
                J[0::2, 4] = qr[:, 2] + u_r * qr[:, 0]
                J[0::2, 5] = -qr[:, 1]
                b[0::2] = u_r * Z - X
                J[1::2, 1] = 1.0
                J[1::2, 2] = -v_r
                J[1::2, 3] = -qr[:, 2] - v_r * qr[:, 1]
                J[1::2, 4] = v_r * qr[:, 0]
                J[1::2, 5] = qr[:, 0]
                b[1::2] = v_r * Z - Y
                Js = J * sw[:, None].repeat(2, axis=0)
                bs = b * sw.repeat(2)
                if it == 1:
                    res = np.abs(bs)
                    rw = np.where(res > 0.08, 0.08 / np.maximum(res, 1e-6), 1.0)
                    Js = Js * np.sqrt(rw)[:, None]
                    bs = bs * np.sqrt(rw)
                x_cur = np.concatenate([dt, dw])
                H = Js.T @ Js + P_prior
                g = Js.T @ bs - P_prior @ x_cur
                step = np.linalg.solve(H, g)
                dt = np.clip(dt + step[:3], -0.45, 0.45)
                dw = np.clip(dw + step[3:], -max_w, max_w)
            t_sol, w_sol = dt, dw
        else:
            t_sol, w_sol = t_ema, w_ema
        t_ema = t_sol if t == 0 else (ema_t * t_sol + (1.0 - ema_t) * t_ema)
        w_ema = w_sol if t == 0 else (ema_w * w_sol + (1.0 - ema_w) * w_ema)
        t_out[t] = t_ema
        w_out[t] = w_ema

    j_np = j24_c.numpy().astype(np.float64)
    out = np.empty_like(j_np)
    for t in range(N):
        R = _rodrigues_np(w_out[t])
        p = j_np[t, 0]
        out[t] = (j_np[t] - p) @ R.T + p + t_out[t]
    return torch.from_numpy(out).float()


def calibrate_causal_foot_contact(
    j24c, extR, extC,
    mode="1C",
    gamma=0.99,
    damp=0.15,
    cos_thr=0.60,
    df_min=0.004,
    loc_thr=0.005,
    f_vel_scale=0.040,
    f_vel_damp=0.025,
    s_min=0.40,
    s_max=2.20,
    max_dc_damp=0.08,
):
    """Strictly causal gait-gated foot-contact camera scale calibration (Smart 1C)."""
    n = len(j24c)
    if n < 2:
        return torch.einsum("tij,tkj->tki", extR, j24c) + extC[:, None]

    j24c_f = j24c.float()
    extR_f = extR.float()
    extC_f = extC.float()
    dC_raw = torch.zeros_like(extC_f)
    dC_raw[1:] = extC_f[1:] - extC_f[:-1]

    foot_idx = [7, 8, 10, 11]
    j_rot = torch.einsum("tij,tkj->tki", extR_f, j24c_f)
    f_loc = j_rot[:, foot_idx, :] - j_rot[:, 0:1, :]

    s_ema = 1.0
    C_cal = torch.zeros_like(extC_f)
    C_cal[0] = extC_f[0]

    for t in range(1, n):
        dc = dC_raw[t]
        dc_norm = float(dc.norm())
        df_rot = j_rot[t, foot_idx] - j_rot[t - 1, foot_idx]
        df_loc = f_loc[t] - f_loc[t - 1]
        pred_f_vel = (df_rot + s_ema * dc[None]).norm(dim=-1)
        best_f = int(pred_f_vel.argmin())
        f_vel = float(pred_f_vel[best_f])

        df_b = df_rot[best_f]
        df_norm = float(df_b.norm())
        loc_norm = float(df_loc[best_f].norm())
        cos_anti = (
            float(-(df_b * dc).sum() / (df_norm * dc_norm + 1e-8))
            if (df_norm > 1e-6 and dc_norm > 1e-6)
            else -1.0
        )

        is_planted_moving = (
            dc_norm > 0.008
            and df_norm > df_min
            and cos_anti > cos_thr
            and loc_norm > loc_thr
        )

        if is_planted_moving and f_vel < f_vel_scale:
            s_inst = float(-(df_b * dc).sum() / (dc.square().sum() + 1e-8))
            if s_min <= s_inst <= s_max:
                s_ema = gamma * s_ema + (1.0 - gamma) * s_inst

        step_c = s_ema * dc
        if mode == "1C" and damp > 0.0 and f_vel < f_vel_damp and dc_norm < max_dc_damp:
            if dc_norm <= 0.008 or is_planted_moving:
                f_slip = df_b + step_c
                step_c = step_c - damp * f_slip

        C_cal[t] = C_cal[t - 1] + step_c

    return j_rot + C_cal[:, None]


@torch.no_grad()
def commit_round_aux(logits, ids, write, round_index, levels_map, total_rounds=3):
    """Confidence-ranked non-rewriting multi-round Stage 2 token commitment."""
    out = {g: ids[g].clone() for g in AUX_GROUPS}
    write_counts = write.sum(dim=1)
    dev = write.device
    for g in AUX_GROUPS:
        lv = torch.tensor(levels_map[g], device=dev)
        max_b = logits[g].shape[-1]
        vbin = torch.arange(max_b, device=dev)[None] < lv[:, None]
        masked_lg = logits[g].float().masked_fill(~vbin[None, None], -1e9)
        probs = masked_lg.softmax(dim=-1)
        conf = probs.amax(dim=-1).mean(dim=-1)
        pred = masked_lg.argmax(dim=-1)
        empty = ids[g].lt(0).any(dim=-1) & write
        for b in range(write.shape[0]):
            n_tot = int(write_counts[b])
            if n_tot == 0:
                continue
            target_done = math.ceil(n_tot * (round_index + 1) / float(total_rounds))
            prev_done = math.ceil(n_tot * round_index / float(total_rounds))
            k = target_done - prev_done
            if k <= 0:
                continue
            cand = torch.where(empty[b])[0]
            if len(cand) == 0:
                continue
            k = min(k, len(cand))
            scores = conf[b, cand]
            top_idx = cand[torch.topk(scores, k=k, largest=True).indices]
            out[g][b, top_idx] = pred[b, top_idx]
    return out


def compute_backward_cam_angvel(R_w2c: torch.Tensor):
    """Strictly causal backward camera angular velocity (t-1 -> t) from R_w2c [F, 3, 3]."""
    from pytorch3d.transforms import matrix_to_rotation_6d

    f = int(R_w2c.shape[0])
    dev = R_w2c.device
    pang = torch.zeros((f, 6), dtype=torch.float32, device=dev)
    avail = torch.zeros(f, dtype=torch.bool, device=dev)
    if f > 0:
        pang[0] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
    if f > 1:
        rel = R_w2c[1:].float() @ R_w2c[:-1].float().transpose(-1, -2)
        ang = matrix_to_rotation_6d(rel)
        fin = torch.isfinite(ang).all(-1)
        pang[1:] = torch.nan_to_num(ang).clamp(-2.0, 2.0)
        avail[1:] = fin
    return pang, avail
