"""TokCap foreground-masked Metric-DPVO-P64 + sparse MoGe-2 visual odometry.

Supports:
  - Tight keypoint-rectangle human foreground mask with skeleton-capsule fallback
  - 15 Hz Stride-2 DPVO-P64 + 1.5 Hz MoGe-2 metric scale anchoring
  - Three explicit odd-frame upsampling modes:
      * causal_extrap (default): 0-frame lookahead constant-velocity SO(3)/translation extrapolation
      * causal_zoh: 0-frame lookahead zero-order hold
      * chunk_interp: chunk-bounded midpoint SLERP/linear interpolation within each [s, s + chunk_size)
        streaming buffer (1-frame / 33.3 ms intra-chunk lookahead; never crosses chunk boundaries)
"""
import argparse
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation, Slerp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from tokcap.paths import setup_paths, env_path, resolve_sequence_record

setup_paths()

LIMBS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15),
    (12, 14), (14, 16), (0, 5), (0, 6),
]


def quat_xyzw_to_mat(q):
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)


def make_tight_kp2d_rect_mask(kp, scale, h, w):
    """Tight human-aspect-ratio foreground mask from 2D ViTPose keypoints."""
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = kp[:, :2] * scale
    valid = kp[:, 2] > 0.20
    if valid.sum() < 3:
        return mask
    vpts = pts[valid]
    x1, y1 = float(vpts[:, 0].min()), float(vpts[:, 1].min())
    x2, y2 = float(vpts[:, 0].max()), float(vpts[:, 1].max())
    bh = max(24.0, y2 - y1)
    px1, px2 = max(0, int(x1 - 0.14 * bh)), min(w, int(x2 + 0.14 * bh))
    py1, py2 = max(0, int(y1 - 0.16 * bh)), min(h, int(y2 + 0.08 * bh))
    if px2 > px1 and py2 > py1:
        area_frac = float((px2 - px1) * (py2 - py1)) / float(h * w)
        if area_frac > 0.62:
            px1, px2 = max(0, int(x1 - 0.06 * bh)), min(w, int(x2 + 0.06 * bh))
            py1, py2 = max(0, int(y1 - 0.08 * bh)), min(h, int(y2 + 0.04 * bh))
        mask[py1:py2, px1:px2] = 1
    return mask


def make_skel_kp2d_mask(kp, scale, h, w):
    """Tight skeleton-capsule foreground mask from 2D ViTPose keypoints."""
    mask = np.zeros((h, w), dtype=np.uint8)
    pts = kp[:, :2] * scale
    valid = kp[:, 2] > 0.25
    if valid.sum() < 3:
        return mask
    vpts = pts[valid]
    body_h = max(20.0, float(vpts[:, 1].max() - vpts[:, 1].min()))
    rad_limb = max(6, int(0.065 * body_h))
    rad_head = max(10, int(0.095 * body_h))
    t_idx = [5, 6, 12, 11]
    if all(valid[i] for i in t_idx):
        cv2.fillConvexPoly(mask, pts[t_idx].astype(np.int32), 1)
    for a, b in LIMBS:
        if valid[a] and valid[b]:
            cv2.line(mask, (int(pts[a, 0]), int(pts[a, 1])), (int(pts[b, 0]), int(pts[b, 1])), 1, thickness=2 * rad_limb)
    head_valid = [i for i in range(5) if valid[i]]
    if head_valid:
        hc = pts[head_valid].mean(axis=0)
        cv2.circle(mask, (int(hc[0]), int(hc[1])), rad_head, 1, -1)
    if mask.mean() > 0.65:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask = cv2.erode(mask, k, iterations=1)
    return mask


def eval_cam_vs_gt(R_pred, C_pred, Rcw_gt, C_gt):
    n = len(R_pred)
    errs, s_locals = [], []
    for s in range(0, max(1, n - 100), 100):
        e = min(n - 1, s + 100)
        if e <= s:
            continue
        rel = (Rcw_gt[s].T @ Rcw_gt[e]).T @ (R_pred[s].T @ R_pred[e])
        errs.append(math.degrees(math.acos(float(((rel.trace() - 1.0) * 0.5).clamp(-1.0, 1.0)))))
        lg = float((C_gt[s + 1 : e + 1] - C_gt[s:e]).norm(dim=-1).sum())
        lp = float((C_pred[s + 1 : e + 1] - C_pred[s:e]).norm(dim=-1).sum())
        if lg > 0.5 and lp > 1e-4:
            s_locals.append(lg / lp)
    plen_gt = float((C_gt[1:] - C_gt[:-1]).norm(dim=-1).sum())
    plen_pr = float((C_pred[1:] - C_pred[:-1]).norm(dim=-1).sum())
    dC_gt = C_gt[1:] - C_gt[:-1]
    dC_pr = C_pred[1:] - C_pred[:-1]
    mask = dC_gt.norm(dim=-1) > 0.02
    cos_d = float(F.cosine_similarity(dC_gt[mask], dC_pr[mask], dim=-1).mean()) if mask.any() else 0.0
    cv = float(np.std(s_locals) / (np.mean(s_locals) + 1e-8)) if len(s_locals) >= 2 else 0.0
    return dict(
        rot_100f_deg=float(np.mean(errs)) if errs else 0.0,
        path_gt_m=plen_gt,
        path_pr_m=plen_pr,
        scale_ratio_gt_over_pr=plen_gt / (plen_pr + 1e-8),
        dir_cos=cos_d,
        scale_cv=cv,
    )


def _sanitize_sub_poses(R_sub, C_sub):
    R_np = R_sub.numpy().copy()
    C_np = C_sub.numpy().copy()
    last_R = np.eye(3, dtype=np.float32)
    last_C = np.zeros(3, dtype=np.float32)
    for i in range(len(R_np)):
        if np.isfinite(R_np[i]).all() and np.isfinite(C_np[i]).all() and abs(np.linalg.det(R_np[i]) - 1.0) < 0.1:
            last_R, last_C = R_np[i], C_np[i]
        else:
            R_np[i], C_np[i] = last_R, last_C
    return R_np, C_np


def _extrapolate_from_pair(R_prev, C_prev, t_prev, R_cur, C_cur, t_cur, t_target):
    step = max(1, int(t_cur - t_prev))
    frac = float(t_target - t_cur) / float(step)
    dR = R_prev.T @ R_cur
    rotvec = Rotation.from_matrix(dR).as_rotvec() * frac
    R_out = (R_cur @ Rotation.from_rotvec(rotvec).as_matrix()).astype(np.float32)
    C_out = (C_cur + frac * (C_cur - C_prev)).astype(np.float32)
    return R_out, C_out


def upsample_poses_causal(R_sub, C_sub, sub_idx, n_full, mode="causal_extrap"):
    """Strictly frame-causal upsampling (0-frame lookahead, uses only keyframes <= t)."""
    R_np, C_np = _sanitize_sub_poses(R_sub, C_sub)
    idx = np.asarray(sub_idx, dtype=np.int64)
    R_full = np.empty((n_full, 3, 3), dtype=np.float32)
    C_full = np.empty((n_full, 3), dtype=np.float32)
    k = 0
    for t in range(n_full):
        while k + 1 < len(idx) and idx[k + 1] <= t:
            k += 1
        dt = t - int(idx[k])
        if dt == 0 or mode == "causal_zoh" or k == 0:
            R_full[t] = R_np[k]
            C_full[t] = C_np[k]
        else:
            R_full[t], C_full[t] = _extrapolate_from_pair(
                R_np[k - 1], C_np[k - 1], idx[k - 1], R_np[k], C_np[k], idx[k], t
            )
    return torch.from_numpy(R_full), torch.from_numpy(C_full)


def upsample_poses_chunk_bounded(R_sub, C_sub, sub_idx, n_full, chunk_size=68):
    """Chunk-bounded Stride-2 midpoint SLERP/linear upsampling.

    Interpolates only between Stride-2 keyframes inside the same chunk [s, s + chunk_size).
    If a frame lies after the last keyframe in its chunk, falls back to causal extrapolation
    so poses never read across a chunk boundary.
    """
    R_np, C_np = _sanitize_sub_poses(R_sub, C_sub)
    idx = np.asarray(sub_idx, dtype=np.int64)
    R_full = np.empty((n_full, 3, 3), dtype=np.float32)
    C_full = np.empty((n_full, 3), dtype=np.float32)
    k = 0
    for t in range(n_full):
        chunk_end = min(n_full, ((t // chunk_size) + 1) * chunk_size)
        while k + 1 < len(idx) and idx[k + 1] <= t:
            k += 1
        if idx[k] == t:
            R_full[t] = R_np[k]
            C_full[t] = C_np[k]
        elif k + 1 < len(idx) and idx[k + 1] < chunk_end:
            t0, t1 = float(idx[k]), float(idx[k + 1])
            frac = (float(t) - t0) / max(1.0, t1 - t0)
            slerp = Slerp([t0, t1], Rotation.from_matrix(np.stack([R_np[k], R_np[k + 1]], axis=0)))
            R_full[t] = slerp([float(t)]).as_matrix()[0].astype(np.float32)
            C_full[t] = ((1.0 - frac) * C_np[k] + frac * C_np[k + 1]).astype(np.float32)
        elif k > 0:
            R_full[t], C_full[t] = _extrapolate_from_pair(
                R_np[k - 1], C_np[k - 1], idx[k - 1], R_np[k], C_np[k], idx[k], t
            )
        else:
            R_full[t] = R_np[k]
            C_full[t] = C_np[k]
    return torch.from_numpy(R_full), torch.from_numpy(C_full)


def resolve_vo_poses_for_chunk(vo_d, n, chunk_size, allow_legacy=False):
    """Return chunk-causality-verified (R_c2w, C_w) of length n for streaming chunk_size.

    - 0-frame causal modes (causal_extrap, causal_zoh) or stride=1 are safe for any chunk_size.
    - chunk_interp caches whose chunk_size differs from inference chunk_size (or whose truncated
      length n would cross frame n) are safely re-upsampled on the fly from saved raw keyframes
      (R_sub, C_sub, sub_idx). If raw keyframes are missing and mismatch occurs, raises ValueError.
    - Legacy stride > 1 caches without upsample_mode metadata raise ValueError unless allow_legacy=True.
    """
    sp = vo_d.get("speed", {}) if isinstance(vo_d, dict) else {}
    mode = sp.get("upsample_mode")
    stride = int(sp.get("stride", 1))
    vo_chunk = sp.get("chunk_size")
    n_full = int(vo_d.get("n_full", len(vo_d["R_c2w"])))

    if stride <= 1 or mode in ("causal_extrap", "causal_zoh"):
        return vo_d["R_c2w"][:n].float(), vo_d["C_w"][:n].float()

    has_raw = all(k in vo_d for k in ("R_sub", "C_sub", "sub_idx"))
    if mode == "chunk_interp":
        trunc_safe = (n >= n_full) or (n % chunk_size == 0) or ((n - 1) % stride == 0)
        if vo_chunk == chunk_size and trunc_safe:
            return vo_d["R_c2w"][:n].float(), vo_d["C_w"][:n].float()
        if has_raw:
            sub_idx = np.asarray(vo_d["sub_idx"], dtype=np.int64)
            keep = sub_idx < n
            R_sub = vo_d["R_sub"][keep]
            C_sub = vo_d["C_sub"][keep]
            return upsample_poses_chunk_bounded(R_sub, C_sub, sub_idx[keep], n, chunk_size=chunk_size)
        raise ValueError(
            f"VO cache uses chunk_interp (chunk_size={vo_chunk}, n_full={n_full}) which is incompatible "
            f"with inference chunk_size={chunk_size} (n={n}) and lacks raw keyframes (R_sub/C_sub/sub_idx) "
            f"for safe re-upsampling. Re-extract VO with tokcap_metric_vo.py or use --upsample-mode causal_extrap."
        )

    if has_raw:
        sub_idx = np.asarray(vo_d["sub_idx"], dtype=np.int64)
        keep = sub_idx < n
        return upsample_poses_causal(vo_d["R_sub"][keep], vo_d["C_sub"][keep], sub_idx[keep], n, mode="causal_extrap")
    if allow_legacy:
        return vo_d["R_c2w"][:n].float(), vo_d["C_w"][:n].float()
    raise ValueError(
        f"VO cache has stride={stride} without upsample_mode metadata or raw keyframes; cannot guarantee "
        f"chunk causality for chunk_size={chunk_size}. Re-extract with tokcap_metric_vo.py or pass --allow-legacy-vo."
    )


def run_metric_dpvo_sequence(
    img_paths,
    kp2d,
    moge,
    dpvo_ckpt,
    dpvo_cfg,
    *,
    mask_fn=make_tight_kp2d_rect_mask,
    patches=64,
    opt_win=8,
    moge_stride=10,
    target_long=480,
    seed=1234,
):
    """Run causal foreground-masked Metric-DPVO-P64 + sparse MoGe-2 on an image list."""
    from dpvo.dpvo import DPVO
    from dpvo.config import cfg
    from dpvo.lietorch import SE3
    from dpvo import altcorr
    from dpvo.net import DIM, coords_grid_with_index

    torch.manual_seed(seed)
    np.random.seed(seed)

    n_frames = len(img_paths)
    raw_imgs = [cv2.imread(str(p)) for p in img_paths]
    H0, W0 = raw_imgs[0].shape[:2]
    scale = float(target_long) / float(max(H0, W0))
    im0 = cv2.resize(raw_imgs[0], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = im0.shape[:2]
    h -= h % 16
    w -= w % 16
    res_imgs = [cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[:h, :w] for im in raw_imgs]
    del raw_imgs

    f_blind = 0.75 * max(H0, W0)
    K = (torch.tensor([f_blind, f_blind, W0 / 2.0, H0 / 2.0], dtype=torch.float32) * scale).cuda()

    cfg_run = cfg.clone()
    cfg_run.merge_from_file(str(dpvo_cfg))
    cfg_run.BUFFER_SIZE = max(4096, n_frames + 128)
    cfg_run.LOOP_CLOSURE = False
    cfg_run.CLASSIC_LOOP_CLOSURE = False
    cfg_run.CENTROID_SEL_STRAT = "GRADIENT_BIAS"
    cfg_run.PATCHES_PER_FRAME = patches
    cfg_run.OPTIMIZATION_WINDOW = opt_win

    slam = DPVO(cfg_run, str(dpvo_ckpt), ht=h, wd=w, viz=False)
    cur_hmask_g = [None]
    orig_patchify = slam.network.patchify

    def masked_forward(images, patches_per_image=patches, disps=None, centroid_sel_strat="GRADIENT_BIAS", return_color=False):
        fmap = orig_patchify.fnet(images) / 4.0
        imap = orig_patchify.inet(images) / 4.0
        b, n, _, fh, fw = fmap.shape
        P = orig_patchify.patch_size
        gray = images.sum(dim=2)
        dx = gray[..., :-1, 1:] - gray[..., :-1, :-1]
        dy = gray[..., 1:, :-1] - gray[..., :-1, :-1]
        g = F.avg_pool2d(torch.sqrt(dx**2 + dy**2), 4, 4)
        if cur_hmask_g[0] is not None:
            gh, gw = g.shape[-2], g.shape[-1]
            g = g.masked_fill(cur_hmask_g[0][:, :, :gh, :gw], -1.0)
        x = torch.randint(1, fw - 1, size=[n, 5 * patches_per_image], device="cuda")
        y = torch.randint(1, fh - 1, size=[n, 5 * patches_per_image], device="cuda")
        coords = torch.stack([x, y], dim=-1).float()
        gv = altcorr.patchify(g[0, :, None], coords, 0).view(n, 5 * patches_per_image)
        ix = torch.argsort(gv, dim=1)
        x = torch.gather(x, 1, ix[:, -patches_per_image:])
        y = torch.gather(y, 1, ix[:, -patches_per_image:])
        coords = torch.stack([x, y], dim=-1).float()
        imap_p = altcorr.patchify(imap[0], coords, 0).view(b, -1, DIM, 1, 1)
        gmap_p = altcorr.patchify(fmap[0], coords, P // 2).view(b, -1, 128, P, P)
        if return_color:
            clr = altcorr.patchify(images[0], 4 * (coords + 0.5), 0).view(b, -1, 3)
        if disps is None:
            disps = torch.ones(b, n, fh, fw, device="cuda")
        grid, _ = coords_grid_with_index(disps, device=fmap.device)
        patches_t = altcorr.patchify(grid[0], coords, P // 2).view(b, -1, 3, P, P)
        index = torch.arange(n, device="cuda").view(n, 1).repeat(1, patches_per_image).reshape(-1)
        if return_color:
            return fmap, gmap_p, imap_p, patches_t, index, clr
        return fmap, gmap_p, imap_p, patches_t, index

    orig_patchify.forward = masked_forward

    ring_imgs, ring_masks = {}, {}
    s_moge_ema = None
    last_moge_t = -999
    moge_calls = 0
    R_list, C_raw_list, C_met_list, s_trace = [], [], [], []
    prev_c_raw = None
    cur_c_metric = torch.zeros(3)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    t_steady = None
    for t, im in enumerate(res_imgs):
        if t == 20:
            torch.cuda.synchronize()
            t_steady = time.perf_counter()
        hm = mask_fn(kp2d[t], scale, h, w)
        hm_t = torch.from_numpy(hm).float().cuda()[None, None]
        cur_hmask_g[0] = F.max_pool2d(hm_t, 4, 4) > 0
        ring_imgs[t] = im
        ring_masks[t] = hm
        if (t - 6) in ring_imgs:
            del ring_imgs[t - 6]
            del ring_masks[t - 6]

        im_t = torch.from_numpy(im).permute(2, 0, 1).cuda()
        slam(t, im_t, K)

        idx_cur = max(0, slam.n - 1)
        pose_cur_c2w = SE3(slam.pg.poses_[idx_cur]).inv().data.cpu().float()
        R_cur = quat_xyzw_to_mat(pose_cur_c2w[3:7].unsqueeze(0))[0]
        C_cur = pose_cur_c2w[:3]

        if slam.is_initialized and (s_moge_ema is None or (t - last_moge_t) >= moge_stride):
            k_pick = None
            for offset in (2, 1, 0):
                ik = idx_cur - offset
                if ik >= 0:
                    ts_k = int(slam.pg.tstamps_[ik])
                    if ts_k in ring_imgs:
                        k_pick = (ik, ts_k)
                        break
            if k_pick is not None:
                ik, ts_k = k_pick
                im_k = ring_imgs[ts_k]
                rgb_k = torch.from_numpy(im_k[:, :, ::-1].copy()).permute(2, 0, 1).float().cuda() / 255.0
                mout = moge.infer(rgb_k, resolution_level=0, use_fp16=True)
                moge_calls += 1
                depth_m = mout["depth"]
                mask_m = mout["mask"].bool() & (torch.from_numpy(ring_masks[ts_k]).cuda() == 0)

                P_c = slam.pg.patches_[ik, :, :, 1, 1]
                px = (4.0 * (P_c[:, 0] + 0.5)).long().clamp(0, w - 1)
                py = (4.0 * (P_c[:, 1] + 0.5)).long().clamp(0, h - 1)
                disp_vo = P_c[:, 2].float()
                z_m = depth_m[py, px].float()
                vm = mask_m[py, px] & torch.isfinite(z_m) & (z_m > 0.5) & (z_m < 35.0) & (disp_vo > 1e-4) & (disp_vo < 20.0)
                if int(vm.sum()) >= 12:
                    s_inst = float(np.median((z_m[vm] * disp_vo[vm]).cpu().numpy()))
                    if 0.02 < s_inst < 100.0:
                        if s_moge_ema is None:
                            s_moge_ema = s_inst
                        else:
                            s_clamped = max(0.5 * s_moge_ema, min(2.0 * s_moge_ema, s_inst))
                            s_moge_ema = math.exp(0.60 * math.log(s_moge_ema) + 0.40 * math.log(s_clamped))
                        last_moge_t = t

        s_use = s_moge_ema if s_moge_ema is not None else 1.0
        s_trace.append(float(s_use))
        if prev_c_raw is not None:
            step_a = s_use * (C_cur - prev_c_raw)
            sn = float(step_a.norm())
            if sn > 0.25:
                step_a = step_a * (0.25 / sn)
            cur_c_metric = cur_c_metric + step_a
        prev_c_raw = C_cur.clone()
        R_list.append(R_cur)
        C_raw_list.append(C_cur)
        C_met_list.append(cur_c_metric.clone())

    torch.cuda.synchronize()
    t_end = time.perf_counter()
    dt_all = t_end - t_start
    dt_steady = (t_end - t_steady) if t_steady is not None else dt_all
    n_steady = (n_frames - 20) if t_steady is not None else n_frames
    fps_steady = n_steady / dt_steady
    vram_mb = torch.cuda.max_memory_allocated() / 1e6

    R_all = torch.stack(R_list)
    C_raw = torch.stack(C_raw_list)
    C_met = torch.stack(C_met_list)
    r0 = R_all[0].clone()
    R_all = r0.T @ R_all
    C_raw = torch.einsum("ij,tj->ti", r0.T, C_raw - C_raw[0])
    C_met = torch.einsum("ij,tj->ti", r0.T, C_met - C_met[0])

    del slam
    torch.cuda.empty_cache()
    return R_all, C_met, C_raw, torch.tensor(s_trace), dict(
        n_frames=n_frames,
        res_hw=[h, w],
        moge_calls=moge_calls,
        fps_all=round(n_frames / dt_all, 2),
        fps_steady=round(fps_steady, 2),
        ms_steady=round(1000.0 / fps_steady, 2),
        peak_vram_mb=round(vram_mb, 1),
    )


def main():
    ap = argparse.ArgumentParser(description="TokCap 15 Hz Stride-2 Metric-DPVO-P64 + 1.5 Hz MoGe-2 extraction")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--start-idx", type=int, default=0)
    ap.add_argument("--end-idx", type=int, default=39)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--patches", type=int, default=64)
    ap.add_argument("--moge-stride", type=int, default=10)
    ap.add_argument("--chunk-size", type=int, default=68, help="Streaming chunk size for chunk_interp boundary guard")
    ap.add_argument("--mask-mode", type=str, default="tightrect", choices=("tightrect", "skelmask"))
    ap.add_argument(
        "--upsample-mode",
        type=str,
        default="causal_extrap",
        choices=("causal_extrap", "causal_zoh", "chunk_interp"),
        help="Odd-frame upsampling: causal_extrap/causal_zoh (0-frame lookahead) or chunk_interp (chunk-bounded).",
    )
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    torch.set_grad_enabled(False)

    dpvo_repo = env_path("TOKCAP_DPVO_REPO", "third_party/DPVO")
    dpvo_ckpt = env_path("TOKCAP_DPVO_CKPT", "checkpoints/dpvo/dpvo.pth")
    dpvo_cfg = dpvo_repo / "config/default.yaml"
    moge_ckpt = env_path("TOKCAP_MOGE2_CKPT", required=True)
    emdb_root = env_path("TOKCAP_EMDB_DIR", required=True)
    emdb_labels_p = env_path("TOKCAP_EMDB_LABELS", required=True)
    test_data_dir = env_path("TOKCAP_TEST_DATA", required=True)

    mode_tag = f"chunk_interp_b{args.chunk_size}" if args.upsample_mode == "chunk_interp" else args.upsample_mode
    default_out = f"outputs/vo/metric_dpvo_s{args.stride}_{args.mask_mode}_{mode_tag}"
    out_dir = Path(args.out_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from moge.model.v2 import MoGeModel as MoGeV2
    moge = MoGeV2.from_pretrained(str(moge_ckpt)).cuda().eval()
    labels = torch.load(emdb_labels_p, map_location="cpu", mmap=True, weights_only=False)
    emdb_keys = sorted([p.stem.split("__", 1)[1] for p in test_data_dir.glob("EMDB__*.pt")])
    shard = emdb_keys[args.start_idx : args.end_idx]
    mask_fn = make_tight_kp2d_rect_mask if args.mask_mode == "tightrect" else make_skel_kp2d_mask

    t0_all = time.time()
    for idx, key in enumerate(shard):
        out_pt = out_dir / f"{key}.pt"
        if out_pt.exists():
            cached_sp = torch.load(out_pt, map_location="cpu", weights_only=False).get("speed", {})
            same_cfg = (
                cached_sp.get("stride") == args.stride
                and cached_sp.get("mask_mode") == args.mask_mode
                and cached_sp.get("upsample_mode") == args.upsample_mode
                and (args.upsample_mode != "chunk_interp" or cached_sp.get("chunk_size") == args.chunk_size)
            )
            if same_cfg:
                continue
        subj, seq = key.split("_", 1)
        seq_dir = emdb_root / subj / seq / "images"
        img_paths = sorted(seq_dir.glob("*.jpg")) or sorted(seq_dir.glob("*.png"))
        kp2d = labels[key]["kp2d"].float().numpy()
        n_full = len(img_paths)
        sub_idx = list(range(0, n_full, args.stride))
        sub_paths = [img_paths[i] for i in sub_idx]
        sub_kp = kp2d[sub_idx]

        R_sub, C_sub, _, s_tr, sp = run_metric_dpvo_sequence(
            sub_paths,
            sub_kp,
            moge,
            dpvo_ckpt,
            dpvo_cfg,
            mask_fn=mask_fn,
            patches=args.patches,
            opt_win=8,
            target_long=480,
            moge_stride=args.moge_stride,
        )
        if args.upsample_mode == "chunk_interp":
            R_full, C_full = upsample_poses_chunk_bounded(R_sub, C_sub, sub_idx, n_full, chunk_size=args.chunk_size)
        else:
            R_full, C_full = upsample_poses_causal(R_sub, C_sub, sub_idx, n_full, mode=args.upsample_mode)

        eff_ms = sp["ms_steady"] / args.stride
        eff_fps = 1000.0 / eff_ms
        sp_eff = dict(sp)
        sp_eff.update(
            ms_steady=round(eff_ms, 2),
            fps_steady=round(eff_fps, 2),
            stride=args.stride,
            mask_mode=args.mask_mode,
            upsample_mode=args.upsample_mode,
            chunk_size=args.chunk_size,
        )

        diag = {}
        row_p = test_data_dir / f"EMDB__{key}.pt"
        if row_p.exists():
            row = torch.load(row_p, map_location="cpu", weights_only=False)
            rec = resolve_sequence_record(row, base_dir=test_data_dir, required_keys=("T_w2c",))
            if rec is not None and "T_w2c" in rec:
                Rwc_gt = rec["T_w2c"][:, :3, :3].float()
                twc_gt = rec["T_w2c"][:, :3, 3].float()
                Rcw_gt = Rwc_gt.mT
                C_gt = -torch.einsum("tij,tj->ti", Rcw_gt, twc_gt)
                r0g, c0g = Rcw_gt[0].clone(), C_gt[0].clone()
                Rcw_gt = r0g.T @ Rcw_gt
                C_gt = torch.einsum("ij,tj->ti", r0g.T, C_gt - c0g)
                diag = eval_cam_vs_gt(R_full, C_full, Rcw_gt, C_gt)

        torch.save({
            "R_c2w": R_full,
            "C_w": C_full,
            "R_sub": R_sub,
            "C_sub": C_sub,
            "sub_idx": torch.tensor(sub_idx, dtype=torch.int64),
            "n_full": int(n_full),
            "speed": sp_eff,
            "diag": diag,
            "scale_trace": s_tr,
        }, out_pt)
        if args.verbose and diag:
            print(
                f"[VO {idx+1:2d}/{len(shard)}] {key:30s} | {eff_fps:5.1f} FPS | "
                f"rot100={diag['rot_100f_deg']:5.2f} cos={diag['dir_cos']:.3f} ratio={diag['scale_ratio_gt_over_pr']:.3f}",
                flush=True,
            )
        else:
            print(f"[VO {idx+1:2d}/{len(shard)}] {key:30s} | {eff_fps:5.1f} FPS ({args.upsample_mode})", flush=True)
    print(f"[VO] Done {len(shard)} sequences in {time.time() - t0_all:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
