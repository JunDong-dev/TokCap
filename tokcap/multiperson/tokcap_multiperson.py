"""TokCap Multi-Person Real-Time World-Grounded Motion Capture Demo.

Reuses the exact single-person TokCap weights (TokCapTokenizer, TokCapStage1,
TokCapStage2, and CameraHMRFrontend) across batched active tracks alongside
shared in-process O(1) Metric-DPVO-P64 + sparse MoGe-2 visual odometry.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch
import torch.nn.functional as F
from pytorch3d.transforms import matrix_to_axis_angle

torch.set_grad_enabled(False)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from tokcap.paths import setup_paths, env_path, resolve_ckpt_path

setup_paths()

from camerahmr_frontend import CameraHMRFrontend
from tokcap_tokenizer import TokCapTokenizer
from tokcap_stage1 import TokCapStage1
from tokcap_stage2 import AUX_GROUPS, TokCapStage2, ResidualAxisAngleRootCodec, ResidualBetaCodec
from tokcap_translation import TokCapTranslationCodec, integrate_decoded_features
from tokcap_world import (
    rotation_6d_to_so3,
    causal_so3_ema,
    causal_running_mean,
    render_smplx2smpl_local,
    commit_round_aux,
    compute_backward_cam_angvel,
)
from tokcap_metric_vo import quat_xyzw_to_mat, make_tight_kp2d_rect_mask, make_skel_kp2d_mask

COCO_IDX = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
SMPL_IDX = [16, 17, 18, 19, 20, 21, 1, 2, 4, 5, 7, 8]


def load_frames(input_path, max_frames=300, stride=1):
    p = Path(input_path)
    frames_bgr = []
    fps = 30.0
    if p.is_dir():
        imgs = sorted(p.glob("*.jpg")) or sorted(p.glob("*.png"))
        for im_p in imgs[::stride][:max_frames]:
            im = cv2.imread(str(im_p))
            if im is not None:
                frames_bgr.append(im)
    else:
        cap = cv2.VideoCapture(str(p))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0) / stride
        idx = 0
        while len(frames_bgr) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                frames_bgr.append(fr)
            idx += 1
        cap.release()
    assert len(frames_bgr) > 0, f"No frames loaded from {input_path}"
    return frames_bgr, fps


def crop_256x192(img_rgb, cx, cy, scale_px):
    s = max(float(scale_px), 1.0)
    src = np.array([[cx, cy], [cx + s * 0.5, cy], [cx, cy + s * 0.5]], dtype=np.float32)
    dst = np.array([[96.0, 128.0], [96.0 + 128.0, 128.0], [96.0, 128.0 + 128.0]], dtype=np.float32)
    M = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(img_rgb, M, (192, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def bbx_xyxy_to_xys(bx, enlarge=1.2):
    x1, y1, x2, y2 = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    s = max(x2 - x1, y2 - y1, 1.0) * enlarge
    return np.array([cx, cy, s], dtype=np.float32)


def build_proj17(kp2d_pix):
    """Build bbox-normalized 17-joint keypoints from pixel coordinates [L, 17, 3]."""
    L = kp2d_pix.shape[0]
    out = torch.zeros((L, 17, 3), dtype=torch.float32)
    for t in range(L):
        xy = kp2d_pix[t, :, :2].float()
        cf = kp2d_pix[t, :, 2].float()
        ok = cf > 0.1
        if ok.sum() >= 2:
            x1, y1 = xy[ok].min(dim=0).values
            x2, y2 = xy[ok].max(dim=0).values
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            sc = max(float(x2 - x1), float(y2 - y1), 1.0) * 1.2
            out[t, :, 0] = ((xy[:, 0] - cx) / sc).clamp(-2.0, 2.0)
            out[t, :, 1] = ((xy[:, 1] - cy) / sc).clamp(-2.0, 2.0)
            out[t, :, 2] = cf.clamp(0.0, 1.0)
    out[:, 1:5, 2] = 0.0
    return out


def make_multiperson_adaptive_mask(kp_list_t, valid_list_t, scale, h, w):
    """Union tight-rect mask across active persons with skeleton-capsule fallback on crowded frames."""
    mask_rect = np.zeros((h, w), dtype=np.uint8)
    for n, ok in enumerate(valid_list_t):
        if ok:
            mask_rect |= make_tight_kp2d_rect_mask(kp_list_t[n], scale, h, w)
    if mask_rect.mean() <= 0.55:
        return mask_rect, "rect"
    mask_skel = np.zeros((h, w), dtype=np.uint8)
    for n, ok in enumerate(valid_list_t):
        if ok:
            mask_skel |= make_skel_kp2d_mask(kp_list_t[n], scale, h, w)
    if mask_skel.mean() > 0.65:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        mask_skel = cv2.erode(mask_skel, k, iterations=1)
    return mask_skel, "skel_fallback"


def run_multiperson_metric_dpvo(
    frames_bgr, kp2d_all, valid_all, moge, dpvo_ckpt, dpvo_cfg,
    patches=64, opt_win=8, moge_stride=15, target_long=480, seed=1234,
):
    """Shared O(1) Metric-DPVO-P64 + sparse MoGe-2 using union foreground masks across all subjects."""
    from dpvo.dpvo import DPVO
    from dpvo.config import cfg
    from dpvo.lietorch import SE3
    from dpvo import altcorr
    from dpvo.net import DIM, coords_grid_with_index

    torch.manual_seed(seed)
    np.random.seed(seed)

    T = len(frames_bgr)
    H0, W0 = frames_bgr[0].shape[:2]
    scale = float(target_long) / float(max(H0, W0))
    im0 = cv2.resize(frames_bgr[0], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = im0.shape[:2]
    h -= h % 16
    w -= w % 16
    res_imgs = [cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)[:h, :w] for im in frames_bgr]

    f_blind = 0.75 * max(H0, W0)
    K = (torch.tensor([f_blind, f_blind, W0 / 2.0, H0 / 2.0], dtype=torch.float32) * scale).cuda()

    cfg_run = cfg.clone()
    cfg_run.merge_from_file(str(dpvo_cfg))
    cfg_run.BUFFER_SIZE = max(4096, T + 128)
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
    fallback_count = 0
    R_list, C_met_list = [], []
    prev_c_raw = None
    cur_c_metric = torch.zeros(3)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for t, im in enumerate(res_imgs):
        hm, mtype = make_multiperson_adaptive_mask(kp2d_all[:, t], valid_all[:, t], scale, h, w)
        if mtype == "skel_fallback":
            fallback_count += 1
        hm_t = torch.from_numpy(hm).float().cuda()[None, None]
        cur_hmask_g[0] = F.max_pool2d(hm_t, 4, 4) > 0
        ring_imgs[t] = im
        ring_masks[t] = hm
        if (t - 6) in ring_imgs:
            del ring_imgs[t - 6]
            del ring_masks[t - 6]

        slam(t, torch.from_numpy(im).permute(2, 0, 1).cuda(), K)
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
        if prev_c_raw is not None:
            step_a = s_use * (C_cur - prev_c_raw)
            sn = float(step_a.norm())
            if sn > 0.25:
                step_a = step_a * (0.25 / sn)
            cur_c_metric = cur_c_metric + step_a
        prev_c_raw = C_cur.clone()
        R_list.append(R_cur)
        C_met_list.append(cur_c_metric.clone())

    torch.cuda.synchronize()
    vo_dt = time.perf_counter() - t0
    R_all = torch.stack(R_list)
    C_met = torch.stack(C_met_list)
    r0 = R_all[0].clone()
    R_all = r0.T @ R_all
    C_met = torch.einsum("ij,tj->ti", r0.T, C_met - C_met[0])
    del slam
    torch.cuda.empty_cache()

    return R_all, C_met, dict(
        vo_ms_per_frame=round(1000.0 * vo_dt / T, 2),
        vo_fps=round(T / vo_dt, 2),
        moge_calls=moge_calls,
        skel_fallbacks=fallback_count,
        scale_final=round(float(s_moge_ema or 1.0), 3),
    )


@torch.inference_mode()
def run_batched_multiperson_tokcap(
    stage1, stage2, tok, cond_s1_batch, cond_s2_batch, jump_reset, device,
    *, block_new=16, hist_len_max=24, s2_rounds=3, fixed_win=40,
):
    """Batched [B=N, W] chunked causal TokCap inference across all active subjects."""
    B, T = cond_s1_batch["frame_valid"].shape
    blk = stage1.block
    levels_map = stage2.levels

    ids_b = torch.full((B, T, stage1.num_axes), stage1.mask_id, dtype=torch.long, device=device)
    lg_b = torch.zeros((B, T, stage1.num_axes, stage1.max_level), dtype=torch.float32, device=device)
    rm_all = torch.zeros((B, T, 21, 3, 3), dtype=torch.float32, device=device)
    dec_halo = (sum(tok.dec_dilations) + 2) * tok.block
    aux_hard = {g: torch.full((B, T, len(levels_map[g])), -1, dtype=torch.long, device=device) for g in AUX_GROUPS}
    lg_r = torch.zeros((B, T, len(levels_map["root"]), max(levels_map["root"])), dtype=torch.float32, device=device)
    lg_t = torch.zeros((B, T, len(levels_map["trans"]), max(levels_map["trans"])), dtype=torch.float32, device=device)
    lg_beta = torch.zeros((B, T, len(levels_map["beta"]), max(levels_map["beta"])), dtype=torch.float32, device=device)
    pr_r6 = torch.zeros((B, T, 6), dtype=torch.float32, device=device)
    pr_beta = torch.zeros((B, T, 10), dtype=torch.float32, device=device)

    win_cap = fixed_win if fixed_win is not None else (hist_len_max + block_new)
    s = 0
    while s < T:
        e = min(T, s + block_new)
        hl = min(s, hist_len_max)
        if hl > 0:
            hl = (hl // blk) * blk
        ws = s - hl
        wl = e - ws
        pad = max(0, win_cap - wl)
        rem = (wl + pad) % blk
        if rem > 0:
            pad += blk - rem
        wtot = wl + pad

        def _pack(cdict):
            out = {}
            for k, v in cdict.items():
                sl = v[:, ws:e].to(device)
                if pad > 0:
                    if sl.dtype == torch.bool:
                        sl = torch.cat([sl, torch.zeros((B, pad) + sl.shape[2:], dtype=torch.bool, device=device)], dim=1)
                    else:
                        sl = torch.cat([sl, torch.zeros((B, pad) + sl.shape[2:], dtype=sl.dtype, device=device)], dim=1)
                out[k] = sl
            return out

        c1 = _pack(cond_s1_batch)
        c2 = _pack(cond_s2_batch)

        b_in = torch.full((B, wtot, stage1.num_axes), stage1.mask_id, dtype=torch.long, device=device)
        if hl > 0:
            hist_b = ids_b[:, ws:s].clone()
            for bi in range(B):
                if jump_reset[bi, s:e].any():
                    hist_b[bi] = stage1.mask_id
            b_in[:, :hl] = hist_b

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            o1 = stage1(c1, b_in, ar_mode="hard")
        ids_b[:, s:e] = o1["pred_digits"][:, hl:wl]
        lg_b[:, s:e] = o1["logits"][:, hl:wl]

        # Strictly causal per-chunk body decoding: sees only frames in [dec_ws, e), never >= e.
        dec_ws = (max(0, s - dec_halo) // blk) * blk
        _, rm_chunk = tok.decode_logits_expected(lg_b[:, dec_ws:e])
        for bi in range(B):
            if dec_ws < s and jump_reset[bi, s:e].any():
                _, rm_single = tok.decode_logits_expected(lg_b[bi : bi + 1, s:e])
                rm_all[bi, s:e] = rm_single[0]
            else:
                rm_all[bi, s:e] = rm_chunk[bi, s - dec_ws : e - dec_ws]

        b_for_s2 = b_in.clone()
        b_for_s2[:, hl:wl] = o1["pred_digits"][:, hl:wl]
        a_in = {g: torch.full((B, wtot, len(levels_map[g])), -1, dtype=torch.long, device=device) for g in AUX_GROUPS}
        if hl > 0:
            for g in AUX_GROUPS:
                ha = aux_hard[g][:, ws:s].clone()
                for bi in range(B):
                    if jump_reset[bi, s:e].any():
                        ha[bi] = -1
                a_in[g][:, :hl] = ha

        write = torch.zeros((B, wtot), dtype=torch.bool, device=device)
        write[:, hl:wl] = c2["frame_valid"][:, hl:wl].bool()

        o2 = None
        for r_idx in range(s2_rounds):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                o2 = stage2(c2, b_for_s2, a_in, ar_mode="hard", return_prior=(r_idx == s2_rounds - 1))
            a_in = commit_round_aux(o2, a_in, write, r_idx, levels_map, total_rounds=s2_rounds)

        for g in AUX_GROUPS:
            aux_hard[g][:, s:e] = a_in[g][:, hl:wl]
        lg_r[:, s:e] = o2["root"][:, hl:wl]
        lg_t[:, s:e] = o2["trans"][:, hl:wl]
        lg_beta[:, s:e] = o2["beta"][:, hl:wl]
        pr_r6[:, s:e] = o2["prior_root6"][:, hl:wl]
        pr_beta[:, s:e] = o2["prior_beta"][:, hl:wl]
        s = e

    return rm_all, lg_r, lg_t, lg_beta, pr_r6, pr_beta


def occlusion_aware_causal_2d_pnp_and_antipenetration(
    j24_cam_all, valid_all, kp2d_pix_all, bbx_xyxy_all, f_blind, cx, cy,
    *, lam_xy=0.04, lam_z=0.30, ema_alpha=0.25, min_dist_m=0.52,
):
    """Occlusion-aware causal 2D-PnP alignment and ray-preserving 3D anti-penetration."""
    N, T = valid_all.shape
    dT_all = torch.zeros((N, T, 3), dtype=torch.float32)
    ema = np.zeros((N, 3), dtype=np.float64)
    antipen_events = 0

    for t in range(T):
        act = [n for n in range(N) if valid_all[n, t]]
        if not act:
            continue
        z_order = {n: float(j24_cam_all[n, t, 0, 2]) for n in act}
        for n in act:
            j_c = j24_cam_all[n, t].numpy().astype(np.float64)
            kp = kp2d_pix_all[n, t]
            Q = j_c[SMPL_IDX]
            u_obs = (kp[COCO_IDX, 0] - cx) / f_blind
            v_obs = (kp[COCO_IDX, 1] - cy) / f_blind
            cf = kp[COCO_IDX, 2].copy()
            for m in act:
                if m == n or z_order[m] >= z_order[n] - 0.12:
                    continue
                bx = bbx_xyxy_all[m, t]
                in_front = (
                    (kp[COCO_IDX, 0] >= bx[0]) & (kp[COCO_IDX, 0] <= bx[2]) &
                    (kp[COCO_IDX, 1] >= bx[1]) & (kp[COCO_IDX, 1] <= bx[3])
                )
                cf[in_front] *= 0.15

            ok = (cf > 0.35) & (Q[:, 2] > 0.35) & np.isfinite(u_obs) & np.isfinite(v_obs)
            if ok.sum() >= 4:
                q_ok = Q[ok]
                u_ok, v_ok = u_obs[ok], v_obs[ok]
                w = np.clip(cf[ok], 0.0, 1.0) / np.maximum(0.5, q_ok[:, 2])
                M = int(ok.sum())
                A = np.zeros((2 * M, 3), dtype=np.float64)
                b = np.zeros(2 * M, dtype=np.float64)
                A[0::2, 0] = 1.0
                A[0::2, 2] = -u_ok
                b[0::2] = u_ok * q_ok[:, 2] - q_ok[:, 0]
                A[1::2, 1] = 1.0
                A[1::2, 2] = -v_ok
                b[1::2] = v_ok * q_ok[:, 2] - q_ok[:, 1]
                sw = np.sqrt(w)
                As = A * sw[:, None].repeat(2, axis=0)
                bs = b * sw.repeat(2)
                H = As.T @ As + np.diag([lam_xy, lam_xy, lam_z])
                dt = np.linalg.solve(H, As.T @ bs)
                dt = np.clip(dt, [-0.38, -0.38, -0.45], [0.38, 0.38, 0.45])
                ema[n] = (1.0 - ema_alpha) * ema[n] + ema_alpha * dt
            dT_all[n, t] = torch.from_numpy(ema[n].astype(np.float32))

        if len(act) >= 2:
            pos = {n: (j24_cam_all[n, t, 0] + dT_all[n, t]).numpy().astype(np.float64) for n in act}
            for i_idx in range(len(act)):
                for j_idx in range(i_idx + 1, len(act)):
                    ni, nj = act[i_idx], act[j_idx]
                    pi, pj = pos[ni], pos[nj]
                    if abs(pi[1] - pj[1]) > 0.75:
                        continue
                    d_xz = math.hypot(pi[0] - pj[0], pi[2] - pj[2])
                    if d_xz < min_dist_m:
                        push = 0.5 * (min_dist_m - d_xz)
                        front, back = (ni, nj) if pi[2] < pj[2] else (nj, ni)
                        pf, pb = pos[front], pos[back]
                        ray_f = pf / max(0.3, pf[2])
                        ray_b = pb / max(0.3, pb[2])
                        d_f = -ray_f * min(push, 0.25)
                        d_b = ray_b * min(push, 0.25)
                        dT_all[front, t] += torch.from_numpy(d_f.astype(np.float32))
                        dT_all[back, t] += torch.from_numpy(d_b.astype(np.float32))
                        pos[front] = pf + d_f
                        pos[back] = pb + d_b
                        antipen_events += 1

    return dT_all, antipen_events


def calibrate_multiperson_causal_1c(
    j24_cam_all, valid_all, R_c2w, C_w, *, stride=3, gamma=0.985, lam=0.08, s_min=0.55, s_max=1.85,
):
    """Multi-person pooled causal foot-contact scale calibration (1C)."""
    N, T = valid_all.shape
    foot_idx = [7, 8, 10, 11]
    j_rot = torch.einsum("tij,ntkj->ntki", R_c2w.float(), j24_cam_all.float())
    C = C_w.float()
    C_cal = torch.zeros_like(C)
    C_cal[0] = C[0]
    s_trace = torch.ones(T, dtype=torch.float32)

    num, den = 0.0, 0.0
    for t in range(1, T):
        num *= gamma
        den *= gamma
        if t >= stride:
            dC = C[t] - C[t - stride]
            v2 = float((dC * dC).sum())
            if v2 > 1e-6:
                for n in range(N):
                    if not (valid_all[n, t] and valid_all[n, t - stride]):
                        continue
                    df = j_rot[n, t, foot_idx] - j_rot[n, t - stride, foot_idx]
                    pred_v = (df + s_trace[t - 1] * dC[None]).norm(dim=-1)
                    wt = torch.exp(-((pred_v / 0.085) ** 2)) * (pred_v < 0.22).float()
                    if float(wt.sum()) > 1e-3:
                        num += float((wt * (df * dC[None]).sum(dim=-1)).sum())
                        den += float(wt.sum()) * v2
        st = max(s_min, min(s_max, (lam - num) / (lam + den)))
        s_trace[t] = st
        C_cal[t] = C_cal[t - 1] + st * (C[t] - C[t - 1])

    return C_cal, s_trace


def main():
    parser = argparse.ArgumentParser(description="TokCap multi-person streaming inference demo")
    parser.add_argument("--input", type=str, required=True, help="Path to video (.mp4) or image directory")
    parser.add_argument("--name", type=str, required=True, help="Output clip name")
    parser.add_argument("--out-dir", type=str, default="outputs/multiperson")
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--max-persons", type=int, default=5)
    parser.add_argument("--min-track-frames", type=int, default=30)
    parser.add_argument("--min-area-frac", type=float, default=0.012)
    parser.add_argument("--block-new", type=int, default=16)
    parser.add_argument("--s2-rounds", type=int, default=3)
    parser.add_argument("--ema-alpha", type=float, default=0.32)
    parser.add_argument("--moge-stride", type=int, default=15)
    parser.add_argument("--camerahmr-ckpt", type=str, default=None)
    parser.add_argument("--stage2-ckpt", type=str, default=None)
    parser.add_argument("--stage1-ckpt", type=str, default=None)
    parser.add_argument("--tokenizer-ckpt", type=str, default=None)
    parser.add_argument("--decpose-head", type=str, default=None)
    parser.add_argument("--full-prior-head", type=str, default=None)
    parser.add_argument("--moge2-ckpt", type=str, default=None)
    parser.add_argument("--dpvo-ckpt", type=str, default=None)
    parser.add_argument("--yolo-ckpt", type=str, default=None)
    parser.add_argument("--vitpose-ckpt", type=str, default=None)
    parser.add_argument("--smplx-dir", type=str, default=None)
    parser.add_argument("--smpl-dir", type=str, default=None)
    parser.add_argument("--protocol-dir", type=str, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    input_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    gvhmr_repo = env_path("TOKCAP_GVHMR_REPO", "third_party/GVHMR")
    dpvo_repo = env_path("TOKCAP_DPVO_REPO", "third_party/DPVO")
    dpvo_ckpt_p = Path(args.dpvo_ckpt or env_path("TOKCAP_DPVO_CKPT", "checkpoints/dpvo/dpvo.pth")).expanduser().resolve()
    dpvo_cfg_p = (dpvo_repo / "config/default.yaml").resolve()

    chmr_ckpt_p = Path(args.camerahmr_ckpt or env_path("TOKCAP_CAMERAHMR_CKPT", required=True)).expanduser().resolve()
    s2_ckpt_p = Path(args.stage2_ckpt or env_path("TOKCAP_STAGE2_CKPT", required=True)).expanduser().resolve()
    s2_ckpt = torch.load(s2_ckpt_p, map_location="cpu", weights_only=False)
    s1_ckpt_p = resolve_ckpt_path(args.stage1_ckpt, "TOKCAP_STAGE1_CKPT", s2_ckpt, "stage1_checkpoint", s2_ckpt_p.parent).resolve()
    s1_ckpt = torch.load(s1_ckpt_p, map_location="cpu", weights_only=False)
    tok_ckpt_p = resolve_ckpt_path(args.tokenizer_ckpt, "TOKCAP_TOKENIZER_CKPT", s1_ckpt, "tokenizer_checkpoint", s1_ckpt_p.parent).resolve()
    tok_ckpt = torch.load(tok_ckpt_p, map_location="cpu", weights_only=False)

    decpose_head_p = Path(args.decpose_head or env_path("TOKCAP_DECPOSE_HEAD", required=True)).expanduser().resolve()
    full_prior_head_p = Path(args.full_prior_head or env_path("TOKCAP_FULL_PRIOR_HEAD", required=True)).expanduser().resolve()
    moge2_ckpt_p = Path(args.moge2_ckpt or env_path("TOKCAP_MOGE2_CKPT", required=True)).expanduser().resolve()
    smplx_dir = Path(args.smplx_dir or env_path("TOKCAP_SMPLX_DIR", required=True)).expanduser().resolve()
    smpl_dir = Path(args.smpl_dir or env_path("TOKCAP_SMPL_DIR", required=True)).expanduser().resolve()
    proto_dir = Path(args.protocol_dir or env_path("TOKCAP_PROTOCOL_DIR", required=True)).expanduser().resolve()
    yolo_ckpt_p = Path(args.yolo_ckpt or env_path("TOKCAP_YOLO_CKPT") or (gvhmr_repo / "inputs/checkpoints/yolo/yolov8x.pt")).expanduser().resolve()
    vitpose_ckpt_p = Path(args.vitpose_ckpt or env_path("TOKCAP_VITPOSE_CKPT") or (gvhmr_repo / "inputs/checkpoints/vitpose/vitpose-h-multi-coco.pth")).expanduser().resolve()

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    frames_bgr, fps = load_frames(input_path, max_frames=args.max_frames)
    T = len(frames_bgr)
    H0, W0 = frames_bgr[0].shape[:2]
    f_blind = 0.75 * max(H0, W0)
    img_cx, img_cy = W0 / 2.0, H0 / 2.0
    print(f"[{args.name}] Loaded {T} frames ({W0}x{H0} @ {fps:.1f} fps)", flush=True)

    # 1. YOLOv8x + ByteTrack tracking (clip-level track pruning for demo setup; downstream motion & VO are causal)
    from ultralytics import YOLO
    yolo = YOLO(str(yolo_ckpt_p))
    raw_tracks = defaultdict(dict)
    torch.cuda.synchronize()
    t_yolo0 = time.perf_counter()
    for t, fr in enumerate(frames_bgr):
        res = yolo.track(fr, persist=True, tracker="bytetrack.yaml", classes=[0], conf=0.45, iou=0.5, verbose=False, device="cuda")[0]
        if res.boxes is not None and res.boxes.id is not None:
            for tid, bx, cf in zip(res.boxes.id.int().cpu().tolist(), res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
                raw_tracks[tid][t] = (bx.astype(np.float32), float(cf))
    torch.cuda.synchronize()
    ms_yolo = 1000.0 * (time.perf_counter() - t_yolo0) / T

    img_area = float(H0 * W0)
    cand_tracks = {}
    for tid, fdict in raw_tracks.items():
        if len(fdict) < 15:
            continue
        areas = [max(0.0, (b[2] - b[0]) * (b[3] - b[1])) / img_area for b, _ in fdict.values()]
        if float(np.mean(areas)) >= args.min_area_frac:
            cand_tracks[tid] = dict(fdict)

    ordered_tids = sorted(cand_tracks.keys(), key=lambda k: min(cand_tracks[k].keys()))
    merged_tracks = {}
    for tid in ordered_tids:
        fd = cand_tracks[tid]
        t_start = min(fd.keys())
        b_start = fd[t_start][0]
        c_start = np.array([(b_start[0] + b_start[2]) * 0.5, (b_start[1] + b_start[3]) * 0.5])
        h_start = max(40.0, float(b_start[3] - b_start[1]))
        best_parent, best_score = None, 1e9
        for pid, pfd in merged_tracks.items():
            t_end = max(pfd.keys())
            gap = t_start - t_end
            if 1 <= gap <= 95:
                b_end = pfd[t_end][0]
                c_end = np.array([(b_end[0] + b_end[2]) * 0.5, (b_end[1] + b_end[3]) * 0.5])
                h_end = max(40.0, float(b_end[3] - b_end[1]))
                dist_norm = float(np.linalg.norm(c_start - c_end)) / max(h_start, h_end)
                size_ratio = max(h_start, h_end) / max(1.0, min(h_start, h_end))
                if dist_norm < 1.35 and size_ratio < 1.55:
                    score = dist_norm + 0.005 * gap
                    if score < best_score:
                        best_score = score
                        best_parent = pid
        if best_parent is not None:
            merged_tracks[best_parent].update(fd)
            if args.verbose:
                print(f"[{args.name}] Stitched track {tid} (t={t_start}) -> {best_parent}", flush=True)
        else:
            merged_tracks[tid] = dict(fd)

    scored = []
    for tid, fdict in merged_tracks.items():
        if len(fdict) < args.min_track_frames:
            continue
        areas = [max(0.0, (b[2] - b[0]) * (b[3] - b[1])) / img_area for b, _ in fdict.values()]
        mean_area = float(np.mean(areas))
        if mean_area >= args.min_area_frac:
            scored.append((len(fdict) * mean_area, tid, len(fdict), mean_area))
    scored.sort(reverse=True)
    keep_ids = [x[1] for x in scored[: args.max_persons]]
    N = len(keep_ids)
    assert N >= 1, f"No valid person tracks found in {args.name}"
    print(f"[{args.name}] Tracked N={N} subjects | YOLO={ms_yolo:.2f} ms/f", flush=True)

    valid_all = np.zeros((N, T), dtype=bool)
    bbx_xyxy_all = np.zeros((N, T, 4), dtype=np.float32)
    bbx_xys_all = np.zeros((N, T, 3), dtype=np.float32)
    jump_reset = np.zeros((N, T), dtype=bool)
    for ni, tid in enumerate(keep_ids):
        fdict = merged_tracks[tid]
        last_xys, last_xyxy = None, None
        for t in range(T):
            if t in fdict:
                bx = fdict[t][0]
                xys = bbx_xyxy_to_xys(bx, enlarge=1.2)
                if last_xys is not None:
                    dist = float(np.linalg.norm(xys[:2] - last_xys[:2]))
                    if dist > 0.65 * max(last_xys[2], 40.0):
                        jump_reset[ni, t] = True
                        ema_xys = xys
                    else:
                        ema_xys = 0.60 * xys + 0.40 * last_xys
                else:
                    ema_xys = xys
                valid_all[ni, t] = True
                bbx_xyxy_all[ni, t] = bx
                bbx_xys_all[ni, t] = ema_xys
                last_xys, last_xyxy = ema_xys, bx
            else:
                if last_xys is not None:
                    bbx_xys_all[ni, t] = last_xys
                    bbx_xyxy_all[ni, t] = last_xyxy
                else:
                    bbx_xys_all[ni, t] = np.array([img_cx, img_cy, min(H0, W0) * 0.5], dtype=np.float32)
                    bbx_xyxy_all[ni, t] = np.array([0, 0, W0, H0], dtype=np.float32)

    # 2. Batched BF16 ViTPose-H + CameraHMR Frontend
    from hmr4d.network.hmr2.utils.preproc import crop_and_resize, IMAGE_MEAN, IMAGE_STD
    from hmr4d.utils.preproc.vitpose_pytorch import build_model as build_vitpose
    from hmr4d.utils.kpts.kp2d_utils import keypoints_from_heatmaps

    vitpose = build_vitpose("ViTPose_huge_coco_256x192", str(vitpose_ckpt_p)).cuda().eval()
    chmr = CameraHMRFrontend(ckpt_path=chmr_ckpt_p, use_sdpa=True).cuda().eval()
    im_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    im_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    kp2d_pix_all = np.zeros((N, T, 17, 3), dtype=np.float32)
    pimg_all = torch.zeros((N, T, 1024), dtype=torch.float32)
    frames_rgb = [cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) for fr in frames_bgr]
    t_vp_tot, t_chmr_tot = 0.0, 0.0
    for t in range(T):
        act = [n for n in range(N) if valid_all[n, t]]
        if not act:
            continue
        im_rgb = frames_rgb[t]
        vp_crops, xys_ds_list, chmr_crops, bi_list = [], [], [], []
        for n in act:
            cx, cy, s = bbx_xys_all[n, t]
            vc, xys_ds = crop_and_resize(im_rgb, np.array([cx, cy], dtype=np.float32), float(s), 256, enlarge_ratio=1.0)
            vp_crops.append(vc)
            xys_ds_list.append(xys_ds)
            chmr_crops.append(crop_256x192(im_rgb, cx, cy, s))
            bi_list.append([(cx - img_cx) / f_blind, (cy - img_cy) / f_blind, s / f_blind])

        vp_t = ((torch.from_numpy(np.stack(vp_crops)).float() / 255.0 - IMAGE_MEAN) / IMAGE_STD).permute(0, 3, 1, 2).cuda()
        torch.cuda.synchronize()
        tv0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hm = vitpose(vp_t[:, :, :, 32:224]).float()
        xys_np = np.stack(xys_ds_list).astype(np.float32)
        scale_np = np.stack([xys_np[:, 2] * (24.0 / 32.0), xys_np[:, 2]], axis=1) / 200.0
        preds, maxvals = keypoints_from_heatmaps(heatmaps=hm.cpu().numpy(), center=xys_np[:, :2], scale=scale_np, use_udp=True)
        kp_out = np.concatenate((preds, maxvals), axis=-1)
        torch.cuda.synchronize()
        t_vp_tot += time.perf_counter() - tv0

        ch_t = (torch.from_numpy(np.stack(chmr_crops)).to(device).permute(0, 3, 1, 2).float() / 255.0 - im_mean) / im_std
        bi_t = torch.tensor(bi_list, dtype=torch.float32, device=device)
        torch.cuda.synchronize()
        tc0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tok_feat, _, _, _ = chmr.forward_tokens(ch_t, bi_t)
        feat = tok_feat.float().cpu()
        torch.cuda.synchronize()
        t_chmr_tot += time.perf_counter() - tc0

        for k_i, n in enumerate(act):
            kp2d_pix_all[n, t] = kp_out[k_i]
            pimg_all[n, t] = feat[k_i]

    ms_vitpose = 1000.0 * t_vp_tot / T
    ms_chmr = 1000.0 * t_chmr_tot / T
    del vitpose, chmr, yolo, frames_rgb
    torch.cuda.empty_cache()

    # 3. Shared in-process O(1) Metric-DPVO-P64 + sparse MoGe-2
    from moge.model.v2 import MoGeModel as MoGeV2
    moge = MoGeV2.from_pretrained(str(moge2_ckpt_p)).cuda().eval()
    R_c2w, C_w, vo_stats = run_multiperson_metric_dpvo(
        frames_bgr, kp2d_pix_all, valid_all, moge, dpvo_ckpt_p, dpvo_cfg_p,
        patches=64, opt_win=8, moge_stride=args.moge_stride, target_long=480,
    )
    del moge
    torch.cuda.empty_cache()
    if args.verbose:
        print(f"[{args.name}] Metric-DPVO-P64 stats: {vo_stats}", flush=True)
    else:
        print(f"[{args.name}] Metric-DPVO-P64: {vo_stats['vo_ms_per_frame']:.2f} ms/f ({vo_stats['vo_fps']:.1f} FPS)", flush=True)

    # 4. Build batched TokCap conditions
    pang_single, pang_avail_single = compute_backward_cam_angvel(R_c2w.mT)
    pcliff_all = torch.zeros((N, T, 3), dtype=torch.float32)
    kpt_all = torch.zeros((N, T, 17, 3), dtype=torch.float32)
    for n in range(N):
        cx = torch.from_numpy(bbx_xys_all[n, :, 0])
        cy = torch.from_numpy(bbx_xys_all[n, :, 1])
        sc = torch.from_numpy(bbx_xys_all[n, :, 2])
        pcliff_all[n] = torch.stack([(cx - img_cx) / f_blind, (cy - img_cy) / f_blind, sc / f_blind], dim=-1)
        kpt_all[n] = build_proj17(torch.from_numpy(kp2d_pix_all[n]))

    valid_t = torch.from_numpy(valid_all)
    cond_s1_b = dict(
        pimg=pimg_all, pcliff=pcliff_all, kpt=kpt_all,
        pimg_available=valid_t.clone(), pcliff_available=valid_t.clone(), frame_valid=valid_t.clone(),
    )
    cond_s2_b = dict(cond_s1_b)
    cond_s2_b["pang"] = pang_single[None].expand(N, T, 6).clone()
    cond_s2_b["pang_available"] = pang_avail_single[None].expand(N, T).clone()

    # 5. Load single-person TokCap weights (Tokenizer + Stage 1 + Stage 2) and run batched inference
    tcfg, mcfg, s2cfg, codecs = tok_ckpt["config"], s1_ckpt["config"], s2_ckpt["config"], s2_ckpt["codecs"]
    tok = TokCapTokenizer(
        levels=tcfg["levels"], block=tcfg["block"], enc_width=tcfg["enc_width"], dec_width=tcfg["dec_width"],
        tail_width=tcfg["tail_width"], dec_dilations=tuple(tcfg["dec_dilations"]),
        enc_dilations=tuple(tcfg["enc_dilations"]), refine_rounds=tcfg["refine_rounds"],
    ).to(device).eval()
    tok.load_state_dict(tok_ckpt["model"], strict=True)

    stage1 = TokCapStage1(
        levels=mcfg["levels"], block=mcfg["block"], dim=mcfg["dim"], enc_depth=mcfg["enc_depth"],
        dec_depth=mcfg["dec_depth"], heads=mcfg["heads"], dropout=mcfg["dropout"],
        drop_path=mcfg["drop_path"], prior_head_path=decpose_head_p,
    ).to(device).eval()
    stage1.load_state_dict(s1_ckpt["model"], strict=True)

    stage2 = TokCapStage2(
        body_levels=s2cfg["body_levels"], root_levels=s2cfg["root_levels"], trans_levels=s2cfg["trans_levels"],
        beta_levels=s2cfg["beta_levels"], dim=s2cfg["dim"], enc_depth=s2cfg["enc_depth"],
        dec_depth=s2cfg["dec_depth"], heads=s2cfg["heads"], dropout=s2cfg["dropout"],
        drop_path=s2cfg["drop_path"], prior_head_path=full_prior_head_p,
    ).to(device).eval()
    stage2.load_state_dict(s2_ckpt["model"], strict=True)

    root_res = ResidualAxisAngleRootCodec(bins=128, scale=0.15, span=3.0).to(device)
    root_bins = root_res.bin_centers(device=device, dtype=torch.float32)
    beta_res = ResidualBetaCodec(
        bins=64, scale=float(s2cfg.get("res_beta_scale", 0.35)), span=float(s2cfg.get("res_beta_span", 3.0))
    ).to(device)
    beta_bins = beta_res.bin_centers(device=device, dtype=torch.float32)

    trans_codec = TokCapTranslationCodec()
    trans_codec.load_state_dict(codecs["translation_state"], strict=True)
    trans_bins = trans_codec.bin_centers(device=device, dtype=torch.float32)
    vbin_t = trans_codec.valid_bins(device=device)

    body_smplx = smplx.SMPLX(model_path=str(smplx_dir), ext="npz", use_pca=False, flat_hand_mean=True).to(device).eval()
    smpl_neutral = smplx.SMPL(model_path=str(smpl_dir), gender="neutral").eval()
    mapping = torch.load(proto_dir / "smplx2smpl_sparse.pt", map_location="cpu", weights_only=False).to_sparse().coalesce().to(device)
    reg24_cpu = torch.load(proto_dir / "smpl_neutral_J_regressor.pt", map_location="cpu", weights_only=False)

    _ = run_batched_multiperson_tokcap(
        stage1, stage2, tok, cond_s1_b, cond_s2_b, jump_reset, device,
        block_new=args.block_new, hist_len_max=24, s2_rounds=args.s2_rounds, fixed_win=args.block_new + 24,
    )
    torch.cuda.synchronize()
    tc0 = time.perf_counter()
    rm_all, lgr_all, lgt_all, lgb_all, pr6_all, prb_all = run_batched_multiperson_tokcap(
        stage1, stage2, tok, cond_s1_b, cond_s2_b, jump_reset, device,
        block_new=args.block_new, hist_len_max=24, s2_rounds=args.s2_rounds, fixed_win=args.block_new + 24,
    )

    verts_cam_all = torch.zeros((N, T, 6890, 3), dtype=torch.float32)
    j24_cam_all = torch.zeros((N, T, 24, 3), dtype=torch.float32)
    for n in range(N):
        R_pr, _ = rotation_6d_to_so3(pr6_all[n].float())
        R_root = causal_so3_ema(
            root_res.compose_matrix(R_pr, (lgr_all[n].softmax(-1) * root_bins[None]).sum(-1)).cpu(),
            alpha=args.ema_alpha,
        )
        tf = (lgt_all[n].masked_fill(~vbin_t[None], -1e9).softmax(-1) * trans_bins[None]).sum(-1).cpu()
        T_cam = torch.cat([
            integrate_decoded_features(tf[st : st + 80][None], pcliff_all[n, st : st + 80][None], fps=fps, anchor_gain=0.24)[0][0]
            for st in range(0, T, 80)
        ], dim=0)
        beta_raw = beta_res.compose(prb_all[n], (lgb_all[n].softmax(-1) * beta_bins[None]).sum(-1)).cpu()
        beta_causal = causal_running_mean(beta_raw, valid_mask=torch.from_numpy(valid_all[n]))

        v_chunks = []
        for st in range(0, T, 64):
            en = min(T, st + 64)
            pose63 = matrix_to_axis_angle(rm_all[n, st:en].to(device)).reshape(en - st, 63)
            v_chunks.append(render_smplx2smpl_local(body_smplx, mapping, pose63, beta_causal[st:en].to(device)).cpu())
        v_loc = torch.cat(v_chunks, dim=0)
        j_loc = torch.einsum("jv,tvc->tjc", reg24_cpu, v_loc)
        pel = j_loc[:, :1]
        verts_cam_all[n] = torch.einsum("tij,tvj->tvi", R_root, v_loc - pel) + T_cam[:, None, :]
        j24_cam_all[n] = torch.einsum("tij,tkj->tki", R_root, j_loc - pel) + T_cam[:, None, :]
    torch.cuda.synchronize()
    ms_tokcap_core = 1000.0 * (time.perf_counter() - tc0) / T

    # 6. Occlusion-aware causal 2D-PnP + anti-penetration + pooled 1C world scale calibration
    tcal0 = time.perf_counter()
    dT_all, antipen_events = occlusion_aware_causal_2d_pnp_and_antipenetration(
        j24_cam_all, valid_all, kp2d_pix_all, bbx_xyxy_all, f_blind, img_cx, img_cy
    )
    verts_cam_all = verts_cam_all + dT_all[:, :, None, :]
    j24_cam_all = j24_cam_all + dT_all[:, :, None, :]

    C_cal, s_trace = calibrate_multiperson_causal_1c(j24_cam_all, valid_all, R_c2w, C_w)
    verts_world_all = torch.einsum("tij,ntvj->ntvi", R_c2w, verts_cam_all) + C_cal[None, :, None, :]
    j24_world_all = torch.einsum("tij,ntvj->ntvi", R_c2w, j24_cam_all) + C_cal[None, :, None, :]
    ms_calibs = 1000.0 * (time.perf_counter() - tcal0) / T

    ms_front = ms_yolo + ms_vitpose + ms_chmr
    ms_vo = vo_stats["vo_ms_per_frame"]
    ms_serial = ms_front + ms_vo + ms_tokcap_core + ms_calibs
    ms_dual_stream = max(ms_front, ms_vo) + ms_tokcap_core + ms_calibs

    timings = dict(
        clip=args.name,
        n_frames=T,
        resolution=f"{W0}x{H0}",
        fps_video=round(fps, 2),
        n_persons=N,
        track_ids=keep_ids,
        block_new=args.block_new,
        ms_yolo=round(ms_yolo, 2),
        ms_vitpose_batched_bf16=round(ms_vitpose, 2),
        ms_camerahmr_batched_bf16=round(ms_chmr, 2),
        ms_frontend_total=round(ms_front, 2),
        ms_metric_dpvo_p64=round(ms_vo, 2),
        ms_tokcap_core_batched=round(ms_tokcap_core, 2),
        ms_multi_2dpnp_antipen_1c=round(ms_calibs, 3),
        ms_e2e_serial=round(ms_serial, 2),
        fps_e2e_serial=round(1000.0 / ms_serial, 2),
        ms_e2e_dual_stream=round(ms_dual_stream, 2),
        fps_e2e_dual_stream=round(1000.0 / ms_dual_stream, 2),
        vo_skel_fallbacks=vo_stats["skel_fallbacks"],
        antipen_events=int(antipen_events),
        scale_1c_median=round(float(s_trace.median()), 3),
    )
    print(
        f"[{args.name}] Done N={N} ({T}f) | core={ms_tokcap_core:.2f} ms/f | "
        f"serial={timings['fps_e2e_serial']:.1f} FPS | dual-stream={timings['fps_e2e_dual_stream']:.1f} FPS",
        flush=True,
    )

    save_obj = dict(
        input_name=input_path.name,
        name=args.name,
        fps=fps,
        H0=H0,
        W0=W0,
        f_blind=f_blind,
        N=N,
        T=T,
        track_ids=keep_ids,
        valid=torch.from_numpy(valid_all),
        bbx_xyxy=torch.from_numpy(bbx_xyxy_all),
        kp2d_pix=torch.from_numpy(kp2d_pix_all),
        R_c2w=R_c2w,
        C_cal=C_cal,
        faces=torch.from_numpy(smpl_neutral.faces.astype(np.int32)),
        verts_cam=verts_cam_all.half(),
        verts_world=verts_world_all.half(),
        j24_world=j24_world_all,
        timings=timings,
    )
    torch.save(save_obj, out_dir / f"{args.name}_multiperson.pt")
    (out_dir / f"{args.name}_timings.json").write_text(json.dumps(timings, indent=2) + "\n")
    print(f"Saved {out_dir / f'{args.name}_multiperson.pt'}", flush=True)


if __name__ == "__main__":
    main()
