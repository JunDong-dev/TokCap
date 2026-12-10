#!/usr/bin/env python3
"""TokCap Standalone Evaluation CLI (Standard SMPL-X -> SMPL Protocol).

Computes 3DPW (PA-MPJPE, MPJPE, PVE, Accel), EMDB-1 (PA-MPJPE, MPJPE, Accel),
and EMDB-2 (WA-MPJPE, W-MPJPE, RTE%) directly from scripts/infer.py outputs
with zero external benchmark-repo dependencies.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import smplx
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from tokcap.paths import setup_paths, env_path, resolve_sequence_record

setup_paths()

EMDB1_NAMES = {
    "P1_14_outdoor_climb", "P2_23_outdoor_hug_tree", "P3_31_outdoor_workout",
    "P3_32_outdoor_soccer_warmup_a", "P3_33_outdoor_soccer_warmup_b", "P5_42_indoor_dancing",
    "P5_44_indoor_rom", "P6_49_outdoor_big_stairs_down", "P6_50_outdoor_workout",
    "P6_51_outdoor_dancing", "P7_57_outdoor_rock_chair", "P7_59_outdoor_rom",
    "P7_60_outdoor_workout", "P8_64_outdoor_skateboard", "P8_68_outdoor_handstand",
    "P8_69_outdoor_cartwheel", "P9_76_outdoor_sitting",
}

EMDB2_NAMES = {
    "P0_09_outdoor_walk", "P2_19_indoor_walk_off_mvs", "P2_20_outdoor_walk",
    "P2_24_outdoor_long_walk", "P3_27_indoor_walk_off_mvs", "P3_28_outdoor_walk_lunges",
    "P3_29_outdoor_stairs_up", "P3_30_outdoor_stairs_down", "P4_35_indoor_walk",
    "P4_36_outdoor_long_walk", "P4_37_outdoor_run_circle", "P5_40_indoor_walk_big_circle",
    "P6_48_outdoor_walk_downhill", "P6_49_outdoor_big_stairs_down", "P7_55_outdoor_walk",
    "P7_56_outdoor_stairs_up_down", "P7_57_outdoor_rock_chair", "P7_58_outdoor_parcours",
    "P7_61_outdoor_sit_lie_walk", "P8_64_outdoor_skateboard", "P8_65_outdoor_walk_straight",
    "P9_77_outdoor_stairs_up", "P9_78_outdoor_stairs_up_down", "P9_79_outdoor_walk_rectangle",
    "P9_80_outdoor_walk_big_circle",
}


def similarity_align_batch(S1, S2):
    """Per-frame Procrustes similarity transform aligning S1 -> S2 ([T, J, 3])."""
    S1 = S1.double()
    S2 = S2.double()
    mu1 = S1.mean(dim=1, keepdim=True)
    mu2 = S2.mean(dim=1, keepdim=True)
    X1 = S1 - mu1
    X2 = S2 - mu2
    var1 = (X1 * X1).sum(dim=(1, 2))
    K = torch.einsum("tji,tjk->tik", X1, X2)
    U, s, Vh = torch.linalg.svd(K)
    V = Vh.mT
    Z = torch.eye(3, dtype=torch.float64, device=S1.device)[None].repeat(len(S1), 1, 1)
    Z[:, 2, 2] = torch.sign(torch.det(V @ U.mT))
    R = V @ Z @ U.mT
    scale = (R * K.mT).sum(dim=(1, 2)) / var1.clamp_min(1e-8)
    t = mu2 - scale[:, None, None] * torch.einsum("tij,tkj->tki", R, mu1)
    S1_hat = scale[:, None, None] * torch.einsum("tij,tkj->tki", R, S1) + t
    return S1_hat.float()


def rigid_align_pts(P, G):
    """Rigid SE(3) alignment of point set P [N, 3] to G [N, 3]."""
    P = P.double()
    G = G.double()
    mp = P.mean(dim=0, keepdim=True)
    mg = G.mean(dim=0, keepdim=True)
    Xp = P - mp
    Xg = G - mg
    H = Xg.T @ Xp
    U, _, Vh = torch.linalg.svd(H)
    S = torch.eye(3, dtype=torch.float64, device=P.device)
    if torch.det(U @ Vh) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vh
    t = mg - (mp @ R.T)
    return (P @ R.T + t).float()


def pose_metrics(pred, gt, pel_idx, fps=30.0):
    p_pel = pred[:, pel_idx].mean(dim=1, keepdim=True)
    g_pel = gt[:, pel_idx].mean(dim=1, keepdim=True)
    pc = pred - p_pel
    gc = gt - g_pel
    mpjpe = (pc - gc).norm(dim=-1).mean(dim=-1).numpy() * 1000.0
    pa_hat = similarity_align_batch(pc, gc)
    pa_mpjpe = (pa_hat - gc).norm(dim=-1).mean(dim=-1).numpy() * 1000.0
    if len(pc) >= 3:
        ap = (pc[2:] - 2.0 * pc[1:-1] + pc[:-2]) * (fps * fps)
        ag = (gc[2:] - 2.0 * gc[1:-1] + gc[:-2]) * (fps * fps)
        accel = (ap - ag).norm(dim=-1).mean(dim=-1).numpy()
    else:
        accel = np.zeros(1, dtype=np.float32)
    return pa_mpjpe, mpjpe, accel


def world_metrics(pred_w, gt_w, seg_len=100):
    T = len(gt_w)
    wa_list, w_list = [], []
    for st in range(0, T, seg_len):
        ed = min(T, st + seg_len)
        if ed - st < 2:
            continue
        p_seg = pred_w[st:ed]
        g_seg = gt_w[st:ed]
        # WA-MPJPE: rigid align entire 100-frame segment
        p_wa = rigid_align_pts(p_seg.reshape(-1, 3), g_seg.reshape(-1, 3)).reshape_as(p_seg)
        wa_list.append((p_wa - g_seg).norm(dim=-1).mean(dim=-1).numpy() * 1000.0)
        # W-MPJPE: rigid align on first 2 frames of segment
        p_first = p_seg[:2].reshape(-1, 3).double()
        g_first = g_seg[:2].reshape(-1, 3).double()
        mp, mg = p_first.mean(0, keepdim=True), g_first.mean(0, keepdim=True)
        H = (g_first - mg).T @ (p_first - mp)
        U, _, Vh = torch.linalg.svd(H)
        S = torch.eye(3, dtype=torch.float64)
        if torch.det(U @ Vh) < 0:
            S[2, 2] = -1.0
        R = U @ S @ Vh
        t = mg - (mp @ R.T)
        p_w = (p_seg.double() @ R.T + t).float()
        w_list.append((p_w - g_seg).norm(dim=-1).mean(dim=-1).numpy() * 1000.0)
    # RTE (%): rigid-aligned root trajectory error normalized by total GT root displacement
    p_root = rigid_align_pts(pred_w[:, 0], gt_w[:, 0])
    gt_dist = float((gt_w[1:, 0] - gt_w[:-1, 0]).norm(dim=-1).sum().clamp_min(1e-6))
    rte = float((p_root - gt_w[:, 0]).norm(dim=-1).mean() / gt_dist * 100.0)
    return np.concatenate(wa_list), np.concatenate(w_list), rte


def slice_smpl_params(sp, s, e, device):
    out = {}
    for k in ("global_orient", "body_pose", "betas", "transl"):
        v = sp[k]
        if not torch.is_tensor(v):
            v = torch.as_tensor(v)
        if v.ndim == 1:
            v = v[None].expand(e - s, -1)
        elif len(v) == 1:
            v = v.expand(e - s, -1)
        else:
            v = v[s:e]
        out[k] = v.float().to(device)
    return out


def main():
    ap = argparse.ArgumentParser(description="TokCap SMPL-X -> SMPL evaluation CLI")
    ap.add_argument("--input-dir", type=str, required=True)
    ap.add_argument("--output-dir", type=str, default="outputs/evaluation")
    ap.add_argument("--emdb-labels", type=str, default=None)
    ap.add_argument("--pw3d-labels", type=str, default=None)
    ap.add_argument("--test-data-dir", type=str, default=None)
    ap.add_argument("--smpl-dir", type=str, default=None)
    ap.add_argument("--protocol-dir", type=str, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    emdb_labels = torch.load(args.emdb_labels or env_path("TOKCAP_EMDB_LABELS", required=True), map_location="cpu", mmap=True, weights_only=False)
    pw_labels = torch.load(args.pw3d_labels or env_path("TOKCAP_3DPW_LABELS", required=True), map_location="cpu", mmap=True, weights_only=False)
    test_data_dir = env_path("TOKCAP_TEST_DATA", args.test_data_dir)
    smpl_dir = Path(args.smpl_dir or env_path("TOKCAP_SMPL_DIR", required=True))
    proto_dir = Path(args.protocol_dir or env_path("TOKCAP_PROTOCOL_DIR", required=True))

    gt_models = {g: smplx.SMPL(model_path=str(smpl_dir), gender=g).to(device).eval() for g in ("male", "female", "neutral")}
    reg24 = torch.load(proto_dir / "smpl_neutral_J_regressor.pt", map_location="cpu", weights_only=False).to(device)
    reg14 = torch.load(proto_dir / "smpl_3dpw14_J_regressor_sparse.pt", map_location="cpu", weights_only=False).to_dense().to(device)

    pred_files = sorted([p for p in in_dir.glob("*.pt") if "__" in p.name])
    if not pred_files:
        raise RuntimeError(f"No prediction .pt files found in {in_dir}")

    pw_pa, pw_mp, pw_pve, pw_acc = [], [], [], []
    e1_pa, e1_mp, e1_acc = [], [], []
    e2_wa, e2_w, e2_rte = [], [], []
    per_seq = {}

    for pf in pred_files:
        d = torch.load(pf, map_location="cpu", weights_only=False)
        ds, key, n, valid = d["dataset"], d["key"], d["n_frames"], d["valid"].bool()
        truth = pw_labels[key] if ds == "3DPW" else emdb_labels[key]
        gm = gt_models[truth["gender"]]

        Rwc = d.get("Rwc_gt")
        twc = d.get("twc_gt")
        if Rwc is None or twc is None:
            if "T_w2c" in truth:
                Rwc = truth["T_w2c"][:n, :3, :3]
                twc = truth["T_w2c"][:n, :3, 3]
            elif test_data_dir is not None and (test_data_dir / f"{ds}__{key}.pt").exists():
                row = torch.load(test_data_dir / f"{ds}__{key}.pt", map_location="cpu", weights_only=False)
                rec = resolve_sequence_record(row, base_dir=test_data_dir, required_keys=("T_w2c",))
                if rec is not None and "T_w2c" in rec:
                    Rwc = rec["T_w2c"][:n, :3, :3]
                    twc = rec["T_w2c"][:n, :3, 3]
        has_cam_gt = (Rwc is not None) and (twc is not None)
        if has_cam_gt:
            Rwc = Rwc.float()
            twc = twc.float()

        if ds == "3DPW" and not has_cam_gt:
            print(f"[Eval 3DPW  ] {key:32s} | skipped (missing Rwc_gt/twc_gt extrinsics)", flush=True)
            continue

        ga, gb = [], []
        for s in range(0, n, 64):
            e = min(n, s + 64)
            gvw = gm(**slice_smpl_params(truth["smpl_params"], s, e, device)).vertices
            if has_cam_gt:
                gvc = torch.einsum("bij,bvj->bvi", Rwc[s:e].to(device), gvw) + twc[s:e, None].to(device)
            if ds == "3DPW":
                ga.append((reg14 @ gvc).cpu())
                gb.append(gvc.cpu())
            else:
                if has_cam_gt:
                    ga.append((reg24 @ gvc).cpu())
                gb.append((reg24 @ gvw).cpu())
        ga = torch.cat(ga, dim=0)[valid] if ga else None
        gb = torch.cat(gb, dim=0)[valid]

        entry = {"dataset": ds, "n_frames": int(n), "n_valid": int(valid.sum())}
        if ds == "3DPW":
            jp14 = d["j14_c"].float()[valid]
            vp = d["v3d_c"].float()[valid]
            pa, mp, acc = pose_metrics(jp14, ga, [2, 3])
            p_p, g_p = jp14[:, [2, 3]].mean(1, keepdim=True), ga[:, [2, 3]].mean(1, keepdim=True)
            pve = ((vp - p_p) - (gb - g_p)).norm(dim=-1).mean(dim=-1).numpy() * 1000.0
            pw_pa.append(pa); pw_mp.append(mp); pw_pve.append(pve); pw_acc.append(acc)
            entry.update(pa=round(float(pa.mean()), 2), mpjpe=round(float(mp.mean()), 2), pve=round(float(pve.mean()), 2), accel=round(float(acc.mean()), 2))
            print(f"[Eval 3DPW  ] {key:32s} | PA={entry['pa']:5.2f} MP={entry['mpjpe']:5.2f} PVE={entry['pve']:5.2f} Acc={entry['accel']:4.2f}", flush=True)
        else:
            jpc = d["j24_c"].float()[valid]
            if key in EMDB1_NAMES:
                if ga is not None:
                    pa, mp, acc = pose_metrics(jpc, ga, [1, 2])
                    e1_pa.append(pa); e1_mp.append(mp); e1_acc.append(acc)
                    entry.update(e1_pa=round(float(pa.mean()), 2), e1_mpjpe=round(float(mp.mean()), 2), e1_accel=round(float(acc.mean()), 2))
                else:
                    entry["e1_skipped"] = "missing Rwc_gt/twc_gt"
            if key in EMDB2_NAMES and "j24_w" in d:
                jpw = d["j24_w"].float()[valid]
                wa, w, rte = world_metrics(jpw, gb)
                e2_wa.append(wa); e2_w.append(w); e2_rte.append(rte)
                entry.update(e2_wa=round(float(wa.mean()), 2), e2_w=round(float(w.mean()), 2), e2_rte=round(float(rte), 2))
            print(f"[Eval EMDB  ] {key:32s} | {entry}", flush=True)
        per_seq[f"{ds}/{key}"] = entry

    summary = {}
    if pw_pa:
        summary["3DPW"] = {
            "n_seqs": len(pw_pa),
            "PA_MPJPE_mm": round(float(np.concatenate(pw_pa).mean()), 2),
            "MPJPE_mm": round(float(np.concatenate(pw_mp).mean()), 2),
            "PVE_mm": round(float(np.concatenate(pw_pve).mean()), 2),
            "Accel_m_s2": round(float(np.concatenate(pw_acc).mean()), 2),
        }
    if e1_pa:
        summary["EMDB1"] = {
            "n_seqs": len(e1_pa),
            "PA_MPJPE_mm": round(float(np.concatenate(e1_pa).mean()), 2),
            "MPJPE_mm": round(float(np.concatenate(e1_mp).mean()), 2),
            "Accel_m_s2": round(float(np.concatenate(e1_acc).mean()), 2),
        }
    if e2_wa:
        summary["EMDB2"] = {
            "n_seqs": len(e2_wa),
            "WA_MPJPE_mm": round(float(np.concatenate(e2_wa).mean()), 2),
            "W_MPJPE_mm": round(float(np.concatenate(e2_w).mean()), 2),
            "RTE_pct": round(float(np.mean(e2_rte)), 2),
        }

    (out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out_dir / "per_sequence_metrics.json").write_text(json.dumps(per_seq, indent=2) + "\n")
    print("\n=== Evaluation Summary ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
