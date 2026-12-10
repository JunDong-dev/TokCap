#!/usr/bin/env python3
"""TokCap Single-Person Chunked Causal Streaming Inference CLI (B=68 / H=12 / R=3).

Runs strictly discrete TokCap Stage 1 + Stage 2 inference with causal root EMA,
causal running-mean shape (plus 1.5 Hz MoGe-2 torso height anchoring on EMDB),
causal 6-DoF image-plane alignment, and causal foot-contact world calibration.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import smplx
import torch
from pytorch3d.transforms import matrix_to_axis_angle

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from tokcap.paths import setup_paths, env_path, resolve_ckpt_path, resolve_sequence_record

setup_paths()

from tokcap_tokenizer import TokCapTokenizer
from tokcap_stage1 import TokCapStage1
from tokcap_stage2 import AUX_GROUPS, TokCapStage2, ResidualAxisAngleRootCodec, ResidualBetaCodec
from tokcap_translation import TokCapTranslationCodec, integrate_decoded_features
from tokcap_kinematics import TokCapJointFK
from tokcap_world import (
    rotation_6d_to_so3,
    causal_so3_ema,
    causal_running_mean,
    apply_rigid_from_joints,
    render_smplx2smpl_local,
    apply_causal_moge_height_anchor,
    commit_round_aux,
    compute_backward_cam_angvel,
    causal_6dof_pnp,
    normalize_kp2d_to_bbox,
    calibrate_causal_foot_contact,
)
from tokcap_metric_vo import resolve_vo_poses_for_chunk


@torch.inference_mode()
def run_tokcap_streaming_track(
    stage1, stage2, tok, s1_cond, s2_cond, device,
    block_new=68, hist_len_max=12, s2_rounds=3, fixed_win=80,
):
    """Chunked causal streaming inference propagating hard discrete token indices across chunks."""
    n = int(s1_cond["frame_valid"].shape[0])
    blk = stage1.block
    levels_map = stage2.levels

    ids_b = torch.full((1, n, stage1.num_axes), stage1.mask_id, dtype=torch.long, device=device)
    lg_b = torch.zeros((1, n, stage1.num_axes, stage1.max_level), dtype=torch.float32, device=device)
    rm_all = torch.zeros((1, n, 21, 3, 3), dtype=torch.float32, device=device)
    dec_halo = (sum(tok.dec_dilations) + 2) * tok.block
    aux_hard = {g: torch.full((1, n, len(levels_map[g])), -1, dtype=torch.long, device=device) for g in AUX_GROUPS}
    lg_r = torch.zeros((1, n, len(levels_map["root"]), max(levels_map["root"])), dtype=torch.float32, device=device)
    lg_t = torch.zeros((1, n, len(levels_map["trans"]), max(levels_map["trans"])), dtype=torch.float32, device=device)
    lg_beta = torch.zeros((1, n, len(levels_map["beta"]), max(levels_map["beta"])), dtype=torch.float32, device=device)
    pr_r6 = torch.zeros((1, n, 6), dtype=torch.float32, device=device)
    pr_beta = torch.zeros((1, n, 10), dtype=torch.float32, device=device)

    win_cap = fixed_win if fixed_win is not None else (hist_len_max + block_new)
    s = 0
    while s < n:
        e = min(n, s + block_new)
        hl = min(s, hist_len_max)
        if hl > 0:
            hl = (hl // blk) * blk
        ws = s - hl
        wl = e - ws
        pad_len = max(0, win_cap - wl)
        pad_rem = (wl + pad_len) % blk
        if pad_rem > 0:
            pad_len += blk - pad_rem
        w_tot = wl + pad_len

        def _pack(cdict):
            out = {}
            for k, v in cdict.items():
                sl = v[ws:e].to(device)[None]
                if pad_len > 0:
                    if sl.dtype == torch.bool:
                        sl = torch.cat([sl, torch.zeros((1, pad_len) + sl.shape[2:], dtype=torch.bool, device=device)], dim=1)
                    else:
                        sl = torch.cat([sl, torch.zeros((1, pad_len) + sl.shape[2:], dtype=sl.dtype, device=device)], dim=1)
                out[k] = sl
            return out

        c1 = _pack(s1_cond)
        c2 = _pack(s2_cond)
        b_in = torch.full((1, w_tot, stage1.num_axes), stage1.mask_id, dtype=torch.long, device=device)
        if hl > 0:
            b_in[:, :hl] = ids_b[:, ws:s]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out1 = stage1(c1, b_in, ar_mode="hard")

        ids_b[:, s:e] = out1["pred_digits"][:, hl:wl]
        lg_b[:, s:e] = out1["logits"][:, hl:wl]
        b_in[:, hl:wl] = out1["pred_digits"][:, hl:wl]

        # Strictly causal per-chunk body decoding: sees only frames in [dec_ws, e), never >= e.
        dec_ws = (max(0, s - dec_halo) // blk) * blk
        _, rm_chunk = tok.decode_logits_expected(lg_b[:, dec_ws:e])
        rm_all[:, s:e] = rm_chunk[:, s - dec_ws : e - dec_ws]

        a_in = {g: torch.full((1, w_tot, len(levels_map[g])), -1, dtype=torch.long, device=device) for g in AUX_GROUPS}
        if hl > 0:
            for g in AUX_GROUPS:
                a_in[g][:, :hl] = aux_hard[g][:, ws:s]

        write = torch.zeros((1, w_tot), dtype=torch.bool, device=device)
        write[:, hl:wl] = c2["frame_valid"][:, hl:wl].bool()

        out2 = None
        for r_idx in range(s2_rounds):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out2 = stage2(c2, b_in, a_in, ar_mode="hard", return_prior=(r_idx == s2_rounds - 1))
            a_in = commit_round_aux(out2, a_in, write, r_idx, levels_map, total_rounds=s2_rounds)

        for g in AUX_GROUPS:
            aux_hard[g][:, s:e] = a_in[g][:, hl:wl]
        lg_r[:, s:e] = out2["root"][:, hl:wl]
        lg_t[:, s:e] = out2["trans"][:, hl:wl]
        lg_beta[:, s:e] = out2["beta"][:, hl:wl]
        pr_r6[:, s:e] = out2["prior_root6"][:, hl:wl]
        pr_beta[:, s:e] = out2["prior_beta"][:, hl:wl]
        s = e

    return rm_all[0], lg_r[0], lg_t[0], lg_beta[0], pr_r6[0], pr_beta[0]


def main():
    ap = argparse.ArgumentParser(description="TokCap single-person streaming inference CLI")
    ap.add_argument("--test-data-dir", type=str, default=None)
    ap.add_argument("--camerahmr-dir", type=str, default=None)
    ap.add_argument("--fixed-test-pt", type=str, default=None)
    ap.add_argument("--vo-dir", type=str, default=None)
    ap.add_argument("--vitpose-emdb", type=str, default=None)
    ap.add_argument("--pw3d-kp2d", type=str, default=None)
    ap.add_argument("--emdb-labels", type=str, default=None)
    ap.add_argument("--moge2-person", type=str, default=None)
    ap.add_argument("--smplx-dir", type=str, default=None)
    ap.add_argument("--protocol-dir", type=str, default=None)
    ap.add_argument("--stage2-ckpt", type=str, default=None)
    ap.add_argument("--stage1-ckpt", type=str, default=None)
    ap.add_argument("--tokenizer-ckpt", type=str, default=None)
    ap.add_argument("--decpose-head", type=str, default=None)
    ap.add_argument("--full-prior-head", type=str, default=None)
    ap.add_argument("--output-dir", type=str, default="outputs/inference")
    ap.add_argument("--chunk-size", type=int, default=68)
    ap.add_argument("--history-len", type=int, default=12)
    ap.add_argument("--s2-rounds", type=int, default=3)
    ap.add_argument("--ema-alpha", type=float, default=0.32)
    ap.add_argument("--pnp-lam-w", type=float, default=0.12)
    ap.add_argument("--dataset", choices=("all", "3dpw", "emdb"), default="all")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--allow-legacy-vo", action="store_true", help="Allow stride>1 VO caches lacking upsample_mode/keyframe metadata")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_data_dir = Path(args.test_data_dir or env_path("TOKCAP_TEST_DATA", required=True))
    chmr_dir = Path(args.camerahmr_dir or env_path("TOKCAP_CAMERAHMR_FEATURES", required=True))
    fixed_test_pt = Path(args.fixed_test_pt or env_path("TOKCAP_FIXED_TEST_PT", required=True))
    vo_dir = Path(args.vo_dir or env_path("TOKCAP_VO_EMDB_DIR", required=True))
    vitpose_emdb_p = Path(args.vitpose_emdb or env_path("TOKCAP_VITPOSE_EMDB", required=True))
    pw3d_kp2d_p = env_path("TOKCAP_3DPW_KP2D", args.pw3d_kp2d)
    emdb_labels_p = Path(args.emdb_labels or env_path("TOKCAP_EMDB_LABELS", required=True))
    moge2_person_p = env_path("TOKCAP_MOGE2_PERSON", args.moge2_person)
    smplx_dir = Path(args.smplx_dir or env_path("TOKCAP_SMPLX_DIR", required=True))
    proto_dir = Path(args.protocol_dir or env_path("TOKCAP_PROTOCOL_DIR", required=True))

    s2_ckpt_p = Path(args.stage2_ckpt or env_path("TOKCAP_STAGE2_CKPT", required=True))
    s2_ckpt = torch.load(s2_ckpt_p, map_location="cpu", weights_only=False)
    s1_ckpt_p = resolve_ckpt_path(args.stage1_ckpt, "TOKCAP_STAGE1_CKPT", s2_ckpt, "stage1_checkpoint", s2_ckpt_p.parent)
    s1_ckpt = torch.load(s1_ckpt_p, map_location="cpu", weights_only=False)
    tok_ckpt_p = resolve_ckpt_path(args.tokenizer_ckpt, "TOKCAP_TOKENIZER_CKPT", s1_ckpt, "tokenizer_checkpoint", s1_ckpt_p.parent)
    tok_ckpt = torch.load(tok_ckpt_p, map_location="cpu", weights_only=False)
    decpose_head = Path(args.decpose_head or env_path("TOKCAP_DECPOSE_HEAD", required=True))
    full_prior_head = Path(args.full_prior_head or env_path("TOKCAP_FULL_PRIOR_HEAD", required=True))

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
        drop_path=mcfg["drop_path"], prior_head_path=decpose_head,
    ).to(device).eval()
    stage1.load_state_dict(s1_ckpt["model"], strict=True)

    stage2 = TokCapStage2(
        body_levels=s2cfg["body_levels"], root_levels=s2cfg["root_levels"], trans_levels=s2cfg["trans_levels"],
        beta_levels=s2cfg["beta_levels"], dim=s2cfg["dim"], enc_depth=s2cfg["enc_depth"],
        dec_depth=s2cfg["dec_depth"], heads=s2cfg["heads"], dropout=s2cfg["dropout"],
        drop_path=s2cfg["drop_path"], prior_head_path=full_prior_head,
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
    mapping = torch.load(proto_dir / "smplx2smpl_sparse.pt", map_location="cpu", weights_only=False).to_sparse().coalesce().to(device)
    reg24_cpu = torch.load(proto_dir / "smpl_neutral_J_regressor.pt", map_location="cpu", weights_only=False)
    reg14_cpu = torch.load(proto_dir / "smpl_3dpw14_J_regressor_sparse.pt", map_location="cpu", weights_only=False).to_dense()
    fk = TokCapJointFK(smplx_dir=smplx_dir)

    kp_vph_emdb = torch.load(vitpose_emdb_p, map_location="cpu", weights_only=False)
    pw_kp2d = torch.load(pw3d_kp2d_p, map_location="cpu", weights_only=False) if pw3d_kp2d_p and pw3d_kp2d_p.exists() else {}
    emdb_labels = torch.load(emdb_labels_p, map_location="cpu", mmap=True, weights_only=False)
    if moge2_person_p is not None and moge2_person_p.exists():
        moge_m = torch.load(moge2_person_p, map_location="cpu", weights_only=False)
    else:
        if moge2_person_p is not None:
            print(f"[TokCap] Warning: MoGe-2 person metric cache not found at {moge2_person_p}; height anchoring disabled.", flush=True)
        moge_m = {}

    fixed_rows = torch.load(fixed_test_pt, map_location="cpu", weights_only=False)["rows"]
    selected = []
    for frow in fixed_rows:
        is_pw = frow["name"].startswith("3DPW/")
        if args.dataset == "3dpw" and not is_pw:
            continue
        if args.dataset == "emdb" and is_pw:
            continue
        pfx = "3DPW" if is_pw else "EMDB"
        key = frow["name"].split("/", 1)[1]
        if (chmr_dir / f"{pfx}__{key}.pt").exists() and (test_data_dir / f"{pfx}__{key}.pt").exists():
            selected.append(frow)
    if args.max_samples > 0:
        selected = selected[: args.max_samples]

    summary = []
    tot_frames = 0
    tot_core_s = 0.0
    for idx, frow in enumerate(selected):
        is_pw = frow["name"].startswith("3DPW/")
        pfx = "3DPW" if is_pw else "EMDB"
        key = frow["name"].split("/", 1)[1]
        row = torch.load(test_data_dir / f"{pfx}__{key}.pt", map_location="cpu", weights_only=False)
        ch = torch.load(chmr_dir / f"{pfx}__{key}.pt", map_location="cpu", weights_only=False)
        valid = frow["valid"].bool()
        n = min(len(valid), len(ch["pimg"]))
        valid = valid[:n]

        rec = resolve_sequence_record(row, base_dir=test_data_dir, required_keys=("T_w2c",))
        Rwc_gt = rec["T_w2c"][:n, :3, :3].float() if (rec is not None and "T_w2c" in rec) else None
        twc_gt = rec["T_w2c"][:n, :3, 3].float() if (rec is not None and "T_w2c" in rec) else None

        if not is_pw:
            vo_d = torch.load(vo_dir / f"{key}.pt", map_location="cpu", weights_only=False)
            voR, voC = resolve_vo_poses_for_chunk(vo_d, n, chunk_size=args.chunk_size, allow_legacy=args.allow_legacy_vo)
            pang, pang_av = compute_backward_cam_angvel(voR.mT.float())
        else:
            voR, voC = None, None
            if Rwc_gt is not None:
                pang, pang_av = compute_backward_cam_angvel(Rwc_gt)
            else:
                pang = torch.zeros((n, 6), dtype=torch.float32)
                pang[:, 0] = 1.0
                pang[:, 4] = 1.0
                pang_av = torch.zeros(n, dtype=torch.bool)

        pimg = ch["pimg"][:n].float()
        pcliff = row["condition"]["pcliff"][:n].float()
        s1_c = {k: v[:n] for k, v in frow["condition"].items()}
        s1_c["pimg"] = pimg
        s2_c = dict(s1_c)
        s2_c["kpt"] = row["condition"]["kpt"][:n].float().reshape(n, 17, 3)
        s2_c["pang"], s2_c["pang_available"] = pang, pang_av

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        rm, lgr, lgt, lgb, pr6, prb = run_tokcap_streaming_track(
            stage1, stage2, tok, s1_c, s2_c, device,
            block_new=args.chunk_size, hist_len_max=args.history_len, s2_rounds=args.s2_rounds,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        core_dt = time.perf_counter() - t0
        tot_core_s += core_dt
        tot_frames += n

        R_pr, _ = rotation_6d_to_so3(pr6.float())
        R_s2 = causal_so3_ema(root_res.compose_matrix(R_pr, (lgr.softmax(-1) * root_bins[None]).sum(-1)).cpu(), alpha=args.ema_alpha)
        tf = (lgt.masked_fill(~vbin_t[None], -1e9).softmax(-1) * trans_bins[None]).sum(-1).cpu()
        tr = torch.cat([integrate_decoded_features(tf[st : st + 80][None], pcliff[st : st + 80][None], fps=30.0, anchor_gain=0.24)[0][0] for st in range(0, n, 80)])
        bt = causal_running_mean(beta_res.compose(prb, (lgb.softmax(-1) * beta_bins[None]).sum(-1)).cpu())
        if (not is_pw) and (key in moge_m):
            bt = apply_causal_moge_height_anchor(bt, fk, moge_m[key], n, gain=1.0, ref_scale=1.08, clamp_lo=-1.8, clamp_hi=0.0)

        v_loc_list = []
        for s in range(0, n, 64):
            e = min(n, s + 64)
            pose63 = matrix_to_axis_angle(rm[s:e]).reshape(e - s, 63)
            v_loc_list.append(render_smplx2smpl_local(body_smplx, mapping, pose63, bt[s:e].to(device)).cpu())
        v_loc = torch.cat(v_loc_list, dim=0)
        vp_b = torch.einsum("tij,tvj->tvi", R_s2, v_loc) + tr[:, None]
        jp24_b = torch.einsum("jk,tkd->tjd", reg24_cpu, vp_b)

        if is_pw:
            bbx = rec["bbx"][:n].float() if (rec is not None and "bbx" in rec) else row.get("bbx")
            if bbx is not None and key in pw_kp2d:
                kpt_ray = normalize_kp2d_to_bbox(pw_kp2d[key][:n].float(), bbx[:n].float())
            else:
                kpt_ray = row["condition"]["kpt"][:n].float().reshape(n, 17, 3)
        else:
            truth = emdb_labels[key]
            kpt_ray = normalize_kp2d_to_bbox(kp_vph_emdb[key][:n].float(), truth["bbx_xys"][:n].float())

        jpc = causal_6dof_pnp(jp24_b, pcliff, kpt_ray, lam_w=args.pnp_lam_w, lam_xy=0.05, lam_z=0.30, ema_w=0.25, ema_t=0.30)
        vpc = apply_rigid_from_joints(vp_b, jp24_b, jpc)

        save_obj = {
            "dataset": pfx,
            "key": key,
            "n_frames": int(n),
            "valid": valid,
            "j24_c": jpc.half(),
            "core_ms_per_frame": round(core_dt * 1000.0 / n, 3),
        }
        if Rwc_gt is not None and twc_gt is not None:
            save_obj["Rwc_gt"] = Rwc_gt
            save_obj["twc_gt"] = twc_gt
        if is_pw:
            save_obj["j14_c"] = torch.einsum("jk,tkd->tjd", reg14_cpu, vpc).half()
            save_obj["v3d_c"] = vpc.half()
        else:
            jpw = calibrate_causal_foot_contact(jpc, voR, voC, mode="1C", gamma=0.985, damp=0.35)
            C_cal = jpw[:, 0] - torch.einsum("tij,tj->ti", voR, jpc[:, 0])
            save_obj["j24_w"] = jpw.float()
            save_obj["R_c2w"] = voR.float()
            save_obj["C_cal"] = C_cal.float()

        torch.save(save_obj, out_dir / f"{pfx}__{key}.pt")
        ms_f = core_dt * 1000.0 / n
        summary.append({"sequence": f"{pfx}/{key}", "n_frames": int(n), "core_ms_per_frame": round(ms_f, 3)})
        if args.verbose or (idx + 1) % 10 == 0 or (idx + 1) == len(selected):
            print(f"[TokCap {idx+1}/{len(selected)}] {pfx}/{key:30s} | {n:4d}f | core={ms_f:.2f} ms/f ({1000/ms_f:.0f} FPS)", flush=True)

    avg_ms = tot_core_s * 1000.0 / max(tot_frames, 1)
    meta = {
        "n_sequences": len(summary),
        "total_frames": int(tot_frames),
        "avg_core_ms_per_frame": round(avg_ms, 3),
        "avg_core_fps": round(1000.0 / max(avg_ms, 1e-6), 1),
        "chunk_size": args.chunk_size,
        "history_len": args.history_len,
        "s2_rounds": args.s2_rounds,
        "sequences": summary,
    }
    (out_dir / "inference_summary.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[TokCap] Done {len(summary)} sequences ({tot_frames} frames) | core={avg_ms:.2f} ms/f ({meta['avg_core_fps']} FPS) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
