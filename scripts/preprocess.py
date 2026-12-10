#!/usr/bin/env python3
"""TokCap Data Preprocessing CLI.

Extracts batched BF16 SDPA CameraHMR visual features and 1.5 Hz MoGe-2 metric torso depth
from raw RGB video frames and person bounding boxes / 2D keypoints.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from tokcap.paths import setup_paths, env_path, resolve_sequence_record

setup_paths()


def crop_256x192_fast(item):
    p, cx, cy, s = item
    im = cv2.imread(str(p))
    if im is None:
        return np.zeros((256, 192, 3), dtype=np.uint8)
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    s = max(float(s), 4.0)
    bw, bh = 0.75 * s, s
    src = np.array([[cx, cy], [cx, cy - bh * 0.5], [cx + bw * 0.5, cy]], dtype=np.float32)
    dst = np.array([[96.0, 128.0], [96.0, 0.0], [192.0, 128.0]], dtype=np.float32)
    M = cv2.getAffineTransform(src, dst)
    return cv2.warpAffine(im, M, (192, 256), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def sample_patch_median(arr, u, v, r=2):
    H, W = arr.shape[:2]
    ui, vi = int(round(float(u))), int(round(float(v)))
    if ui < 0 or ui >= W or vi < 0 or vi >= H:
        return None
    y0, y1 = max(0, vi - r), min(H, vi + r + 1)
    x0, x1 = max(0, ui - r), min(W, ui + r + 1)
    patch = arr[y0:y1, x0:x1]
    if arr.ndim == 2:
        fin = patch[np.isfinite(patch) & (patch > 0.2) & (patch < 25.0)]
        return float(np.median(fin)) if len(fin) > 0 else None
    fin = np.isfinite(patch).all(-1) & (patch[..., 2] > 0.2) & (patch[..., 2] < 25.0)
    pts = patch[fin]
    return np.median(pts, axis=0) if len(pts) > 0 else None


def resolve_image_dir(ds, key, emdb_dir, pw3d_dir):
    if ds == "EMDB":
        subj, seq = key.split("_", 1)
        return Path(emdb_dir) / subj / seq / "images"
    seq = key.rsplit("_", 1)[0]
    p1 = Path(pw3d_dir) / "imageFiles" / seq
    return p1 if p1.is_dir() else Path(pw3d_dir) / seq


def run_camerahmr(args, device):
    from camerahmr_frontend import CameraHMRFrontend

    test_data_dir = Path(args.test_data_dir or env_path("TOKCAP_TEST_DATA", required=True))
    emdb_dir = Path(args.emdb_dir or env_path("TOKCAP_EMDB_DIR", required=True))
    pw3d_dir = Path(args.pw3d_dir or env_path("TOKCAP_3DPW_DIR", required=True))
    ckpt = Path(args.camerahmr_ckpt or env_path("TOKCAP_CAMERAHMR_CKPT", required=True))
    out_dir = Path(args.output_dir) / "camerahmr_features"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = CameraHMRFrontend(ckpt_path=ckpt, use_sdpa=True).to(device).eval()
    pts = sorted(test_data_dir.glob("*.pt"))
    if args.only_emdb:
        pts = [p for p in pts if p.name.startswith("EMDB__")]
    if args.max_samples > 0:
        pts = pts[: args.max_samples]

    pool = ThreadPoolExecutor(max_workers=4)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    t0 = time.time()
    total_frames = 0
    processed = []
    for idx, pt_path in enumerate(pts):
        row = torch.load(pt_path, map_location="cpu", weights_only=False)
        ds, key = row["dataset"], row["key"]
        pcliff = row["condition"]["pcliff"].float().numpy()
        if "bbx" in row:
            bbx = row["bbx"].float().numpy()
        else:
            rec = resolve_sequence_record(row, base_dir=test_data_dir, required_keys=("bbx",))
            if rec is None:
                raise FileNotFoundError(
                    f"{pt_path.name}: missing 'bbx' field and unable to resolve sequence record (set TOKCAP_RAW_CACHE_DIR or inline bbx)."
                )
            bbx = rec["bbx"].float().numpy()
        n = len(pcliff)
        if args.max_frames > 0:
            n = min(n, args.max_frames)

        idir = resolve_image_dir(ds, key, emdb_dir, pw3d_dir)
        img_paths = sorted(idir.glob("*.jpg")) or sorted(idir.glob("*.png"))
        assert len(img_paths) >= n, f"{pt_path.name}: found {len(img_paths)} images in {idir}, need {n}"

        pimg = np.zeros((n, 1024), dtype=np.float16)
        pose6d = np.zeros((n, 144), dtype=np.float16)
        betas = np.zeros((n, 10), dtype=np.float16)
        cam = np.zeros((n, 3), dtype=np.float16)

        B = args.batch_size
        for st in range(0, n, B):
            ed = min(n, st + B)
            items = [
                (img_paths[t], bbx[min(t, len(bbx) - 1), 0], bbx[min(t, len(bbx) - 1), 1], bbx[min(t, len(bbx) - 1), 2])
                for t in range(st, ed)
            ]
            crops = np.stack(list(pool.map(crop_256x192_fast, items)), axis=0)
            x = torch.from_numpy(crops).to(device, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean) / std
            bi = torch.from_numpy(pcliff[st:ed]).to(device, non_blocking=True).float()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                tok, p6, bt, cm = model.forward_tokens(x, bi)
            pimg[st:ed] = tok.float().cpu().numpy().astype(np.float16)
            pose6d[st:ed] = p6.float().cpu().numpy().astype(np.float16)
            betas[st:ed] = bt.float().cpu().numpy().astype(np.float16)
            cam[st:ed] = cm.float().cpu().numpy().astype(np.float16)

        out_p = out_dir / pt_path.name
        torch.save(
            {
                "pimg": torch.from_numpy(pimg),
                "pose6d": torch.from_numpy(pose6d),
                "betas": torch.from_numpy(betas),
                "cam": torch.from_numpy(cam),
            },
            out_p,
        )
        total_frames += n
        processed.append(pt_path.stem)
        print(f"[Preproc CameraHMR {idx+1}/{len(pts)}] {pt_path.stem} ({n}f) -> {out_p.name}", flush=True)

    elapsed = time.time() - t0
    print(f"[Preproc CameraHMR] Done: {len(processed)} seqs, {total_frames} frames in {elapsed:.1f}s ({total_frames/max(elapsed,0.1):.1f} fps)", flush=True)
    return {"task": "camerahmr", "n_seqs": len(processed), "total_frames": total_frames, "out_dir": str(out_dir)}


def run_moge2(args, device):
    from moge.model.v2 import MoGeModel as MoGeV2

    test_data_dir = Path(args.test_data_dir or env_path("TOKCAP_TEST_DATA", required=True))
    emdb_dir = Path(args.emdb_dir or env_path("TOKCAP_EMDB_DIR", required=True))
    vitpose_cache = Path(args.vitpose_cache or env_path("TOKCAP_VITPOSE_EMDB", required=True))
    moge_ckpt = Path(args.moge2_ckpt or env_path("TOKCAP_MOGE2_CKPT", required=True))
    out_path = Path(args.output_dir) / "moge2_person_metric.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    moge = MoGeV2.from_pretrained(str(moge_ckpt)).to(device).eval()
    kp_vph = torch.load(vitpose_cache, map_location="cpu", weights_only=False)
    emdb_keys = sorted([p.stem.split("__", 1)[1] for p in test_data_dir.glob("EMDB__*.pt")])
    if args.max_samples > 0:
        emdb_keys = emdb_keys[: args.max_samples]

    out = {}
    t0 = time.time()
    for idx, key in enumerate(emdb_keys):
        subj, seq = key.split("_", 1)
        seq_dir = emdb_dir / subj / seq / "images"
        img_paths = sorted(seq_dir.glob("*.jpg")) or sorted(seq_dir.glob("*.png"))
        n = len(img_paths)
        if args.max_frames > 0:
            n = min(n, args.max_frames)
        kp = kp_vph[key][:n].float().numpy()
        frames = list(range(0, n, 20))
        z_torso = np.full(len(frames), np.nan, dtype=np.float32)
        z_pelvis = np.full(len(frames), np.nan, dtype=np.float32)
        h_torso = np.full(len(frames), np.nan, dtype=np.float32)

        for fi, t in enumerate(frames):
            img = cv2.imread(str(img_paths[t]))
            if img is None:
                continue
            H0, W0 = img.shape[:2]
            scale = 480.0 / max(H0, W0)
            Wn, Hn = int(round(W0 * scale)), int(round(H0 * scale))
            rgb = cv2.cvtColor(cv2.resize(img, (Wn, Hn)), cv2.COLOR_BGR2RGB)
            inp = torch.from_numpy(rgb).permute(2, 0, 1).float().to(device) / 255.0
            with torch.inference_mode():
                res = moge.infer(inp)
            depth = res["depth"].float().cpu().numpy()
            pts = res["points"].float().cpu().numpy()
            k = kp[t]
            zs, pts_k = [], {}
            for j in (5, 6, 11, 12):
                if k[j, 2] > 0.35:
                    u, v = k[j, 0] * scale, k[j, 1] * scale
                    z = sample_patch_median(depth, u, v, r=2)
                    p3 = sample_patch_median(pts, u, v, r=2)
                    if z is not None:
                        zs.append(z)
                    if p3 is not None:
                        pts_k[j] = p3
            if all(j in pts_k for j in (5, 6, 11, 12)):
                u_c = 0.25 * (k[5, 0] + k[6, 0] + k[11, 0] + k[12, 0]) * scale
                v_c = 0.25 * (k[5, 1] + k[6, 1] + k[11, 1] + k[12, 1]) * scale
                zc = sample_patch_median(depth, u_c, v_c, r=3)
                if zc is not None:
                    zs.append(zc)
                h_torso[fi] = float(np.linalg.norm(0.5 * (pts_k[5] + pts_k[6]) - 0.5 * (pts_k[11] + pts_k[12])))
            if 11 in pts_k and 12 in pts_k:
                u_p = 0.5 * (k[11, 0] + k[12, 0]) * scale
                v_p = 0.5 * (k[11, 1] + k[12, 1]) * scale
                zp = sample_patch_median(depth, u_p, v_p, r=2)
                if zp is not None:
                    z_pelvis[fi] = zp
            if zs:
                z_torso[fi] = float(np.median(zs))
        out[key] = dict(frames=np.array(frames, dtype=np.int32), z_torso=z_torso, z_pelvis=z_pelvis, torso_m=h_torso, h_torso=h_torso)
        valid_h = int(np.isfinite(h_torso).sum())
        print(f"[Preproc MoGe-2 {idx+1}/{len(emdb_keys)}] {key} ({len(frames)} keyframes, {valid_h} valid torso heights)", flush=True)

    torch.save(out, out_path)
    print(f"[Preproc MoGe-2] Saved {len(out)} sequences to {out_path} in {time.time()-t0:.1f}s", flush=True)
    return {"task": "moge2", "n_seqs": len(out), "out_path": str(out_path)}


def main():
    ap = argparse.ArgumentParser(description="TokCap data preprocessing CLI")
    ap.add_argument("--task", choices=["camerahmr", "moge2", "all"], default="all")
    ap.add_argument("--output-dir", type=str, default="outputs/preproc")
    ap.add_argument("--test-data-dir", type=str, default=None)
    ap.add_argument("--emdb-dir", type=str, default=None)
    ap.add_argument("--pw3d-dir", type=str, default=None)
    ap.add_argument("--camerahmr-ckpt", type=str, default=None)
    ap.add_argument("--vitpose-cache", type=str, default=None)
    ap.add_argument("--moge2-ckpt", type=str, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=0, help="Limit sequences for smoke testing (0 = all)")
    ap.add_argument("--max-frames", type=int, default=0, help="Limit frames per sequence for smoke testing (0 = all)")
    ap.add_argument("--only-emdb", action="store_true")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    summary = {}
    if args.task in ("camerahmr", "all"):
        summary["camerahmr"] = run_camerahmr(args, device)
    if args.task in ("moge2", "all"):
        summary["moge2"] = run_moge2(args, device)
    (Path(args.output_dir) / "preprocess_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[Preproc] All requested tasks completed.", flush=True)


if __name__ == "__main__":
    main()
