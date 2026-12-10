#!/usr/bin/env python3
"""Export frozen CameraHMR prior heads required by TokCap Stage 1 and Stage 2.

Generates:
  - camerahmr_decpose_head.pt   (pose + weak-perspective camera prior for TokCapStage1)
  - camerahmr_full_prior_head.pt (pose + camera + SMPL-to-SMPL-X linear shape prior for TokCapStage2)
"""
import argparse
import sys
from pathlib import Path

import smplx
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from tokcap.paths import setup_paths, env_path

setup_paths()
from camerahmr_frontend import CameraHMRFrontend


def compute_smpl_to_smplx_matrix(smplx_dir: Path, smpl_dir: Path, proto_dir: Path) -> torch.Tensor:
    body_smplx = smplx.SMPLX(model_path=str(smplx_dir), ext="npz", use_pca=False, flat_hand_mean=True).eval()
    body_smpl = smplx.SMPL(model_path=str(smpl_dir), gender="neutral").eval()
    mapping = torch.load(proto_dir / "smplx2smpl_sparse.pt", map_location="cpu", weights_only=False).to_sparse().coalesce()

    x = body_smplx.shapedirs[:, :, :10].detach().cpu().double()
    s = body_smpl.shapedirs[:, :, :10].detach().cpu().double()
    mx = torch.sparse.mm(mapping.detach().cpu().double(), x.reshape(len(x), 30)).reshape_as(s)
    a = (s - s.mean(0)).reshape(-1, 10)
    b = (mx - mx.mean(0)).reshape(-1, 10)
    sol = torch.linalg.lstsq(b, a, driver="gelsd")
    assert int(sol.rank) == 10 and sol.solution.isfinite().all()
    return sol.solution.float()


def main():
    ap = argparse.ArgumentParser(description="Build frozen CameraHMR prior head files for TokCap.")
    ap.add_argument("--camerahmr-ckpt", type=str, default=None)
    ap.add_argument("--smplx-dir", type=str, default=None)
    ap.add_argument("--smpl-dir", type=str, default=None)
    ap.add_argument("--protocol-dir", type=str, default=None)
    ap.add_argument("--output-dir", type=str, default="checkpoints/camerahmr")
    args = ap.parse_args()

    ckpt_p = Path(args.camerahmr_ckpt or env_path("TOKCAP_CAMERAHMR_CKPT", required=True))
    smplx_dir = Path(args.smplx_dir or env_path("TOKCAP_SMPLX_DIR", required=True))
    smpl_dir = Path(args.smpl_dir or env_path("TOKCAP_SMPL_DIR", required=True))
    proto_dir = Path(args.protocol_dir or env_path("TOKCAP_PROTOCOL_DIR", required=True))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = CameraHMRFrontend(ckpt_path=ckpt_p, use_sdpa=False).eval()
    decpose_p = out_dir / "camerahmr_decpose_head.pt"
    full_p = out_dir / "camerahmr_full_prior_head.pt"

    model.export_decpose_head(decpose_p)
    M_s2x = compute_smpl_to_smplx_matrix(smplx_dir, smpl_dir, proto_dir)
    model.export_full_prior_head(full_p, M_s2x)
    print(f"Exported {decpose_p} and {full_p}", flush=True)


if __name__ == "__main__":
    main()
