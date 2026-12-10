"""Self-contained SMPL-X 22-joint forward kinematics for TokCap height anchoring."""
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn


def _load_fk22_tensors(smplx_dir=None, fk22_path=None):
    fk_env = fk22_path or os.environ.get("TOKCAP_FK22_PATH")
    if fk_env and Path(fk_env).is_file():
        s = torch.load(str(fk_env), map_location="cpu", weights_only=False)
        return s["template"].float(), s["shapedirs"].float(), s["parents"].tolist()

    sdir = Path(smplx_dir or os.environ.get("TOKCAP_SMPLX_DIR", "data/body_models/smplx"))
    cand = sdir / "SMPLX_NEUTRAL.npz"
    if not cand.is_file():
        npzs = sorted(sdir.glob("*NEUTRAL*.npz")) + sorted(sdir.glob("*.npz"))
        if not npzs:
            raise FileNotFoundError(
                f"SMPLX_NEUTRAL.npz not found in {sdir}. Set TOKCAP_SMPLX_DIR or TOKCAP_FK22_PATH."
            )
        cand = npzs[0]
    d = np.load(str(cand), allow_pickle=True)
    v_template = np.asarray(d["v_template"], dtype=np.float32)
    shapedirs = np.asarray(d["shapedirs"][:, :, :10], dtype=np.float32)
    J_reg = np.asarray(d["J_regressor"][:22], dtype=np.float32)
    parents = np.asarray(d["kintree_table"][0, :22], dtype=np.int64).tolist()
    template = torch.from_numpy(J_reg @ v_template)
    j_shapedirs = torch.from_numpy(np.einsum("jv,vck->jck", J_reg, shapedirs))
    return template, j_shapedirs, parents


class TokCapJointFK(nn.Module):
    """22-joint forward kinematics on the neutral SMPL-X kinematic tree."""

    def __init__(self, smplx_dir=None, fk22_path=None):
        super().__init__()
        template, shapedirs, parents = _load_fk22_tensors(smplx_dir=smplx_dir, fk22_path=fk22_path)
        self.register_buffer("template", template)
        self.register_buffer("shapedirs", shapedirs)
        self.parents = parents

    def forward(self, rot, beta):
        J = self.template + torch.einsum("jck,bk->bjc", self.shapedirs, beta)
        globalR = [rot[:, :, 0]]
        positions = [torch.zeros_like(rot[:, :, 0, :, 0])]
        for j in range(1, 22):
            p = self.parents[j]
            positions.append(positions[p] + torch.einsum("btij,bj->bti", globalR[p], J[:, j] - J[:, p]))
            globalR.append(globalR[p] @ rot[:, :, j])
        return torch.stack(positions, 2)
