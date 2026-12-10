"""Batched BF16 SDPA CameraHMR visual frontend wrapper for TokCap."""
import os
import sys
from pathlib import Path
import einops
import torch
import torch.nn as nn
import torch.nn.functional as F


def _import_camerahmr_modules():
    chmr_repo = os.environ.get("TOKCAP_CAMERAHMR_REPO")
    if chmr_repo and chmr_repo not in sys.path:
        sys.path.insert(0, chmr_repo)
    import core.constants as chmr_const
    mean_params = os.environ.get("TOKCAP_SMPL_MEAN_PARAMS")
    if mean_params and Path(mean_params).is_file():
        chmr_const.SMPL_MEAN_PARAMS_FILE = str(mean_params)
    from core.backbones import create_backbone
    from core.backbones.vit import Attention as ViTAttention
    from core.heads.smpl_head_cliff import build_smpl_head
    return create_backbone, ViTAttention, build_smpl_head


def _sdpa_attention_forward(self, x):
    B, N, C = x.shape
    qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    x = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
    x = x.transpose(1, 2).reshape(B, N, -1)
    x = self.proj(x)
    x = self.proj_drop(x)
    return x


class CameraHMRFrontend(nn.Module):
    """Zero-Lightning batched BF16 SDPA wrapper around CameraHMR (ViT-H/16 + CLIFF SMPL Decoder)."""

    def __init__(self, ckpt_path=None, use_sdpa=True):
        super().__init__()
        create_backbone, ViTAttention, build_smpl_head = _import_camerahmr_modules()
        if use_sdpa:
            ViTAttention.forward = _sdpa_attention_forward
        self.backbone = create_backbone()
        self.smpl_head = build_smpl_head()
        if ckpt_path is not None:
            self.load_checkpoint(ckpt_path)

    def load_checkpoint(self, ckpt_path):
        ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        clean = {}
        for k, v in sd.items():
            k2 = k[len("model."):] if k.startswith("model.") else k
            if k2.startswith("backbone.") or k2.startswith("smpl_head."):
                clean[k2] = v
        miss, unexp = self.load_state_dict(clean, strict=False)
        print(f"[CameraHMRFrontend] loaded {len(clean)} keys (missing={len(miss)}, unexpected={len(unexp)})", flush=True)

    @torch.no_grad()
    def forward_tokens(self, img_256x192, bbox_info):
        B = img_256x192.shape[0]
        feats = self.backbone(img_256x192)
        ctx = einops.rearrange(feats, "b c h w -> b (h w) c")
        init_pose = self.smpl_head.init_body_pose.expand(B, -1).to(dtype=ctx.dtype)
        init_betas = self.smpl_head.init_betas.expand(B, -1).to(dtype=ctx.dtype)
        init_cam = self.smpl_head.init_cam.expand(B, -1).to(dtype=ctx.dtype)
        bi = bbox_info.to(device=ctx.device, dtype=ctx.dtype)
        token = torch.cat([bi, init_pose, init_betas, init_cam], dim=1)[:, None, :]
        token_out = self.smpl_head.transformer(token, context=ctx).squeeze(1)
        pose_6d = self.smpl_head.decpose(token_out) + init_pose
        betas = self.smpl_head.decshape(token_out) + init_betas
        cam = self.smpl_head.deccam(token_out) + init_cam
        return token_out, pose_6d, betas, cam

    def export_decpose_head(self, out_path):
        d = {
            "decpose_weight": self.smpl_head.decpose.weight.detach().float().cpu().clone(),
            "decpose_bias": self.smpl_head.decpose.bias.detach().float().cpu().clone(),
            "init_body_pose": self.smpl_head.init_body_pose.detach().float().cpu().clone(),
            "deccam_weight": self.smpl_head.deccam.weight.detach().float().cpu().clone(),
            "deccam_bias": self.smpl_head.deccam.bias.detach().float().cpu().clone(),
            "init_cam": self.smpl_head.init_cam.detach().float().cpu().clone(),
        }
        torch.save(d, str(out_path))
        return d

    def export_full_prior_head(self, out_path, smpl_to_smplx_M):
        d = self.export_decpose_head(out_path)
        d.update({
            "decshape_weight": self.smpl_head.decshape.weight.detach().float().cpu().clone(),
            "decshape_bias": self.smpl_head.decshape.bias.detach().float().cpu().clone(),
            "init_betas": self.smpl_head.init_betas.detach().float().cpu().clone(),
            "smpl_to_smplx_M": smpl_to_smplx_M.detach().float().cpu().clone(),
        })
        torch.save(d, str(out_path))
        return d
