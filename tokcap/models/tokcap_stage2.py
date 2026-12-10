"""TokCap Stage 2: Discrete residual root (res3aa), companded translation, and residual shape (res_beta) predictor."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from pytorch3d.transforms import axis_angle_to_matrix

from tokcap_stage1 import RoPECache, RoPEBlock
from tokcap_translation import TRANS_LEVELS

AUX_GROUPS = ("root", "trans", "beta")
RESROOT_LEVELS = (128, 128, 128)
BETA_LEVELS = (64,) * 10


class ResidualAxisAngleRootCodec(nn.Module):
    """3-axis asinh-companded 128-bin discrete residual axis-angle root decoder (21 bits/frame)."""

    def __init__(self, bins=128, scale=0.15, span=3.0):
        super().__init__()
        self.bins = int(bins)
        self.levels = (self.bins, self.bins, self.bins)
        self.register_buffer("scale", torch.full((3,), float(scale)))
        self.register_buffer("span", torch.full((3,), float(span)))

    def denormalize(self, scalars):
        return self.scale * torch.sinh(scalars * self.span)

    def indices_to_scalars(self, indices):
        return 2.0 * indices.float() / float(self.bins - 1) - 1.0

    def decode_indices(self, indices):
        return self.denormalize(self.indices_to_scalars(indices))

    def bin_centers(self, device=None, dtype=torch.float32):
        dev = self.scale.device if device is None else device
        s = torch.linspace(-1.0, 1.0, self.bins, device=dev, dtype=dtype)
        return self.scale.to(dev, dtype)[:, None] * torch.sinh(s[None, :] * self.span.to(dev, dtype)[:, None])

    def compose_matrix(self, R_prior, aa_pred):
        dR = axis_angle_to_matrix(aa_pred.float())
        return R_prior.float() @ dR


class ResidualBetaCodec(nn.Module):
    """10-axis asinh-companded 64-bin discrete residual SMPL-X shape decoder (60 bits/frame)."""

    def __init__(self, bins=64, scale=0.35, span=3.0):
        super().__init__()
        self.bins = int(bins)
        self.levels = (self.bins,) * 10
        self.register_buffer("scale", torch.full((10,), float(scale)))
        self.register_buffer("span", torch.full((10,), float(span)))

    def denormalize(self, scalars):
        return self.scale * torch.sinh(scalars.float() * self.span)

    def indices_to_scalars(self, indices):
        return 2.0 * indices.float() / float(self.bins - 1) - 1.0

    def decode_indices(self, indices):
        return self.denormalize(self.indices_to_scalars(indices))

    def bin_centers(self, device=None, dtype=torch.float32):
        dev = self.scale.device if device is None else device
        s = torch.linspace(-1.0, 1.0, self.bins, device=dev, dtype=dtype)
        return self.scale.to(dev, dtype)[:, None] * torch.sinh(s[None, :] * self.span.to(dev, dtype)[:, None])

    def compose(self, beta_prior, delta_pred):
        return beta_prior.float() + delta_pred.float()


class AuxGroupInputEncoder(nn.Module):
    """Encodes committed/masked discrete auxiliary token IDs (-1 = masked)."""

    def __init__(self, levels, dim):
        super().__init__()
        self.levels = tuple(int(l) for l in levels)
        self.num_axes = len(self.levels)
        self.embeds = nn.ModuleList([nn.Embedding(l + 1, dim) for l in self.levels])
        self.coord_proj = nn.Sequential(nn.Linear(self.num_axes, dim), nn.GELU(), nn.Linear(dim, dim))
        self.obs_embed = nn.Embedding(2, dim)
        self.norm = nn.LayerNorm(dim)
        self.register_buffer("_half", (torch.tensor(self.levels, dtype=torch.float32) - 1.0) / 2.0)

    def forward(self, ids, valid):
        obs = (ids >= 0).all(dim=-1) & valid.bool()
        emb = 0.0
        coords = []
        for a, l in enumerate(self.levels):
            aid = ids[..., a]
            ok = (aid >= 0) & (aid < l) & valid.bool()
            idx = torch.where(ok, aid.clamp(0, l - 1), torch.full_like(aid, l))
            emb = emb + self.embeds[a](idx)
            c = (idx.float() - self._half[a]) / self._half[a].clamp_min(1.0)
            coords.append(torch.where(ok, c, torch.zeros_like(c)))
        coords_t = torch.stack(coords, dim=-1).to(emb.dtype)
        return self.norm(emb / math.sqrt(self.num_axes) + self.coord_proj(coords_t) + self.obs_embed(obs.long()))


class FactorizedMLPDiscreteHead(nn.Module):
    """Factorized per-axis MLP classification head outputting discrete logits [B, T, D, max_level]."""

    def __init__(self, dim, levels, hidden=256):
        super().__init__()
        self.levels = tuple(int(l) for l in levels)
        self.num_axes = len(self.levels)
        self.max_level = max(self.levels)
        self.norm = nn.LayerNorm(dim)
        self.heads = nn.ModuleList(
            [nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, l)) for l in self.levels]
        )

    def forward(self, h, ar_mode="hard"):
        del ar_mode
        b, t, _ = h.shape
        x = self.norm(h)
        logits_full = h.new_full((b, t, self.num_axes, self.max_level), -1e9, dtype=torch.float32)
        for a, l in enumerate(self.levels):
            logits_full[:, :, a, :l] = self.heads[a](x).float()
        return logits_full


class FactorizedDiscreteHead(nn.Module):
    """Factorized per-axis linear classification head for shape tokens (10 x 64)."""

    def __init__(self, dim, levels):
        super().__init__()
        self.levels = tuple(int(l) for l in levels)
        self.num_axes = len(self.levels)
        self.max_level = max(self.levels)
        self.norm = nn.LayerNorm(dim)
        self.heads = nn.ModuleList([nn.Linear(dim, l) for l in self.levels])

    def forward(self, h):
        b, t, _ = h.shape
        x = self.norm(h)
        logits_full = h.new_full((b, t, self.num_axes, self.max_level), -1e9, dtype=torch.float32)
        for a, l in enumerate(self.levels):
            logits_full[:, :, a, :l] = self.heads[a](x).float()
        return logits_full


class CameraHMRFullPrior(nn.Module):
    """Frozen CameraHMR linear heads exposing pose, weak-perspective camera, and SMPL-to-SMPL-X shape priors."""

    def __init__(self, path):
        super().__init__()
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.register_buffer("w_pose", d["decpose_weight"].float())
        self.register_buffer("b_pose", d["decpose_bias"].float())
        self.register_buffer("init_pose", d["init_body_pose"].float().reshape(-1))
        self.register_buffer("w_cam", d["deccam_weight"].float())
        self.register_buffer("b_cam", d["deccam_bias"].float())
        self.register_buffer("init_cam", d["init_cam"].float().reshape(-1))
        self.register_buffer("w_shape", d["decshape_weight"].float())
        self.register_buffer("b_shape", d["decshape_bias"].float())
        self.register_buffer("init_betas", d["init_betas"].float().reshape(-1))
        self.register_buffer("M_s2x", d["smpl_to_smplx_M"].float())

    @torch.no_grad()
    def forward(self, pimg, pcliff, pimg_avail=None, pcliff_avail=None):
        p = pimg.float()
        raw = F.linear(p, self.w_pose, self.b_pose) + self.init_pose
        cam = F.linear(p, self.w_cam, self.b_cam) + self.init_cam
        beta_smpl = F.linear(p, self.w_shape, self.b_shape) + self.init_betas
        beta_prior = F.linear(beta_smpl, self.M_s2x).clamp(-6.0, 6.0)

        x = raw.reshape(*raw.shape[:-1], 24, 2, 3)
        a1, a2 = x[..., 0, :], x[..., 1, :]
        b1 = F.normalize(a1, dim=-1, eps=1e-6)
        b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1, eps=1e-6)
        b3 = torch.linalg.cross(b1, b2, dim=-1)
        rotmat = torch.stack((b1, b2, b3), dim=-1)

        root_rm = rotmat[..., 0, :, :]
        root_6d = root_rm[..., :2, :].reshape(*raw.shape[:-1], 6)
        body_rm = rotmat[..., 1:22, :, :]
        body_6d = body_rm[..., :2, :].reshape(*raw.shape[:-1], 126)

        s = cam[..., 0].clamp(0.05, 20.0)
        log_s = s.log()
        pcliff_f = torch.nan_to_num(pcliff.float())
        z = (2.0 / (s * pcliff_f[..., 2].clamp_min(0.02))).clamp(0.25, 35.0)
        tx_3d = (cam[..., 1] + z * pcliff_f[..., 0]).clamp(-20.0, 20.0)
        ty_3d = (cam[..., 2] + z * pcliff_f[..., 1]).clamp(-20.0, 20.0)
        trans_3d = torch.stack((tx_3d, ty_3d, z), dim=-1)
        dtrans_3d = torch.zeros_like(trans_3d)
        if trans_3d.shape[1] > 1:
            dtrans_3d[:, 1:] = (trans_3d[:, 1:] - trans_3d[:, :-1]).clamp(-2.0, 2.0)

        cam_feat = torch.stack((log_s, cam[..., 1].clamp(-10.0, 10.0), cam[..., 2].clamp(-10.0, 10.0)), dim=-1)

        if pimg_avail is not None:
            m = pimg_avail[..., None].float()
            root_6d = root_6d * m
            body_6d = body_6d * m
            cam_feat = cam_feat * m
            beta_prior = beta_prior * m
            mc = (pimg_avail.bool() & pcliff_avail.bool())[..., None].float() if pcliff_avail is not None else m
            trans_3d = trans_3d * mc
            dtrans_3d = dtrans_3d * mc
            if mc.shape[1] > 1:
                dtrans_3d[:, 1:] = dtrans_3d[:, 1:] * mc[:, :-1]

        return dict(
            root_6d=root_6d,
            body_6d=body_6d,
            cam_feat=cam_feat,
            trans_3d=trans_3d,
            dtrans_3d=dtrans_3d,
            beta_prior=beta_prior,
        )


class TokCapStage2ConditionFusion(nn.Module):
    """Fuses visual features, CameraHMR priors, CLIFF bbox, camera angular velocity, keypoints, and Stage 1 body tokens."""

    def __init__(self, dim, body_levels, dropout=0.1):
        super().__init__()
        self.body_levels = tuple(int(l) for l in body_levels)
        self.num_body_axes = len(self.body_levels)

        self.pimg_proj = nn.Sequential(nn.LayerNorm(1024), nn.Dropout(dropout), nn.Linear(1024, dim), nn.GELU(), nn.Linear(dim, dim))
        self.prior_proj = nn.Sequential(nn.LayerNorm(141), nn.Linear(141, dim), nn.GELU(), nn.Linear(dim, dim))
        self.geom_prior_proj = nn.Sequential(nn.LayerNorm(15), nn.Linear(15, dim), nn.GELU(), nn.Linear(dim, dim))
        self.beta_prior_proj = nn.Sequential(nn.LayerNorm(10), nn.Linear(10, dim), nn.GELU(), nn.Linear(dim, dim))
        self.pimg_avail = nn.Embedding(2, dim)

        self.pcliff_proj = nn.Sequential(nn.LayerNorm(6), nn.Linear(6, dim), nn.GELU(), nn.Linear(dim, dim))
        self.pcliff_avail = nn.Embedding(2, dim)
        self.pang_proj = nn.Sequential(nn.LayerNorm(6), nn.Linear(6, dim), nn.GELU(), nn.Linear(dim, dim))
        self.pang_avail = nn.Embedding(2, dim)

        self.kpt_joint = nn.Linear(4, 64)
        self.kpt_id = nn.Embedding(17, 64)
        self.kpt_score = nn.Linear(64, 1)
        self.kpt_pool_proj = nn.Linear(64, dim)
        self.kpt_flat_proj = nn.Sequential(nn.LayerNorm(51), nn.Linear(51, dim), nn.GELU(), nn.Linear(dim, dim))

        self.body_emb = nn.ModuleList([nn.Embedding(l + 1, dim) for l in self.body_levels])
        self.body_coord_proj = nn.Linear(self.num_body_axes, dim)
        self.body_norm = nn.LayerNorm(dim)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, cond, prior, body_ids):
        b, t = cond["pimg"].shape[:2]
        dev = cond["pimg"].device
        dtype = self.pimg_proj[2].weight.dtype
        valid = cond["frame_valid"].bool()

        pimg_av = (cond["pimg_available"].bool() & valid).long()
        pimg_in = cond["pimg"].to(dtype) * pimg_av[..., None].to(dtype)

        geom15 = torch.cat((prior["root_6d"], prior["cam_feat"], prior["trans_3d"], prior["dtrans_3d"]), dim=-1).to(dtype)
        prior141 = torch.cat((geom15, prior["body_6d"].to(dtype)), dim=-1)
        beta10 = prior["beta_prior"].to(dtype)
        h_vis = (
            self.pimg_proj(pimg_in)
            + self.prior_proj(prior141)
            + self.geom_prior_proj(geom15)
            + self.beta_prior_proj(beta10)
            + self.pimg_avail(pimg_av)
        )

        pc_av = (cond["pcliff_available"].bool() & valid).long()
        pc = cond["pcliff"].to(dtype) * pc_av[..., None].to(dtype)
        dpc = torch.zeros_like(pc)
        if t > 1:
            dpc[:, 1:] = (pc[:, 1:] - pc[:, :-1]) * (pc_av[:, 1:] & pc_av[:, :-1])[..., None].to(dtype)
        h_cam = self.pcliff_proj(torch.cat((pc, dpc), dim=-1)) + self.pcliff_avail(pc_av)

        if "pang" in cond and "pang_available" in cond:
            pa_av = (cond["pang_available"].bool() & valid).long()
            pa_in = cond["pang"].to(dtype) * pa_av[..., None].to(dtype)
        else:
            pa_av = torch.zeros((b, t), dtype=torch.long, device=dev)
            pa_in = torch.zeros((b, t, 6), dtype=dtype, device=dev)
        h_pang = self.pang_proj(pa_in) + self.pang_avail(pa_av)

        kpt = cond["kpt"].to(dtype).reshape(b, t, 17, 3)
        conf = kpt[..., 2:3].clamp(0.0, 1.0) * valid[..., None, None].to(dtype)
        xy = kpt[..., :2].clamp(-5.0, 5.0) * (conf > 0.05).to(dtype)
        kf = torch.cat((xy, conf, (conf > 0.2).to(dtype)), dim=-1)
        kh = F.gelu(self.kpt_joint(kf) + self.kpt_id.weight[None, None])
        kw = (self.kpt_score(kh) + torch.log(conf.clamp_min(1e-4))).softmax(dim=2)
        h_kpt = self.kpt_pool_proj((kw * kh).sum(dim=2)) + self.kpt_flat_proj(torch.cat((xy, conf), dim=-1).reshape(b, t, 51))

        b_emb = 0.0
        b_coords = []
        for a, (emb, lv) in enumerate(zip(self.body_emb, self.body_levels)):
            idx = body_ids[..., a]
            is_obs = (idx >= 0) & (idx < lv) & valid
            safe = torch.where(is_obs, idx.clamp(0, lv - 1), torch.full_like(idx, lv))
            b_emb = b_emb + emb(safe)
            coord = 2.0 * safe.float() / float(lv - 1) - 1.0
            coord = torch.where(is_obs, coord, torch.zeros_like(coord))
            b_coords.append(coord)
        b_coords_t = torch.stack(b_coords, dim=-1).to(dtype)
        h_body = self.body_norm(b_emb / math.sqrt(self.num_body_axes) + self.body_coord_proj(b_coords_t))

        return self.out_norm(h_vis + h_cam + h_pang + h_kpt + h_body)


class TokCapStage2(nn.Module):
    """TokCap Stage 2 strictly discrete root (res3aa), translation, and shape (res_beta) predictor."""

    def __init__(
        self,
        body_levels=(8, 8, 8, 8, 8, 8, 4, 4),
        root_levels=RESROOT_LEVELS,
        trans_levels=TRANS_LEVELS,
        beta_levels=BETA_LEVELS,
        dim=512,
        enc_depth=3,
        dec_depth=6,
        heads=8,
        dropout=0.1,
        drop_path=0.1,
        prior_head_path=None,
    ):
        super().__init__()
        self.root_mode = "res3aa"
        self.beta_mode = "res_beta"
        self.body_levels = tuple(int(l) for l in body_levels)
        self.levels = dict(
            root=tuple(int(l) for l in root_levels),
            trans=tuple(int(l) for l in trans_levels),
            beta=tuple(int(l) for l in beta_levels),
        )
        self.dim = int(dim)

        self.prior_head = CameraHMRFullPrior(prior_head_path)
        for p in self.prior_head.parameters():
            p.requires_grad_(False)

        self.cond_fusion = TokCapStage2ConditionFusion(dim, self.body_levels, dropout=dropout)
        self.rope = RoPECache(dim // heads)
        self.cond_blocks = nn.ModuleList(
            [
                RoPEBlock(dim, heads, dropout=dropout, drop_path=drop_path * (i / max(1, enc_depth)), cross=False)
                for i in range(enc_depth)
            ]
        )
        self.cond_norm = nn.LayerNorm(dim)

        self.aux_encoders = nn.ModuleDict({g: AuxGroupInputEncoder(self.levels[g], dim) for g in AUX_GROUPS})
        self.cond_to_dec = nn.Linear(dim, dim)
        self.dec_in_norm = nn.LayerNorm(dim)
        self.dec_blocks = nn.ModuleList(
            [
                RoPEBlock(dim, heads, dropout=dropout, drop_path=drop_path * (i / max(1, dec_depth)), cross=True)
                for i in range(dec_depth)
            ]
        )
        self.dec_norm = nn.LayerNorm(dim)

        self.root_head = FactorizedMLPDiscreteHead(dim, self.levels["root"], hidden=256)
        self.trans_head = FactorizedMLPDiscreteHead(dim, self.levels["trans"], hidden=256)
        self.beta_head = FactorizedDiscreteHead(dim, self.levels["beta"])

    def empty_aux(self, frame_valid):
        b, t = frame_valid.shape
        dev = frame_valid.device
        return {g: torch.full((b, t, len(self.levels[g])), -1, dtype=torch.long, device=dev) for g in AUX_GROUPS}

    def forward(self, cond, body_ids, aux_ids, ar_mode="hard", return_prior=False):
        b, t = cond["pimg"].shape[:2]
        dev = cond["pimg"].device
        valid = cond["frame_valid"].bool()
        valid_attn = valid[:, None, None, :]

        prior = self.prior_head(
            cond["pimg"],
            cond["pcliff"],
            cond["pimg_available"].bool() & valid,
            cond["pcliff_available"].bool() & valid,
        )
        h_cond = self.cond_fusion(cond, prior, body_ids)
        cos, sin = self.rope(t, dev, h_cond.dtype)
        for blk in self.cond_blocks:
            h_cond = blk(h_cond, cos, sin, valid_attn)
        h_cond = self.cond_norm(h_cond)

        h_aux = (
            self.aux_encoders["root"](aux_ids["root"], valid)
            + self.aux_encoders["trans"](aux_ids["trans"], valid)
            + self.aux_encoders["beta"](aux_ids["beta"], valid)
        )
        x = self.dec_in_norm(h_aux + self.cond_to_dec(h_cond))
        for blk in self.dec_blocks:
            x = blk(x, cos, sin, valid_attn, kv_ctx=h_cond)
        x = self.dec_norm(x)

        out = dict(
            root=self.root_head(x, ar_mode=ar_mode),
            trans=self.trans_head(x, ar_mode=ar_mode),
            beta=self.beta_head(x),
        )
        if return_prior:
            out["prior_root6"] = prior["root_6d"]
            out["prior_beta"] = prior["beta_prior"]
        return out
