"""TokCap Stage 1: CameraHMR-conditioned discrete body articulation token predictor."""
import math
import torch
from torch import nn
import torch.nn.functional as F


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class RoPECache(nn.Module):
    def __init__(self, head_dim, base=10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, length, device, dtype):
        t = torch.arange(length, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        return freqs.cos()[None, None].to(dtype), freqs.sin()[None, None].to(dtype)


class DropPath(nn.Module):
    def __init__(self, prob=0.0):
        super().__init__()
        self.prob = float(prob)

    def forward(self, x):
        return x


class RoPEBlock(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1, drop_path=0.1, cross=False):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.dp1 = DropPath(drop_path)

        self.cross = cross
        if cross:
            self.norm_c = nn.LayerNorm(dim)
            self.norm_kv = nn.LayerNorm(dim)
            self.q_c = nn.Linear(dim, dim)
            self.kv_c = nn.Linear(dim, 2 * dim)
            self.out_c = nn.Linear(dim, dim)
            self.dp_c = DropPath(drop_path)

        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )
        self.dp2 = DropPath(drop_path)

    def forward(self, x, cos, sin, valid_mask, kv_ctx=None):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        attn_bias = torch.zeros((b, 1, 1, t), dtype=q.dtype, device=q.device)
        attn_bias.masked_fill_(~valid_mask, -1e4)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias, dropout_p=0.0)
        x = x + self.dp1(self.drop(self.out(h.transpose(1, 2).reshape(b, t, d))))

        if self.cross and kv_ctx is not None:
            qc = self.q_c(self.norm_c(x)).reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
            kc, vc = self.kv_c(self.norm_kv(kv_ctx)).reshape(b, t, 2, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
            qc, kc = apply_rope(qc, cos, sin), apply_rope(kc, cos, sin)
            hc = F.scaled_dot_product_attention(qc, kc, vc, attn_mask=attn_bias, dropout_p=0.0)
            x = x + self.dp_c(self.drop(self.out_c(hc.transpose(1, 2).reshape(b, t, d))))

        x = x + self.dp2(self.ff(self.norm2(x)))
        return x


class CameraHMRPosePrior(nn.Module):
    """Frozen CameraHMR linear pose + weak-perspective camera prior used strictly as input condition."""

    def __init__(self, path):
        super().__init__()
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.register_buffer("w_pose", d["decpose_weight"].float())
        self.register_buffer("b_pose", d["decpose_bias"].float())
        self.register_buffer("init_pose", d["init_body_pose"].float().reshape(-1))
        self.register_buffer("w_cam", d["deccam_weight"].float())
        self.register_buffer("b_cam", d["deccam_bias"].float())
        self.register_buffer("init_cam", d["init_cam"].float().reshape(-1))

    @torch.no_grad()
    def forward(self, pimg, available=None):
        raw = F.linear(pimg.float(), self.w_pose, self.b_pose) + self.init_pose
        cam = F.linear(pimg.float(), self.w_cam, self.b_cam) + self.init_cam
        x = raw.reshape(*raw.shape[:-1], 24, 2, 3)
        a1, a2 = x[..., 0, :], x[..., 1, :]
        b1 = F.normalize(a1, dim=-1, eps=1e-6)
        b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1, eps=1e-6)
        b3 = torch.linalg.cross(b1, b2, dim=-1)
        rotmat = torch.stack((b1, b2, b3), dim=-1)
        body_rm = rotmat[..., 1:22, :, :]
        body_6d = body_rm[..., :2, :].reshape(*raw.shape[:-1], 126)
        if available is not None:
            m = available[..., None].to(body_6d.dtype)
            body_6d = body_6d * m
            cam = cam * m
        return body_6d, cam


class TokCapStage1ConditionFusion(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.pimg_proj = nn.Sequential(
            nn.LayerNorm(1024),
            nn.Dropout(dropout),
            nn.Linear(1024, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.prior_proj = nn.Sequential(
            nn.LayerNorm(126 + 3),
            nn.Linear(126 + 3, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.pimg_avail = nn.Embedding(2, dim)
        self.pcliff_proj = nn.Sequential(
            nn.Linear(3, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.pcliff_avail = nn.Embedding(2, dim)
        self.kpt_joint = nn.Linear(4, 64)
        self.kpt_id = nn.Embedding(17, 64)
        self.kpt_attn = nn.Linear(64, 1)
        self.kpt_proj = nn.Sequential(nn.Linear(64, dim), nn.GELU())
        self.kpt_raw = nn.Sequential(nn.LayerNorm(51), nn.Linear(51, dim), nn.GELU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.kpt_raw[-1].weight)
        nn.init.zeros_(self.kpt_raw[-1].bias)
        self.kpt_avail = nn.Embedding(2, dim)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, cond, prior_6d, prior_cam):
        b, t = cond["pimg"].shape[:2]
        dtype = cond["pimg"].dtype
        pimg_av = cond["pimg_available"].bool() & cond["frame_valid"].bool()
        pcliff_av = cond["pcliff_available"].bool() & cond["frame_valid"].bool()

        pimg_in = torch.nan_to_num(cond["pimg"]) * pimg_av[..., None].to(dtype)
        prior_in = torch.cat([prior_6d, prior_cam], dim=-1).to(dtype) * pimg_av[..., None].to(dtype)
        h_vis = self.pimg_proj(pimg_in) + self.prior_proj(prior_in) + self.pimg_avail(pimg_av.long())

        pcliff_in = torch.nan_to_num(cond["pcliff"]).to(dtype) * pcliff_av[..., None].to(dtype)
        h_cam = self.pcliff_proj(pcliff_in) + self.pcliff_avail(pcliff_av.long())

        joints = cond["kpt"].to(dtype).reshape(b, t, 17, 3)
        present = torch.isfinite(joints).all(-1) & (joints[..., 2] > 0) & cond["frame_valid"].bool()[..., None]
        joints = torch.nan_to_num(joints)
        j_in = torch.cat([joints, (~present)[..., None].to(dtype)], dim=-1)
        j_h = F.gelu(self.kpt_joint(j_in) + self.kpt_id.weight)
        w = self.kpt_attn(j_h).squeeze(-1).masked_fill(~present, -1e4).softmax(dim=-1)
        has_kpt = present.any(dim=-1)
        j_pool = (j_h * w[..., None]).sum(dim=-2) * has_kpt[..., None].to(dtype)
        vis_kpt = torch.where(present[..., None], joints, torch.zeros_like(joints)).flatten(-2)
        h_kpt = (self.kpt_proj(j_pool) + self.kpt_raw(vis_kpt)) * has_kpt[..., None].to(dtype) + self.kpt_avail(has_kpt.long())

        return self.out_norm(h_vis + h_cam + h_kpt)


class TokCapStage1(nn.Module):
    """TokCap Stage 1 strictly discrete 1-level FSQ body token predictor."""

    def __init__(
        self,
        levels=(8, 8, 8, 8, 8, 8, 4, 4),
        block=4,
        dim=512,
        enc_depth=3,
        dec_depth=6,
        heads=8,
        dropout=0.1,
        drop_path=0.1,
        prior_head_path=None,
    ):
        super().__init__()
        self.levels = tuple(int(l) for l in levels)
        self.num_axes = len(self.levels)
        self.max_level = max(self.levels)
        self.bits_per_frame = float(sum(math.log2(l) for l in self.levels))
        assert self.bits_per_frame <= 22.0001
        self.block = int(block)
        self.mask_id = self.max_level
        self.dim = int(dim)

        lev = torch.tensor(self.levels, dtype=torch.float32)
        bins = torch.arange(self.max_level, dtype=torch.float32)
        valid_mask = bins[None, :] < lev[:, None]
        self.register_buffer("_levels", lev)
        self.register_buffer("_half_width", (lev - 1.0) / 2.0)
        self.register_buffer("_valid_mask", valid_mask)

        # Attribute name retained as `hmr2_prior` for strict checkpoint state_dict compatibility.
        self.hmr2_prior = CameraHMRPosePrior(prior_head_path)
        for p in self.hmr2_prior.parameters():
            p.requires_grad_(False)

        self.cond_fusion = TokCapStage1ConditionFusion(dim, dropout=dropout)
        self.rope = RoPECache(dim // heads)
        self.block_phase_embed = nn.Embedding(self.block, dim)

        self.cond_blocks = nn.ModuleList(
            [
                RoPEBlock(dim, heads, dropout=dropout, drop_path=drop_path * (i / max(1, enc_depth)), cross=False)
                for i in range(enc_depth)
            ]
        )
        self.cond_norm = nn.LayerNorm(dim)

        self.axis_in_embeds = nn.ModuleList([nn.Embedding(l, dim) for l in self.levels])
        self.coord_in_proj = nn.Sequential(
            nn.Linear(self.num_axes, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.body_in_norm = nn.LayerNorm(dim)
        self.mask_embed = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.body_obs_embed = nn.Embedding(2, dim)

        self.cond_to_dec = nn.Linear(dim, dim)
        self.dec_blocks = nn.ModuleList(
            [
                RoPEBlock(dim, heads, dropout=dropout, drop_path=drop_path * (i / max(1, dec_depth)), cross=True)
                for i in range(dec_depth)
            ]
        )
        self.dec_norm = nn.LayerNorm(dim)

        self.axis_heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(dim, l),
                )
                for l in self.levels
            ]
        )
        self.axis_fb_embeds = nn.ModuleList([nn.Embedding(l, dim) for l in self.levels[:-1]])

    def empty_ids(self, valid):
        return torch.full((*valid.shape, self.num_axes), self.mask_id, dtype=torch.long, device=valid.device)

    def embed_body_ids(self, body_ids, valid, dtype):
        is_vis = valid & (body_ids >= 0).all(dim=-1) & (body_ids < self.mask_id).all(dim=-1)
        emb = 0
        coords = []
        for a, l in enumerate(self.levels):
            d_a = body_ids[..., a].clamp(0, l - 1)
            emb = emb + self.axis_in_embeds[a](d_a).to(dtype)
            coords.append(d_a.float() / self._half_width[a] - 1.0)
        emb = self.body_in_norm(emb + self.coord_in_proj(torch.stack(coords, dim=-1).to(dtype)))
        mask_tok = self.mask_embed.to(dtype).expand_as(emb)
        return torch.where(is_vis[..., None], emb, mask_tok) + self.body_obs_embed(is_vis.long()).to(dtype)

    def forward(self, cond, body_ids, ar_mode="hard"):
        """Predict per-axis discrete logits and argmax digits (`ar_mode` in {'hard', 'soft'})."""
        b, t = cond["pimg"].shape[:2]
        valid = cond["frame_valid"].bool()
        pimg_av = cond["pimg_available"].bool() & valid

        prior_6d, prior_cam = self.hmr2_prior(cond["pimg"], pimg_av)
        c_tok = self.cond_fusion(cond, prior_6d, prior_cam)
        phase = torch.arange(t, device=c_tok.device) % self.block
        phase_emb = self.block_phase_embed(phase)[None].to(c_tok.dtype)
        c_tok = c_tok + phase_emb

        cos, sin = self.rope(t, c_tok.device, c_tok.dtype)
        safe_valid = valid.clone()
        empty_rows = ~safe_valid.any(dim=1)
        if empty_rows.any():
            safe_valid[empty_rows, 0] = True
        v_mask = safe_valid[:, None, None, :]

        for blk in self.cond_blocks:
            c_tok = blk(c_tok, cos, sin, v_mask)
        c_ctx = self.cond_norm(c_tok)

        b_emb = self.embed_body_ids(body_ids, valid, c_ctx.dtype)
        h = b_emb + self.cond_to_dec(c_ctx) + phase_emb
        for blk in self.dec_blocks:
            h = blk(h, cos, sin, v_mask, kv_ctx=c_ctx)
        h = self.dec_norm(h)

        logits_padded = h.new_full((b, t, self.num_axes, self.max_level), -1e9, dtype=torch.float32)
        pred_digits = torch.zeros((b, t, self.num_axes), dtype=torch.long, device=h.device)
        state = h
        for a, l in enumerate(self.levels):
            lg = self.axis_heads[a](state)
            logits_padded[:, :, a, :l] = lg.float()
            d_hard = lg.argmax(dim=-1)
            pred_digits[:, :, a] = d_hard
            if a < self.num_axes - 1:
                emb_w = self.axis_fb_embeds[a].weight.to(state.dtype)
                if ar_mode == "hard":
                    fb = F.embedding(d_hard, emb_w)
                elif ar_mode == "soft":
                    fb = torch.matmul(lg.float().softmax(dim=-1).to(state.dtype), emb_w)
                else:
                    raise ValueError(f"Unsupported ar_mode: {ar_mode}")
                state = state + fb

        return dict(logits=logits_padded, pred_digits=pred_digits)
