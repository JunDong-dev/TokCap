"""TokCap 1-Level Single-Stream Block-4 FSQ Body Pose Tokenizer (inference decoder)."""
import math

import torch
from torch import nn
import torch.nn.functional as F

MAX_BITS_PER_FRAME = 22.0001


def ortho_6d(x):
    a = F.normalize(x[..., :3], dim=-1, eps=1e-6)
    b = x[..., 3:] - (a * x[..., 3:]).sum(-1, keepdim=True) * a
    b = F.normalize(b, dim=-1, eps=1e-6)
    c = torch.linalg.cross(a, b, dim=-1)
    rotmat = torch.stack((a, b, c), dim=-2)
    rot6d = torch.cat((a, b), dim=-1)
    return rot6d, rotmat


class FrameLayerNorm1D(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.ln = nn.LayerNorm(width)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class LocalResBlock1D(nn.Module):
    def __init__(self, width, kernel_size=3, dilation=1, res_scale=0.5):
        super().__init__()
        self.pad = ((kernel_size - 1) // 2) * dilation
        self.res_scale = float(res_scale)
        self.norm1 = FrameLayerNorm1D(width)
        self.conv1 = nn.Conv1d(width, width, kernel_size, dilation=dilation, padding=0)
        self.norm2 = FrameLayerNorm1D(width)
        self.conv2 = nn.Conv1d(width, width, 1, padding=0)

    def forward(self, x):
        h = F.silu(self.norm1(x))
        if self.pad > 0:
            h = F.pad(h, (self.pad, self.pad), mode="replicate")
        h = self.conv1(h)
        h = self.conv2(F.silu(self.norm2(h)))
        return x + self.res_scale * h


class PointwiseRes1D(nn.Module):
    def __init__(self, width, res_scale=0.5):
        super().__init__()
        self.res_scale = float(res_scale)
        self.norm = FrameLayerNorm1D(width)
        self.fc1 = nn.Conv1d(width, width * 2, 1)
        self.fc2 = nn.Conv1d(width * 2, width, 1)

    def forward(self, x):
        return x + self.res_scale * self.fc2(F.silu(self.fc1(self.norm(x))))


class SingleLevelFSQ(nn.Module):
    """Symmetric 1-level FSQ latent mapper (<= 22.00 bit/frame)."""

    def __init__(self, levels):
        super().__init__()
        self.levels = tuple(int(l) for l in levels)
        self.num_axes = len(self.levels)
        self.max_level = max(self.levels)
        self.bits_per_token = float(sum(math.log2(l) for l in self.levels))
        assert self.bits_per_token <= MAX_BITS_PER_FRAME
        lev = torch.tensor(self.levels, dtype=torch.float32)
        half_w = (lev - 1.0) / 2.0
        bins = torch.arange(self.max_level, dtype=torch.float32)
        valid_mask = bins[None, :] < lev[:, None]
        self.register_buffer("_levels", lev)
        self.register_buffer("_half_width", half_w)
        self.register_buffer("_bins", bins)
        self.register_buffer("_valid_mask", valid_mask)

    def digits_to_latent(self, digits):
        return digits.float() / self._half_width - 1.0

    def logits_to_expected_latent(self, logits, temperature=1.0):
        masked = logits.float().masked_fill(~self._valid_mask[None, None, :, :], -1e9)
        probs = (masked / temperature).softmax(dim=-1)
        exp_digits = (probs * self._bins[: logits.shape[-1]]).sum(dim=-1)
        return exp_digits / self._half_width - 1.0


class DirectBlockEncoder(nn.Module):
    """Retained for strict checkpoint state_dict compatibility."""

    def __init__(self, in_dim, width, out_dim, block, dilations, zero_last=False):
        super().__init__()
        self.block = int(block)
        self.out_dim = int(out_dim)
        self.stem = nn.Conv1d(in_dim * block, width, 3, padding=0)
        layers = []
        for d in dilations:
            layers.append(LocalResBlock1D(width, 3, d))
            layers.append(PointwiseRes1D(width))
        self.blocks = nn.ModuleList(layers)
        self.head_norm = FrameLayerNorm1D(width)
        self.head_mid = nn.Conv1d(width, width, 1)
        self.head_out = nn.Conv1d(width, out_dim * block, 1)
        if zero_last:
            nn.init.zeros_(self.head_out.weight)
            nn.init.zeros_(self.head_out.bias)


class TokCapTokenizer(nn.Module):
    """TokCap 1-level Block-4 FSQ body tokenizer with wide residual decoder and smoothness tail."""

    def __init__(
        self,
        levels=(8, 8, 8, 8, 8, 8, 4, 4),
        block=4,
        enc_width=512,
        dec_width=1024,
        tail_width=256,
        dec_dilations=(1, 2),
        enc_dilations=(1, 2, 4, 2, 1),
        refine_rounds=0,
        mean=None,
        std=None,
    ):
        super().__init__()
        self.levels = tuple(int(l) for l in levels)
        self.block = int(block)
        self.down = 1
        self.enc_width = int(enc_width)
        self.dec_width = int(dec_width)
        self.tail_width = int(tail_width)
        self.enc_dilations = tuple(int(d) for d in enc_dilations)
        self.dec_dilations = tuple(int(d) for d in dec_dilations)
        self.refine_rounds = int(refine_rounds)

        self.quantizer = SingleLevelFSQ(self.levels)
        self.num_axes = self.quantizer.num_axes
        self.code_dim = self.num_axes
        self.bits_per_frame = self.quantizer.bits_per_token / self.down
        assert self.bits_per_frame <= MAX_BITS_PER_FRAME

        if mean is None:
            mean = torch.zeros(126, dtype=torch.float32)
        if std is None:
            std = torch.ones(126, dtype=torch.float32)
        self.register_buffer("mean", mean.float().reshape(126))
        self.register_buffer("std", std.float().reshape(126).clamp_min(1e-4))

        self.encoder = DirectBlockEncoder(126, enc_width, self.code_dim, self.block, self.enc_dilations, zero_last=False)
        if self.refine_rounds > 0:
            self.refine_enc = DirectBlockEncoder(252, enc_width, self.code_dim, self.block, self.enc_dilations, zero_last=True)
        else:
            self.refine_enc = None

        self.dec_in = nn.Sequential(
            nn.Conv1d(self.code_dim * self.block, dec_width, 1),
            nn.SiLU(),
            FrameLayerNorm1D(dec_width),
            nn.Conv1d(dec_width, dec_width, 1),
        )
        dec_layers = []
        for d in self.dec_dilations:
            dec_layers.append(LocalResBlock1D(dec_width, 3, d))
            dec_layers.append(PointwiseRes1D(dec_width))
        self.dec_blocks = nn.ModuleList(dec_layers)
        self.dec_norm = FrameLayerNorm1D(dec_width)
        self.dec_out = nn.Conv1d(dec_width, 126 * self.block, 3, padding=0)

        if self.tail_width > 0:
            self.tail_in = nn.Conv1d(126, tail_width, 1)
            self.tail_blocks = nn.ModuleList([
                LocalResBlock1D(tail_width, 3, 1),
                LocalResBlock1D(tail_width, 3, 1),
            ])
            self.tail_norm = FrameLayerNorm1D(tail_width)
            self.tail_out = nn.Conv1d(tail_width, 126, 3, padding=0)
            nn.init.zeros_(self.tail_out.weight)
            nn.init.zeros_(self.tail_out.bias)
        else:
            self.tail_in = None

    def _pad_to_block(self, x):
        T = x.shape[1]
        rem = T % self.block
        if rem == 0:
            return x, T
        pad = self.block - rem
        last = x[:, -1:, :].expand(-1, pad, -1)
        return torch.cat([x, last], dim=1), T

    def _block_unpatch(self, y_blk):
        B, BC, Tb = y_blk.shape
        C = BC // self.block
        return y_blk.transpose(1, 2).reshape(B, Tb * self.block, C)

    def decode_latent_norm(self, z_q):
        z_pad, orig_T = self._pad_to_block(z_q)
        B, T, D = z_pad.shape
        Tb = T // self.block
        zb = z_pad.reshape(B, Tb, self.block, D).permute(0, 3, 2, 1).reshape(B, D * self.block, Tb)
        h = self.dec_in(zb)
        for blk in self.dec_blocks:
            h = blk(h)
        h = F.silu(self.dec_norm(h))
        y_blk = self.dec_out(F.pad(h, (1, 1), mode="replicate"))
        x_norm = self._block_unpatch(y_blk)[:, :orig_T]
        if self.tail_in is not None:
            th = self.tail_in(x_norm.transpose(1, 2))
            for tblk in self.tail_blocks:
                th = tblk(th)
            th = F.silu(self.tail_norm(th))
            delta = self.tail_out(F.pad(th, (1, 1), mode="replicate")).transpose(1, 2)
            x_norm = x_norm + delta
        return x_norm

    def decode_latent(self, z_q):
        x_norm = self.decode_latent_norm(z_q)
        raw = x_norm * self.std + self.mean
        rot6d, rotmat = ortho_6d(raw.reshape(*raw.shape[:-1], 21, 6))
        return rot6d.reshape(*raw.shape[:-1], 126), rotmat

    def decode_ids(self, digits):
        return self.decode_latent(self.quantizer.digits_to_latent(digits))

    def decode_logits_expected(self, logits, temperature=1.0):
        return self.decode_latent(self.quantizer.logits_to_expected_latent(logits, temperature=temperature))
