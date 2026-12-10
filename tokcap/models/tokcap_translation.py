"""TokCap translation token decoder and causal camera-space integrator."""
from __future__ import annotations

from typing import Optional
import torch
from torch import Tensor, nn

TRANS_LEVELS = (64, 64, 64, 32, 32, 32)


class TokCapTranslationCodec(nn.Module):
    """Stores frozen per-axis asinh-companding buffers and decodes translation tokens."""

    def __init__(self, levels=TRANS_LEVELS):
        super().__init__()
        self.levels = tuple(int(n) for n in levels)
        if len(self.levels) != 6 or min(self.levels) < 2:
            raise ValueError(levels)
        self.max_bins = max(self.levels)
        self.register_buffer("levels_tensor", torch.tensor(self.levels), persistent=False)
        self.register_buffer("center", torch.zeros(6))
        self.register_buffer("robust_scale", torch.ones(6))
        self.register_buffer("compand_span", torch.ones(6))
        self.register_buffer("half_range", torch.ones(6))

    @property
    def mask_id(self):
        return -1

    def denormalize(self, values):
        return self.center + self.robust_scale * torch.sinh(values * self.compand_span)

    def indices_to_scalars(self, indices):
        if indices.shape[-1] != 6:
            raise ValueError(indices.shape)
        return 2 * indices.float() / (self.levels_tensor.to(indices.device) - 1) - 1

    def decode_indices(self, indices):
        return self.denormalize(self.indices_to_scalars(indices))

    def valid_bins(self, device=None):
        device = self.center.device if device is None else device
        return torch.arange(self.max_bins, device=device)[None] < self.levels_tensor.to(device)[:, None]

    def bin_centers(self, device=None, dtype=None):
        device = self.center.device if device is None else device
        dtype = self.center.dtype if dtype is None else dtype
        levels = self.levels_tensor.to(device)
        index = torch.arange(self.max_bins, device=device)[None].minimum(levels[:, None] - 1)
        scalars = 2 * index.to(dtype) / (levels[:, None] - 1) - 1
        return (
            self.center.to(device=device, dtype=dtype)[:, None]
            + self.robust_scale.to(device=device, dtype=dtype)[:, None]
            * torch.sinh(scalars * self.compand_span.to(device=device, dtype=dtype)[:, None])
        )


def weak_camera_to_translation(weak: Tensor, pcliff: Tensor) -> Tensor:
    scale = weak[..., 0].clamp(-6.0, 6.0).exp()
    depth = 2.0 / (scale * pcliff[..., 2].clamp_min(0.02))
    return torch.stack(
        (
            weak[..., 1] + depth * pcliff[..., 0],
            weak[..., 2] + depth * pcliff[..., 1],
            depth,
        ),
        -1,
    )


def integrate_decoded_features(
    decoded: Tensor,
    pcliff: Tensor,
    previous: Optional[Tensor] = None,
    *,
    fps: float = 30.0,
    anchor_gain: float = 0.08,
) -> tuple[Tensor, Tensor]:
    if decoded.shape[:-1] != pcliff.shape[:-1] or decoded.shape[-1] != 6:
        raise ValueError((decoded.shape, pcliff.shape))
    anchor = weak_camera_to_translation(decoded[..., :3], pcliff)
    velocity = decoded[..., 3:]
    output = []
    state = previous
    for index in range(decoded.shape[-2]):
        if state is None:
            state = anchor[..., index, :]
        else:
            proposed = state + velocity[..., index, :] / fps
            state = proposed + anchor_gain * (anchor[..., index, :] - proposed)
        output.append(state)
    if not output:
        raise ValueError("translation sequence must be nonempty")
    return torch.stack(output, -2), state
