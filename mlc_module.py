"""
Multiscale Local Convolution (MLC) -- plug-and-play PyTorch module
==================================================================

Implementation of the module described in:

    WIMNet: A Whole-Image-Based Mamba Network for Joint Hyperspectral
    and LiDAR Classification   (IEEE TGRS, 2026)
    https://doi.org/10.1109/TGRS.2026.3703805

Design contract
---------------
MLC keeps the standard tensor layout (B, C, H, W) -> (B, C_out, H, W) and does
NOT change the spatial resolution, so it can be dropped in place of any
1x1 / 3x3 convolution block inside an existing CNN.

Pipeline (as stated in the paper)
---------------------------------
    X (B, C, H, W)
      -> 1x1 conv + GroupNorm + SiLU ......... channel embedding      -> F
      -> F -> 3x3 conv + GroupNorm + SiLU .... local spatial context  -> F1
         F -> 1x1 conv + GroupNorm + SiLU .... channel features       -> F2
      -> F1 + F2 (element-wise add) .......... multiscale fusion
      -> 1x1 conv + GroupNorm + SiLU ......... refinement             -> Y (B, C_out, H, W)

The two parallel branches give the block two different receptive fields, which
is what lets it capture local spatial context at multiple scales.
"""

import torch
import torch.nn as nn

__all__ = ["MLC", "MLCB"]


def _largest_valid_groups(channels: int, max_groups: int = 32) -> int:
    """Return the largest `g <= max_groups` such that `channels % g == 0`.

    `nn.GroupNorm` requires num_channels % num_groups == 0. Choosing the group
    count automatically keeps MLC usable for arbitrary channel widths
    (e.g. 3, 17, 34) instead of raising a shape error.
    """
    g = min(max_groups, channels)
    while g > 1 and channels % g != 0:
        g -= 1
    return g


def _norm_act(channels: int, max_groups: int = 32) -> nn.Sequential:
    """GroupNorm + SiLU, the normalization/activation pairing used throughout MLC."""
    return nn.Sequential(
        nn.GroupNorm(_largest_valid_groups(channels, max_groups), channels),
        nn.SiLU(inplace=True),
    )


class MLC(nn.Module):
    """Multiscale Local Convolution block.

    Args:
        in_channels:  number of input channels C.
        out_channels: number of output channels C'. Defaults to ``in_channels``.
        mid_channels: hidden width of the embedding F. Defaults to ``out_channels``.
        num_groups:   upper bound for the GroupNorm group count (auto-reduced so
                      that it always divides the channel count).

    Shape:
        - input:  (B, in_channels, H, W)
        - output: (B, out_channels, H, W)   # H, W unchanged
    """

    def __init__(self, in_channels: int, out_channels: int = None,
                 mid_channels: int = None, num_groups: int = 32):
        super().__init__()
        out_channels = out_channels or in_channels
        mid_channels = mid_channels or out_channels

        # 1) channel embedding: X -> F
        self.embed = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            _norm_act(mid_channels, num_groups),
        )

        # 2) two parallel multiscale branches operating on F
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            _norm_act(mid_channels, num_groups),
        )
        self.branch1x1 = nn.Sequential(
            nn.Conv2d(mid_channels, mid_channels, kernel_size=1, bias=False),
            _norm_act(mid_channels, num_groups),
        )

        # 3) refinement after fusion: F1 + F2 -> Y
        self.refine = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
            _norm_act(out_channels, num_groups),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.embed(x)                      # F
        f = self.branch3x3(f) + self.branch1x1(f)   # F1 + F2
        return self.refine(f)                  # Y


class MLCB(nn.Module):
    """Multiscale Local Convolution Block for two modalities (HSI + LiDAR).

    A thin two-stream wrapper around :class:`MLC`, matching the "MLCB" stage of
    the WIMNet architecture (Fig. 3): each modality is mapped to a shared width
    and passed through its own MLC, producing two aligned feature maps that the
    downstream Mamba branches consume.

    Shape:
        - inputs:  x_hsi  (B, C_h, H, W), x_lidar (B, C_l, H, W)
        - outputs: (F_hsi, F_lidar), each (B, out_channels, H, W)
    """

    def __init__(self, in_channels_hsi: int, in_channels_lidar: int,
                 out_channels: int, num_groups: int = 32):
        super().__init__()
        self.hsi = MLC(in_channels_hsi, out_channels, num_groups=num_groups)
        self.lidar = MLC(in_channels_lidar, out_channels, num_groups=num_groups)

    def forward(self, x_hsi: torch.Tensor, x_lidar: torch.Tensor):
        return self.hsi(x_hsi), self.lidar(x_lidar)
