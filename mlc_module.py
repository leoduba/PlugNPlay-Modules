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
 
def test_shape_preserved_same_channels():
    """Same in/out channels and identical spatial size => shape is unchanged."""
    x = torch.randn(2, 64, 32, 32)
    y = MLC(64)(x)
    assert y.shape == (2, 64, 32, 32), f"unexpected shape {tuple(y.shape)}"


def test_shape_channel_change():
    """Channel projection must work for arbitrary in/out widths."""
    x = torch.randn(2, 3, 17, 19)          # odd spatial size, small channel count
    y = MLC(3, 96)(x)
    assert y.shape == (2, 96, 17, 19), f"unexpected shape {tuple(y.shape)}"


def test_odd_channel_groupnorm():
    """Channel counts that do not divide 32 must not crash GroupNorm."""
    m = MLC(34, 34)
    y = m(torch.randn(1, 34, 8, 8))
    assert y.shape == (1, 34, 8, 8)


def test_masked_and_non_square_input():
    """Non-square feature maps (H != W) and batch size 1 are supported."""
    x = torch.randn(1, 48, 13, 29)
    y = MLC(48, 48)(x)
    assert y.shape == (1, 48, 13, 29)


def test_no_nan_or_inf():
    """Forward pass must produce finite values."""
    torch.manual_seed(0)
    y = MLC(32)(torch.randn(2, 32, 16, 16))
    assert torch.isfinite(y).all(), "output contains NaN/Inf"


def test_gradients_flow():
    """Backward pass must populate the input gradient."""
    x = torch.randn(2, 16, 12, 12, requires_grad=True)
    y = MLC(16, 16)(x)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_parameter_count_is_lightweight():
    """Sanity check that the block stays lightweight (no dense layers)."""
    m = MLC(64, 64)
    n = sum(p.numel() for p in m.parameters())
    # 1x1 embed + 3x3 branch + 1x1 branch + 1x1 refine, ~ 64*64*(1+9+1+1) + norms
    assert n < 100_000, f"unexpectedly heavy: {n} params"


def test_mlcb_two_modalities():
    """MLCB maps HSI and LiDAR to aligned feature maps."""
    hsi = torch.randn(2, 30, 16, 16)
    lidar = torch.randn(2, 4, 16, 16)
    f_hsi, f_lidar = MLCB(30, 4, 64)(hsi, lidar)
    assert f_hsi.shape == (2, 64, 16, 16)
    assert f_lidar.shape == (2, 64, 16, 16)


if __name__ == "__main__":
    tests = [fn for name, fn in sorted(globals().items())
             if name.startswith("test_") and callable(fn)]
    print(f"running {len(tests)} tests on MLC\n" + "-" * 40)
    for fn in tests:
        fn()
        print(f"  PASS  {fn.__name__}")
    print("-" * 40)
    print("ALL TESTS PASSED")
