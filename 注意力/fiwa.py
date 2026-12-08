"""
FIWAM: Fisher Information-Assisted Wasserstein Attention Mechanism
==================================================================

面向眼底多类别病灶图像分割的费舍尔信息辅助 Wasserstein 注意力机制。

论文: "Fisher Information-Assisted Wasserstein Attention Mechanism for
       Image Segmentation in Multiclass Fundus Lesion"
      V. N. V. Ratna Shyam, Niladri B. Puhan, arXiv:2612.05156 (2026)

模块特点
--------
* 输入 / 输出均为 (B, C, H, W)，即插即用；
* 不引入任何额外可训练参数（全部由输入特征统计量闭式求解）；
* 先按 Fisher 信息最优阈值把特征空间划分为显著特征 S 与背景特征 B，
  再用 Wasserstein 距离导出对称注意力权重 alpha_s = 1 + alpha、
  alpha_b = 1 - alpha，对 S 增强、对 B 抑制。

实现对应论文公式
----------------
(2)  离散 Fisher 信息度量 FIM
(3)(4)(5)(6) 显著 / 背景两部分 Fisher 信息与最优阈值
(7)  最优阈值等价形式
(8)(9) S_opt / B_opt 划分
(12) 平方 Wasserstein 距离 d
(13)(14)(15) 由二次方程闭式求解 alpha
(16)(17)(18) 特征增强与重组合
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["FIWAM"]


class FIWAM(nn.Module):
    """Fisher 信息辅助 Wasserstein 注意力模块（即插即用，无额外可训练参数）。

    Parameters
    ----------
    bins : int
        直方图级数 K，论文取 256。
    beta : float
        注意力因子 beta，控制 Wasserstein 距离被放大的倍数 (1 + beta)。
        论文示例中取 0.2 ~ 1.2。
    eps : float
        数值稳定项，避免除零 / 开根号出现 NaN。
    corr_segments : int
        计算显著 / 背景分布 Pearson 相关系数时的分段数，用于把长度不等的
        两组特征对齐成等长序列（论文未给出该对齐细节，此处为工程近似）。
    threshold_mode : {"argmin_term", "argmax_fim"}
        最优阈值求解策略：
        - "argmin_term"：论文式(7)，t* = argmin_t (p(x_{t+1}) - p(x_t))^2 / p(x_t)。
        - "argmax_fim" ：论文式(6)，t* = argmax_t FIM(t)。
          注意：按论文式(3)(4)(5) 的字面定义，FIM(t) 对任意 t 恒等于常数
          （见 README 说明），故本模式采用其等价的加权形式
          FIM(t) = Cp·Σ_{0..t}term + (1-Cp)·Σ_{t+1..L}term，使 argmax 有意义。
    clamp_alpha : bool
        是否把 alpha_b 截断到 >= 0，避免数值极端时背景被反相放大。
    hist_smooth : float
        直方图高斯平滑尺度（单位：bin），0 表示不平滑。用于抑制 bin 级噪声
        对阈值选取的干扰。
    return_aux : bool
        为 True 时 forward 返回 (y, aux)，aux 含阈值、alpha_s、alpha_b、
        Wasserstein 距离等中间量，便于调试与可视化。
    """

    def __init__(
        self,
        bins: int = 256,
        beta: float = 0.2,
        eps: float = 1e-6,
        corr_segments: int = 64,
        threshold_mode: str = "argmin_term",
        clamp_alpha: bool = True,
        hist_smooth: float = 3.0,
        return_aux: bool = False,
    ) -> None:
        super().__init__()
        if bins < 2:
            raise ValueError("bins must be >= 2")
        if threshold_mode not in ("argmin_term", "argmax_fim"):
            raise ValueError("threshold_mode must be 'argmin_term' or 'argmax_fim'")

        self.bins = int(bins)
        self.beta = float(beta)
        self.eps = float(eps)
        self.corr_segments = int(corr_segments)
        self.threshold_mode = threshold_mode
        self.clamp_alpha = bool(clamp_alpha)
        self.hist_smooth = float(hist_smooth)
        self.return_aux = bool(return_aux)

    # ------------------------------------------------------------------ #
    # 内部工具
    # ------------------------------------------------------------------ #
    def _minmax(self, x: torch.Tensor) -> torch.Tensor:
        """按样本做 min-max 归一化到 [0, 1]，得到论文中的 level 空间。"""
        b = x.shape[0]
        xf = x.reshape(b, -1)
        mn = xf.amin(dim=1, keepdim=True)
        mx = xf.amax(dim=1, keepdim=True)
        rng = (mx - mn).clamp_min(self.eps)
        return (xf - mn) / rng

    def _hist_prob(self, xn: torch.Tensor):
        """对归一化特征做 bins 级直方图，返回概率分布 p 与 bin 索引。"""
        b, n = xn.shape
        idx = torch.clamp(
            (xn * (self.bins - 1)).round().long(), 0, self.bins - 1
        )
        hist = torch.zeros(b, self.bins, device=xn.device, dtype=xn.dtype)
        hist.scatter_add_(1, idx, torch.ones_like(xn))
        p = hist / float(max(n, 1))
        return p, idx

    def _smooth(self, p: torch.Tensor) -> torch.Tensor:
        """对直方图做高斯平滑，抑制 bin 级噪声对阈值选取的干扰。"""
        if self.hist_smooth <= 0:
            return p
        radius = max(1, int(3 * self.hist_smooth))
        xs = torch.arange(-radius, radius + 1, device=p.device, dtype=p.dtype)
        kernel = torch.exp(-0.5 * (xs / self.hist_smooth) ** 2)
        kernel = kernel / kernel.sum()
        padded = torch.nn.functional.pad(p.unsqueeze(1), (radius, radius), mode="reflect")
        out = torch.nn.functional.conv1d(padded, kernel.view(1, 1, -1))
        return out.squeeze(1)

    def _optimal_threshold(self, p: torch.Tensor):
        """返回最优阈值的 bin 索引 t*；同时给出相邻 bin 的 Fisher 信息项。

        term_i = (p(x_{i+1}) - p(x_i))^2 / p(x_i)，即论文式(2) 的被加项。
        """
        eps = self.eps
        dp = p[:, 1:] - p[:, :-1]                 # (B, L-1)
        term = (dp * dp) / (p[:, :-1] + eps)      # (B, L-1)

        if self.threshold_mode == "argmin_term":
            t = torch.argmin(term, dim=1)         # 论文式(7)
        else:
            # 论文式(6)：argmax_t FIM(t)。
            # 按式(3)(4)(5) 字面定义 FIM(t) 恒为常数，这里改用等价加权形式。
            cum = torch.cumsum(term, dim=1)
            total = cum[:, -1:]
            cp = torch.cumsum(p[:, :-1], dim=1)   # 背景累积概率 Cp(t)
            fim = cp * cum + (1.0 - cp) * (total - cum)
            t = torch.argmax(fim, dim=1)
        return t, term

    def _seg_series(self, xn: torch.Tensor, mask: torch.Tensor, n_seg: int) -> torch.Tensor:
        """把某类（S 或 B）特征按位置等分成 n_seg 段并取段内均值。

        用于把长度不等的两组元素对齐成等长序列，从而可计算 Pearson 相关系数。
        空段以该类全局均值填充。
        """
        b, n = xn.shape
        n_seg = max(1, min(int(n_seg), n))
        k = (n + n_seg - 1) // n_seg
        total = n_seg * k
        if total > n:
            pad = total - n
            xn = torch.cat([xn, xn.new_zeros(b, pad)], dim=1)
            mask = torch.cat([mask, mask.new_zeros(b, pad)], dim=1)

        xv = xn.reshape(b, n_seg, k)
        mv = mask.reshape(b, n_seg, k)
        cnt = mv.sum(dim=2)
        seg = (xv * mv).sum(dim=2) / cnt.clamp_min(1.0)

        glob = (xn * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        seg = torch.where(cnt > 0, seg, glob.expand_as(seg))
        return seg

    def _pearson(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """逐样本 Pearson 相关系数，a、b 形状均为 (B, n)。

        分母外加 eps 是必要的：当某类分段序列退化为常数时，标准差为 0，
        sqrt 在 0 处反传会产生 NaN。
        """
        a = a - a.mean(dim=1, keepdim=True)
        b = b - b.mean(dim=1, keepdim=True)
        cov = (a * b).sum(dim=1)
        denom = torch.sqrt(
            (a * a).sum(dim=1) * (b * b).sum(dim=1) + self.eps
        ).clamp_min(1e-8)
        return (cov / denom).clamp(-1.0, 1.0)

    # ------------------------------------------------------------------ #
    # 前向
    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor):
        if x.dim() != 4:
            raise ValueError("FIWAM expects a 4D tensor of shape (B, C, H, W)")

        b, c, h, w = x.shape

        # 步骤 1：归一化到 [0, 1] 并做 256 级直方图统计
        xn = self._minmax(x)                     # (B, C*H*W)

        with torch.no_grad():                    # 直方图与阈值选取不可微
            p, _ = self._hist_prob(xn.detach())
            p = self._smooth(p)
            t, _ = self._optimal_threshold(p)    # (B,) bin 索引
            thr = (t.to(x.dtype) / max(self.bins - 1, 1)).reshape(b, 1)

        # 步骤 2：划分显著特征空间 S 与背景特征空间 B（式 8、9）
        mask_s = (xn >= thr).to(x.dtype)         # (B, N)
        mask_b = 1.0 - mask_s

        # 步骤 3：统计两类的均值、标准差（式 12 所需）
        s_cnt = mask_s.sum(dim=1).clamp_min(1.0)
        b_cnt = mask_b.sum(dim=1).clamp_min(1.0)

        mu_s = (xn * mask_s).sum(dim=1) / s_cnt
        mu_b = (xn * mask_b).sum(dim=1) / b_cnt
        var_s = ((xn - mu_s[:, None]) ** 2 * mask_s).sum(dim=1) / s_cnt
        var_b = ((xn - mu_b[:, None]) ** 2 * mask_b).sum(dim=1) / b_cnt
        sigma_s = torch.sqrt(var_s + self.eps)
        sigma_b = torch.sqrt(var_b + self.eps)

        # 步骤 4：Pearson 相关系数（式 12 所需）
        seg_s = self._seg_series(xn, mask_s, self.corr_segments)
        seg_b = self._seg_series(xn, mask_b, self.corr_segments)
        rho = self._pearson(seg_s, seg_b)

        # 步骤 5：平方 Wasserstein 距离（式 12）
        d = (
            (mu_s - mu_b) ** 2
            + (sigma_s - sigma_b) ** 2
            + 2.0 * sigma_s * sigma_b * (1.0 - rho)
        )

        # 步骤 6：闭式求解对称注意力权重（式 14、15）
        z = (mu_s ** 2 - mu_b ** 2) + (sigma_s ** 2 - sigma_b ** 2)
        ld = (
            (mu_s + mu_b) ** 2
            + (sigma_s + sigma_b) ** 2
            - 2.0 * sigma_s * sigma_b * (1.0 - rho)
        ).clamp_min(self.eps)

        alpha = (-z + torch.sqrt(z ** 2 + self.beta * d * ld + self.eps)) / ld
        alpha_s = 1.0 + alpha
        alpha_b = 1.0 - alpha
        if self.clamp_alpha:
            alpha_b = alpha_b.clamp_min(0.0)

        # 步骤 7：显著增强 + 背景抑制，按原位置重组合（式 16-18）
        weight = (alpha_s[:, None] * mask_s + alpha_b[:, None] * mask_b).reshape_as(x)
        y = x * weight

        if self.return_aux:
            aux = {
                "threshold_bin": t,
                "threshold": thr.reshape(b),
                "alpha_s": alpha_s,
                "alpha_b": alpha_b,
                "wasserstein_sq": d,
                "mu_s": mu_s,
                "mu_b": mu_b,
                "sigma_s": sigma_s,
                "sigma_b": sigma_b,
                "rho": rho,
            }
            return y, aux
        return y


if __name__ == "__main__":
    torch.manual_seed(0)
    module = FIWAM(beta=0.2, return_aux=True)
    demo = torch.randn(2, 8, 32, 32)
    out, info = module(demo)
    print("input :", tuple(demo.shape))
    print("output:", tuple(out.shape))
    print("threshold:", info["threshold"].tolist())
    print("alpha_s  :", [round(v, 4) for v in info["alpha_s"].tolist()])
    print("alpha_b  :", [round(v, 4) for v in info["alpha_b"].tolist()])
    print("W^2(d)   :", [round(v, 6) for v in info["wasserstein_sq"].tolist()])
