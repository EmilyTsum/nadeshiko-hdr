"""nadeshiko-hdr v4: DINOv2-B/14 SharedBackboneEns3 + Ambient Ridge Head + Composer v2.6.0 (Display P3 PQ).

Pure-PyTorch inference (zero HuggingFace / torchvision dependency) loading a single
self-contained safetensors checkpoint (backbone + 3 ensemble heads + specular head).

Key properties:
- Predicts LR semantic & specular maps ONCE per image, then reuses them across 1x / 2x / 4x.
- Composer v2.6.0 uses a DINOv2 CLS+Reg Ridge ambient scene brightness head (Huber-calibrated)
  plus 2-layer localized point-light boost (1,250-1,350 nits) on dark
  high-contrast point sources while preserving exact Layer-1 alternateHdrHeadroom clamping
  (no darkening of non-core highlights on 400-1000 nit displays).
- Strip processing for large HR inputs (e.g. 4x 5120x2880) with overlap=112 guarantees
  0-LSB seam exactness while keeping CPU 1-thread peak RSS < 2.0 GiB.
- Runnable as a standalone CLI subprocess so CPU workers reclaim 100% of PyTorch memory
  before AVIF encoding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MODEL_FILENAME = "nadeshiko-hdr-v4.safetensors"
MODEL_SHA256 = "25fc0eb8a204b6c8aa0c583fa77439edc03eacd798dcc7cd11d5860c321e5a71"
MODEL_VERSION = "v4"
COMPOSER_VERSION = "v2.6.0"
TEMP_K = 0.45

SDR_WHITE_NITS = 203.0
KNEE_NITS = 700.0
MAX_NITS = 1000.0
OVER_KNEE_NITS = 1000.0
OVER_MAX_NITS = 1400.0

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SMOOTH_STOPS = (0.0, 0.8, 1.6, 2.6)

# SMPTE ST 2084 (PQ) constants
_PQ_M1 = 2610.0 / 16384.0
_PQ_M2 = 2523.0 / 4096.0 * 128.0
_PQ_C1 = 3424.0 / 4096.0
_PQ_C2 = 2413.0 / 4096.0 * 32.0
_PQ_C3 = 2392.0 / 4096.0 * 32.0

# Exact D65 linear RGB & Ottosson Oklab conversion matrices
_M_709_TO_P3_NP = np.array(
    [
        [0.82246197, 0.17753803, 0.00000000],
        [0.03319420, 0.96680580, 0.00000000],
        [0.01708263, 0.07239744, 0.91051993],
    ],
    dtype=np.float32,
)
_M1_P3_TO_OKLMS_NP = np.array(
    [
        [0.48132729, 0.46206791, 0.05649560],
        [0.22883810, 0.65323440, 0.11795441],
        [0.08398602, 0.22427279, 0.69222084],
    ],
    dtype=np.float32,
)
_M1_709_TO_OKLMS_NP = np.array(
    [
        [0.41217646, 0.53627397, 0.05144037],
        [0.21190920, 0.68071787, 0.10739984],
        [0.08834481, 0.28185396, 0.63028087],
    ],
    dtype=np.float32,
)
_M2_OKLMS_TO_OKLAB_NP = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.7827717662, -0.8086757660],
    ],
    dtype=np.float32,
)
_M2_OKLAB_TO_OKLMS_NP = np.linalg.inv(_M2_OKLMS_TO_OKLAB_NP).astype(np.float32)
_M1_OKLMS_TO_P3_NP = np.linalg.inv(_M1_P3_TO_OKLMS_NP).astype(np.float32)

_MAT_CACHE: dict[tuple[str, torch.dtype, int], torch.Tensor] = {}


def _mat(arr: np.ndarray, ref: torch.Tensor) -> torch.Tensor:
    key = (str(ref.device), ref.dtype, id(arr))
    t = _MAT_CACHE.get(key)
    if t is None:
        t = torch.from_numpy(arr).to(device=ref.device, dtype=ref.dtype)
        _MAT_CACHE[key] = t
    return t


def _linear_transform(x: torch.Tensor, arr: np.ndarray) -> torch.Tensor:
    m = _mat(arr, x)
    return torch.einsum("ij,bjhw->bihw", m, x)


def _srgb_to_linear(srgb: torch.Tensor) -> torch.Tensor:
    s = srgb.clamp(0.0, 1.0)
    return torch.where(s <= 0.04045, s / 12.92, torch.pow(((s + 0.055) / 1.055).clamp(min=1e-7), 2.4))


def _srgb_luma(srgb_lin: torch.Tensor) -> torch.Tensor:
    return 0.21263901 * srgb_lin[:, 0:1] + 0.71516868 * srgb_lin[:, 1:2] + 0.07219232 * srgb_lin[:, 2:3]


def _p3_luma(p3_lin: torch.Tensor) -> torch.Tensor:
    return 0.22897456 * p3_lin[:, 0:1] + 0.69173852 * p3_lin[:, 1:2] + 0.07928691 * p3_lin[:, 2:3]


def _nits_to_pq(nits: torch.Tensor) -> torch.Tensor:
    y = (nits / 10000.0).clamp(min=0.0, max=1.0)
    ym1 = torch.pow(y.clamp(min=1e-12), _PQ_M1)
    pq = torch.pow(((_PQ_C1 + _PQ_C2 * ym1) / (1.0 + _PQ_C3 * ym1)).clamp(min=1e-12), _PQ_M2)
    return torch.where(y > 0.0, pq, torch.zeros_like(pq))


def _pq_to_nits(pq: torch.Tensor) -> torch.Tensor:
    p = torch.pow(pq.clamp(0.0, 1.0), 1.0 / _PQ_M2)
    num = (p - _PQ_C1).clamp(min=0.0)
    den = (_PQ_C2 - _PQ_C3 * p).clamp(min=1e-12)
    return 10000.0 * torch.pow(num / den, 1.0 / _PQ_M1)


def _srgb_linear_to_oklab(srgb_lin: torch.Tensor) -> torch.Tensor:
    lms = _linear_transform(srgb_lin, _M1_709_TO_OKLMS_NP)
    lms_c = torch.sign(lms) * torch.pow(lms.abs().clamp(min=1e-12), 1.0 / 3.0)
    return _linear_transform(lms_c, _M2_OKLMS_TO_OKLAB_NP)


def _p3_linear_to_oklab(p3_lin: torch.Tensor) -> torch.Tensor:
    lms = _linear_transform(p3_lin, _M1_P3_TO_OKLMS_NP)
    lms_c = torch.sign(lms) * torch.pow(lms.abs().clamp(min=1e-12), 1.0 / 3.0)
    return _linear_transform(lms_c, _M2_OKLMS_TO_OKLAB_NP)


def _oklab_to_p3_linear(oklab: torch.Tensor) -> torch.Tensor:
    lms_c = _linear_transform(oklab, _M2_OKLAB_TO_OKLMS_NP)
    lms = lms_c * lms_c * lms_c
    return _linear_transform(lms, _M1_OKLMS_TO_P3_NP)


def _smoothstep(e0: float, e1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _sm(e0: float, e1: float, v: float) -> float:
    t = max(0.0, min(1.0, (v - e0) / (e1 - e0)))
    return t * t * (3.0 - 2.0 * t)


def _gaussian_blur_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.1:
        return x
    radius = max(1, int(math.ceil(sigma * 3.0)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    k1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1d = k1d / k1d.sum()
    c = x.shape[1]
    kh = k1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    kv = k1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    h_in, w_in = x.shape[-2], x.shape[-1]
    pad_x = "reflect" if w_in > radius else "replicate"
    pad_y = "reflect" if h_in > radius else "replicate"
    out = F.pad(x, (radius, radius, 0, 0), mode=pad_x)
    out = F.conv2d(out, kh, groups=c)
    out = F.pad(out, (0, 0, radius, radius), mode=pad_y)
    return F.conv2d(out, kv, groups=c)


def _box_filter(x: torch.Tensor, r: int) -> torch.Tensor:
    k = 2 * r + 1
    pad_x = "reflect" if x.shape[-1] > r else "replicate"
    pad_y = "reflect" if x.shape[-2] > r else "replicate"
    out = F.avg_pool2d(F.pad(x, (r, r, 0, 0), mode=pad_x), kernel_size=(1, k), stride=1)
    return F.avg_pool2d(F.pad(out, (0, 0, r, r), mode=pad_y), kernel_size=(k, 1), stride=1)


def _gray_guided_filter(guide: torch.Tensor, p: torch.Tensor, r: int = 4, eps: float = 0.01) -> torch.Tensor:
    m_i = _box_filter(guide, r)
    m_p = _box_filter(p, r)
    cov = _box_filter(guide * p, r) - m_i * m_p
    var = _box_filter(guide * guide, r) - m_i * m_i
    a = cov / (var + eps)
    b = m_p - a * m_i
    return _box_filter(a, r) * guide + _box_filter(b, r)


def _morph_erode(x: torch.Tensor, r: int) -> torch.Tensor:
    k = 2 * r + 1
    return -F.max_pool2d(-F.pad(x, (r, r, r, r), mode="replicate"), k, stride=1)


def _morph_dilate(x: torch.Tensor, r: int) -> torch.Tensor:
    k = 2 * r + 1
    return F.max_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), k, stride=1)


_GEODESIC_OFFSETS: tuple[tuple[int, int, float], ...] = tuple(
    (dy, dx, math.hypot(dy, dx))
    for dy in (-1, 0, 1)
    for dx in (-1, 0, 1)
    if (dy, dx) != (0, 0)
)


def _morph_close(x: torch.Tensor, r: int) -> torch.Tensor:
    return _morph_erode(_morph_dilate(x, r), r)


def _morph_open(x: torch.Tensor, r: int) -> torch.Tensor:
    return _morph_dilate(_morph_erode(x, r), r)


def _asf_open_close(x: torch.Tensor, r: int = 2) -> torch.Tensor:
    """Alternating sequential filter: removes thin bright AND dark strand lines while keeping step edges."""
    for k in range(1, r + 1):
        x = _morph_close(_morph_open(x, k), k)
    return x


def _masked_gaussian_blur(x: torch.Tensor, w: torch.Tensor, sigma: float) -> torch.Tensor:
    return _gaussian_blur_2d(x * w, sigma) / _gaussian_blur_2d(w, sigma).clamp(min=1e-4)


def _scharr_mag(t: torch.Tensor) -> torch.Tensor:
    kx = t.new_tensor([[3.0, 0.0, -3.0], [10.0, 0.0, -10.0], [3.0, 0.0, -3.0]]) / 32.0
    c = t.shape[1]
    tp = F.pad(t, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(tp, kx.view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c)
    gy = F.conv2d(tp, kx.t().contiguous().view(1, 1, 3, 3).repeat(c, 1, 1, 1), groups=c)
    return torch.sqrt((gx * gx + gy * gy).sum(dim=1, keepdim=True) + 1e-12)


def _geodesic_propagate(
    seed: torch.Tensor,
    cost: torch.Tensor,
    lab: torch.Tensor,
    max_dist: float = 260.0,
    max_iter: int = 300,
    check_every: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """8-neighbor min-plus geodesic distance from seed pixels, carrying nearest-seed lightness."""
    d = torch.where(seed > 0.5, torch.zeros_like(cost), torch.full_like(cost, max_dist))
    lab = torch.where(seed > 0.5, lab, torch.zeros_like(lab))
    h, w = cost.shape[-2:]
    cp = F.pad(cost, (1, 1, 1, 1), mode="replicate")
    for it in range(1, max_iter + 1):
        dp = F.pad(d, (1, 1, 1, 1), value=max_dist)
        lp = F.pad(lab, (1, 1, 1, 1), value=0.0)
        best, blab = d, lab
        for dy, dx, step_len in _GEODESIC_OFFSETS:
            sl = (slice(None), slice(None), slice(1 + dy, 1 + dy + h), slice(1 + dx, 1 + dx + w))
            cand = dp[sl] + step_len * 0.5 * (cp[sl] + cost)
            upd = cand < best - 1e-6
            best = torch.where(upd, cand, best)
            blab = torch.where(upd, lp[sl], blab)
        if it % check_every == 0:
            done = not bool((best < d - 1e-4).any())
            d, lab = best, blab
            if done:
                break
        else:
            d, lab = best, blab
    return d, lab


def _white_top_hat(luma: torch.Tensor, r: int = 4) -> torch.Tensor:
    opened = _morph_dilate(_morph_erode(luma, r), r)
    return (luma - opened).clamp(min=0.0)


def _apply_v4_hdr_transform(
    srgb: torch.Tensor,
    gain: torch.Tensor,
    sat_delta: torch.Tensor,
    knee: float = KNEE_NITS,
    max_nits: float = MAX_NITS,
) -> torch.Tensor:
    srgb_lin = _srgb_to_linear(srgb)
    p3_base = _linear_transform(srgb_lin, _M_709_TO_P3_NP).clamp(min=0.0)
    # Shoulder compression decided by pre-expansion peak so expanded highlights stay luminous.
    base_peak = p3_base.max(dim=1, keepdim=True).values * (gain * SDR_WHITE_NITS)
    over = (base_peak - knee).clamp(min=0.0)
    span = max(max_nits - knee, 1.0)
    comp_peak = knee + span * (over / (over + span))
    s_tm = torch.where(base_peak > knee, comp_peak / base_peak.clamp(min=1e-6), torch.ones_like(base_peak))

    ok = _p3_linear_to_oklab(p3_base)
    l_ch, a_ch, b_ch = ok[:, 0:1], ok[:, 1:2], ok[:, 2:3]
    target_m = (1.0 + sat_delta).clamp(min=1.0, max=1.15)
    # Fixed 7-step Oklab bisection keeps hue exact and is strictly strip-safe.
    lo = torch.ones_like(target_m)
    hi = target_m
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        cand = _oklab_to_p3_linear(torch.cat([l_ch, a_ch * mid, b_ch * mid], dim=1))
        in_gamut = cand.min(dim=1, keepdim=True).values >= 0.0
        lo = torch.where(in_gamut, mid, lo)
        hi = torch.where(in_gamut, hi, mid)
    m_eff = 1.0 + (lo - 1.0) * 0.85
    p3_in = _oklab_to_p3_linear(torch.cat([l_ch, a_ch * m_eff, b_ch * m_eff], dim=1)).clamp(min=0.0)
    p3_nits = p3_in * (gain * SDR_WHITE_NITS) * s_tm
    # Scale-only peak cap preserves hue.
    out_peak = p3_nits.max(dim=1, keepdim=True).values
    cap_scale = torch.where(out_peak > max_nits, max_nits / out_peak.clamp(min=1e-6), torch.ones_like(out_peak))
    return _nits_to_pq((p3_nits * cap_scale).clamp(min=0.0, max=max_nits))


def _compute_anime_skin_blush_mask(srgb_lin: torch.Tensor) -> torch.Tensor:
    oklab = _srgb_linear_to_oklab(srgb_lin)
    l_ch, a_ch, b_ch = oklab[:, 0:1], oklab[:, 1:2], oklab[:, 2:3]
    c_ch = torch.sqrt(a_ch * a_ch + b_ch * b_ch + 1e-8)
    hue = torch.atan2(b_ch, a_ch) * (180.0 / math.pi)

    pale_skin = (
        _smoothstep(0.58, 0.76, l_ch)
        * (1.0 - _smoothstep(0.985, 0.996, l_ch))
        * _smoothstep(0.009, 0.015, c_ch)
        * (1.0 - _smoothstep(0.046, 0.062, c_ch))
        * _smoothstep(16.0, 24.0, hue)
        * (1.0 - _smoothstep(64.0, 74.0, hue))
    )
    skin_context = _smoothstep(0.05, 0.25, _gaussian_blur_2d(pale_skin, 14.0))
    cheek_blush = (
        _smoothstep(0.58, 0.72, l_ch)
        * (1.0 - _smoothstep(0.955, 0.988, l_ch))
        * _smoothstep(0.020, 0.036, c_ch)
        * (1.0 - _smoothstep(0.115, 0.16, c_ch))
        * _smoothstep(-6.0, 6.0, hue)
        * (1.0 - _smoothstep(32.0, 44.0, hue))
        * skin_context
    )
    raw = torch.maximum(pale_skin, cheek_blush)
    smooth = _gaussian_blur_2d(raw, 2.5)
    return torch.maximum(raw, 0.85 * smooth).clamp(0.0, 1.0)


def _compute_broad_skin_mask_v4(srgb_lin: torch.Tensor) -> torch.Tensor:
    base_skin = _compute_anime_skin_blush_mask(srgb_lin)
    ok = _srgb_linear_to_oklab(srgb_lin)
    l_ch, a_ch, b_ch = ok[:, 0:1], ok[:, 1:2], ok[:, 2:3]
    c_ch = torch.sqrt(a_ch * a_ch + b_ch * b_ch + 1e-8)
    hue = torch.atan2(b_ch, a_ch) * (180.0 / math.pi)
    skin_ctx = _smoothstep(0.03, 0.20, _gaussian_blur_2d(base_skin, 18.0))
    skin_shadow = (
        _smoothstep(0.45, 0.62, l_ch)
        * (1.0 - _smoothstep(0.92, 0.98, l_ch))
        * _smoothstep(0.025, 0.050, c_ch)
        * (1.0 - _smoothstep(0.125, 0.165, c_ch))
        * _smoothstep(8.0, 18.0, hue)
        * (1.0 - _smoothstep(58.0, 72.0, hue))
        * skin_ctx
    )
    combined = torch.maximum(base_skin, 0.90 * skin_shadow)
    return torch.maximum(combined, 0.85 * _gaussian_blur_2d(combined, 2.0)).clamp(0.0, 1.0)


def _compute_area_white_mask(srgb_lin: torch.Tensor) -> torch.Tensor:
    oklab = _srgb_linear_to_oklab(srgb_lin)
    c_ch = torch.sqrt(oklab[:, 1:2] ** 2 + oklab[:, 2:3] ** 2 + 1e-8)
    luma = _srgb_luma(srgb_lin)
    white_px = ((luma - 0.65) / 0.20).clamp(0.0, 1.0) * ((0.075 - c_ch) / 0.055).clamp(0.0, 1.0)
    area_white = _gaussian_blur_2d(white_px, 12.0).clamp(0.0, 1.0)
    return ((area_white - 0.22) / 0.28).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# Pure-PyTorch DINOv2-B/14 with 4 Register Tokens (matches HF Dinov2WithRegistersModel)
# ---------------------------------------------------------------------------


class _PatchEmbeddings(nn.Module):
    def __init__(self, patch_size: int = 14, embed_dim: int = 768) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.projection = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.projection(pixel_values).flatten(2).transpose(1, 2)


class _Dinov2Embeddings(nn.Module):
    def __init__(self, embed_dim: int = 768, patch_size: int = 14, num_registers: int = 4, num_positions: int = 1370) -> None:
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_embeddings = nn.Parameter(torch.zeros(1, num_positions, embed_dim))
        self.register_tokens = nn.Parameter(torch.zeros(1, num_registers, embed_dim))
        self.patch_embeddings = _PatchEmbeddings(patch_size=patch_size, embed_dim=embed_dim)

    def _interpolate_pos_encoding(self, embeddings: torch.Tensor, height: int, width: int) -> torch.Tensor:
        num_patches = embeddings.shape[1] - 1
        num_positions = self.position_embeddings.shape[1] - 1
        if num_patches == num_positions and height == width:
            return self.position_embeddings

        class_pos = self.position_embeddings[:, 0]
        patch_pos = self.position_embeddings[:, 1:]
        dim = embeddings.shape[-1]
        p = self.patch_embeddings.patch_size
        h_out = height // p
        w_out = width // p
        sqrt_n = int(round(num_positions ** 0.5))

        patch_pos = patch_pos.reshape(1, sqrt_n, sqrt_n, dim).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos.to(dtype=torch.float32),
            size=(h_out, w_out),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).to(dtype=self.position_embeddings.dtype)
        patch_pos = patch_pos.permute(0, 2, 3, 1).view(1, -1, dim)
        return torch.cat((class_pos.unsqueeze(0), patch_pos), dim=1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        b, _, h, w = pixel_values.shape
        x = self.patch_embeddings(pixel_values)
        x = torch.cat((self.cls_token.expand(b, -1, -1), x), dim=1)
        x = x + self._interpolate_pos_encoding(x, h, w)
        return torch.cat((x[:, :1], self.register_tokens.expand(b, -1, -1), x[:, 1:]), dim=1)


class _Dinov2Attention(nn.Module):
    def __init__(self, embed_dim: int = 768, num_heads: int = 12) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, n, d))


class _LayerScale(nn.Module):
    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.lambda1


class _Dinov2MLP(nn.Module):
    def __init__(self, dim: int = 768, hidden_dim: int = 3072) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _Dinov2Layer(nn.Module):
    def __init__(self, dim: int = 768, num_heads: int = 12, mlp_dim: int = 3072) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attention = _Dinov2Attention(dim, num_heads)
        self.layer_scale1 = _LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _Dinov2MLP(dim, mlp_dim)
        self.layer_scale2 = _LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.layer_scale1(self.attention(self.norm1(x)))
        x = x + self.layer_scale2(self.mlp(self.norm2(x)))
        return x


class _Dinov2Encoder(nn.Module):
    def __init__(self, depth: int = 12, dim: int = 768, num_heads: int = 12, mlp_dim: int = 3072) -> None:
        super().__init__()
        self.layer = nn.ModuleList([_Dinov2Layer(dim, num_heads, mlp_dim) for _ in range(depth)])


class _Dinov2WithRegistersBackbone(nn.Module):
    def __init__(self, embed_dim: int = 768, depth: int = 12, num_heads: int = 12, patch_size: int = 14, num_registers: int = 4) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.num_register_tokens = num_registers
        self.embeddings = _Dinov2Embeddings(embed_dim=embed_dim, patch_size=patch_size, num_registers=num_registers)
        self.encoder = _Dinov2Encoder(depth=depth, dim=embed_dim, num_heads=num_heads, mlp_dim=embed_dim * 4)
        self.layernorm = nn.LayerNorm(embed_dim, eps=1e-6)

    def forward_hidden_states(self, pixel_values: torch.Tensor) -> tuple[torch.Tensor, ...]:
        x = self.embeddings(pixel_values)
        states: list[torch.Tensor] = [x]
        for layer in self.encoder.layer:
            x = layer(x)
            states.append(x)
        return tuple(states)


# ---------------------------------------------------------------------------
# v7.2-E5 Heads & SharedBackboneEns3
# ---------------------------------------------------------------------------


def _ordinal_logits_to_probs(z_ord: torch.Tensor) -> torch.Tensor:
    q_d = torch.sigmoid(z_ord[:, 0:1])
    q_l = torch.sigmoid(z_ord[:, 1:2])
    q_w = torch.sigmoid(z_ord[:, 2:3])
    p_ge_d = q_d
    p_ge_l = p_ge_d * q_l
    p_ge_w = p_ge_l * q_w
    return torch.cat([1.0 - p_ge_d, p_ge_d - p_ge_l, p_ge_l - p_ge_w, p_ge_w], dim=1).clamp(0.0, 1.0)


def _apply_post_k_sharpen(probs_hr: torch.Tensor, temp_k: float = TEMP_K) -> torch.Tensor:
    if abs(temp_k - 1.0) < 1e-4:
        return probs_hr
    pk = probs_hr[:, 0:1].clamp(1e-6, 1.0 - 1e-6)
    logit_k = torch.log(pk / (1.0 - pk))
    pk_new = torch.sigmoid(logit_k / max(temp_k, 0.1))
    scale = (1.0 - pk_new) / (1.0 - pk).clamp(min=1e-6)
    return torch.cat([pk_new, probs_hr[:, 1:] * scale], dim=1)


class _ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1, groups: int = 16) -> None:
        super().__init__()
        g = min(groups, out_ch)
        while out_ch % g != 0:
            g -= 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, k, stride=stride, padding=k // 2, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _CompactExposureFiLM(nn.Module):
    def __init__(self, ctx_dim: int = 44, feat_dim: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(ctx_dim, 64), nn.GELU(), nn.Linear(64, feat_dim * 2))

    def forward(self, ctx_vec: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.mlp(ctx_vec).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        return feat * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta


class _BilateralSemanticAffinityProp(nn.Module):
    def __init__(self, steps: int = 2, init_alpha: float = 0.45) -> None:
        super().__init__()
        self.steps = steps
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.18)))
        self.log_lam = nn.Parameter(torch.tensor(math.log(16.0)))
        self.log_mu = nn.Parameter(torch.tensor(math.log(6.0)))
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(init_alpha / (1.0 - init_alpha))))

    def compute_attn(self, sem_tokens: torch.Tensor, rgb_patch: torch.Tensor, ht: int, wt: int) -> torch.Tensor:
        device = sem_tokens.device
        f_norm = F.normalize(sem_tokens.float(), dim=-1)
        sim = torch.bmm(f_norm, f_norm.transpose(1, 2))
        m_hw = float(max(ht, wt))
        ys = torch.linspace(0.0, float(ht) / m_hw, ht, device=device, dtype=torch.float32)
        xs = torch.linspace(0.0, float(wt) / m_hw, wt, device=device, dtype=torch.float32)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        coords = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
        dist2 = torch.cdist(coords, coords, p=2.0).pow(2).unsqueeze(0)
        col2 = torch.cdist(rgb_patch.float(), rgb_patch.float(), p=2.0).pow(2)
        tau = self.log_tau.exp().clamp(0.05, 1.0)
        lam = self.log_lam.exp().clamp(1.0, 80.0)
        mu = self.log_mu.exp().clamp(0.5, 40.0)
        return torch.softmax(sim / tau - lam * dist2 - mu * col2, dim=-1)

    def propagate(self, x: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
        b, c, ht, wt = x.shape
        a = attn.to(x.dtype)
        alpha = torch.sigmoid(self.alpha_logit).to(x.dtype)
        h = x.flatten(2).transpose(1, 2)
        for _ in range(self.steps):
            h = (1.0 - alpha) * h + alpha * torch.bmm(a, h)
        return h.transpose(1, 2).reshape(b, c, ht, wt)


class _DPTLiteHead(nn.Module):
    def __init__(self, embed_dim: int = 768, feat_dim: int = 256, ctx_dim: int = 44) -> None:
        super().__init__()
        self.projs = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(embed_dim, feat_dim, 1, bias=False), nn.GroupNorm(16, feat_dim), nn.GELU())
                for _ in range(4)
            ]
        )
        self.fuse_mid = _ConvGNAct(feat_dim * 4, feat_dim, 3)
        self.affinity_feat = _BilateralSemanticAffinityProp(steps=2, init_alpha=0.40)
        self.film1 = _CompactExposureFiLM(ctx_dim, feat_dim)
        self.refine1 = _ConvGNAct(feat_dim, feat_dim, 3)
        self.up2 = nn.Sequential(_ConvGNAct(feat_dim, feat_dim, 3), _ConvGNAct(feat_dim, feat_dim // 2, 3))
        self.film2 = _CompactExposureFiLM(ctx_dim, feat_dim // 2)
        self.ord_out = nn.Conv2d(feat_dim // 2, 3, 1)
        self.affinity_logit = _BilateralSemanticAffinityProp(steps=3, init_alpha=0.50)

    def forward(
        self,
        feats: list[torch.Tensor],
        sem_tokens: torch.Tensor,
        rgb_patch: torch.Tensor,
        ctx_vec: torch.Tensor,
        ht: int,
        wt: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        maps = [p(f.transpose(1, 2).reshape(f.shape[0], -1, ht, wt)) for p, f in zip(self.projs, feats)]
        h = self.fuse_mid(torch.cat(maps, dim=1))
        h = self.affinity_feat.propagate(h, self.affinity_feat.compute_attn(sem_tokens, rgb_patch, ht, wt))
        h = self.film1(ctx_vec, h)
        h = h + self.refine1(h)

        h2 = F.interpolate(h, size=(ht * 2, wt * 2), mode="bilinear", align_corners=False)
        h2 = self.film2(ctx_vec, self.up2(h2))
        z_ord = self.ord_out(h2)

        z_45 = F.avg_pool2d(z_ord, kernel_size=2, stride=2)
        z_45_prop = self.affinity_logit.propagate(z_45, self.affinity_logit.compute_attn(sem_tokens, rgb_patch, ht, wt))
        z_ord = z_ord + F.interpolate(z_45_prop - z_45, size=(ht * 2, wt * 2), mode="bilinear", align_corners=False)
        return z_ord, h2


class _RAFTConvexUpsampler(nn.Module):
    def __init__(self, feat_dim: int = 128, scale: int = 7) -> None:
        super().__init__()
        self.scale = scale
        self.rgb_stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv2d(16, 64, kernel_size=scale, stride=scale, padding=0, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.mask_net = nn.Sequential(
            nn.Conv2d(feat_dim + 64, 128, 3, padding=1, bias=False),
            nn.GroupNorm(16, 128),
            nn.GELU(),
            nn.Conv2d(128, 9 * scale * scale, 1),
        )

    def forward(self, probs_lr: torch.Tensor, feat_lr: torch.Tensor, srgb_hr: torch.Tensor) -> torch.Tensor:
        b, c, h, w = probs_lr.shape
        s = self.scale
        rgb_f = self.rgb_stem(srgb_hr)
        weights = torch.softmax(self.mask_net(torch.cat([feat_lr, rgb_f], dim=1)).view(b, 9, s, s, h, w), dim=1)
        p_pad = F.pad(probs_lr, (1, 1, 1, 1), mode="replicate")
        p_unf = p_pad.unfold(2, 3, 1).unfold(3, 3, 1).contiguous().view(b, c, h, w, 9).permute(0, 1, 4, 2, 3)
        out = (p_unf[:, :, :, None, None, :, :] * weights[:, None, :, :, :, :, :]).sum(dim=2)
        return out.permute(0, 1, 4, 2, 5, 3).contiguous().view(b, c, h * s, w * s)


class _SparseSpecularHead(nn.Module):
    def __init__(self, sem_dim: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
        )
        self.sem_proj = nn.Conv2d(sem_dim, 32, 1)
        self.out_conv = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )

    def forward(self, srgb_hr: torch.Tensor, feat_lr: torch.Tensor) -> torch.Tensor:
        h, w = srgb_hr.shape[-2:]
        luma = 0.2126 * srgb_hr[:, 0:1] + 0.7152 * srgb_hr[:, 1:2] + 0.0722 * srgb_hr[:, 2:3]
        th = _white_top_hat(luma, r=4)
        cmin = srgb_hr.min(dim=1, keepdim=True).values
        f_half = self.stem(torch.cat([srgb_hr, th, cmin], dim=1))
        sem_gate = torch.sigmoid(self.sem_proj(F.interpolate(feat_lr, size=f_half.shape[-2:], mode="bilinear", align_corners=False)))
        z = self.out_conv(f_half * sem_gate)
        raw_hr = F.interpolate(2.6 * torch.sigmoid(z), size=(h, w), mode="bilinear", align_corners=False)
        return F.relu(raw_hr - 0.04) * _smoothstep(0.02, 0.06, th) * _smoothstep(0.10, 0.20, luma)


class NadeshikoHdrV4Model(nn.Module):
    """True 1x DINOv2-B/14 backbone + 3x lightweight heads + specular head + ambient Ridge head."""

    def __init__(self, embed_dim: int = 768, feat_dim: int = 256, num_heads_ens: int = 3) -> None:
        super().__init__()
        self.backbone = _Dinov2WithRegistersBackbone(embed_dim=embed_dim, depth=12, num_heads=12, patch_size=14, num_registers=4)
        self.patch_size = 14
        self.num_register_tokens = 4
        self.head_bundles = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "cls_norm": nn.LayerNorm(embed_dim),
                        "cls_proj": nn.Linear(embed_dim, 16),
                        "reg_norm": nn.LayerNorm(embed_dim),
                        "reg_proj": nn.Linear(embed_dim, 16),
                        "head": _DPTLiteHead(embed_dim=embed_dim, feat_dim=feat_dim, ctx_dim=44),
                        "upsampler": _RAFTConvexUpsampler(feat_dim=feat_dim // 2, scale=7),
                    }
                )
                for _ in range(num_heads_ens)
            ]
        )
        self.specular = _SparseSpecularHead(sem_dim=feat_dim // 2)
        self.ambient_head = nn.Linear(embed_dim * 2, 1)
        self.register_buffer("ambient_cal_slope", torch.ones(1, dtype=torch.float32), persistent=True)
        self.register_buffer("ambient_cal_intercept", torch.zeros(1, dtype=torch.float32), persistent=True)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    @staticmethod
    def _compute_exposure_stats(srgb: torch.Tensor) -> torch.Tensor:
        lin = srgb.clamp(0.0, 1.0).pow(2.2)
        y = (0.2126 * lin[:, 0] + 0.7152 * lin[:, 1] + 0.0722 * lin[:, 2]).flatten(1).float()
        peak = lin.max(dim=1).values.flatten(1).float()
        chroma = peak - lin.min(dim=1).values.flatten(1).float()
        q6 = y.new_tensor([0.10, 0.50, 0.75, 0.90, 0.95, 0.99])
        q3 = y.new_tensor([0.50, 0.90, 0.99])
        yq = torch.log1p(torch.quantile(y, q6, dim=1).transpose(0, 1) * 10.0) / 2.4
        pq = torch.log1p(torch.quantile(peak, q3, dim=1).transpose(0, 1) * 10.0) / 2.4
        cq = torch.quantile(chroma, q3, dim=1).transpose(0, 1)
        return torch.cat([yq, pq, cq], dim=-1).to(srgb.dtype)

    def calibrate_ambient(self, b_amb: float) -> float:
        b_val = float(b_amb)
        if not math.isfinite(b_val):
            raise ValueError(f"Non-finite ambient prediction: {b_amb!r}")
        val = float(self.ambient_cal_slope.item()) * b_val + float(self.ambient_cal_intercept.item())
        if not math.isfinite(val):
            raise ValueError(f"Non-finite calibrated ambient value: {val!r}")
        return max(0.0, min(1.0, val))

    @torch.inference_mode()
    def forward(self, x: torch.Tensor, temp_k: float = TEMP_K) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, _, h, w = x.shape
        ht, wt = h // self.patch_size, w // self.patch_size
        x_norm = (x - self.mean) / self.std
        hs = self.backbone.forward_hidden_states(x_norm)
        num_prefix = 1 + self.num_register_tokens
        patch_feats = [hs[idx + 1][:, num_prefix:, :] for idx in (2, 5, 8, 11)]
        sem_tokens = torch.cat([hs[6][:, num_prefix:, :], hs[8][:, num_prefix:, :]], dim=-1)
        rgb_patch = F.avg_pool2d(x, kernel_size=self.patch_size, stride=self.patch_size).flatten(2).transpose(1, 2)
        last_h = hs[-1]
        exp_stats = self._compute_exposure_stats(x)

        feat_sum: torch.Tensor | None = None
        probs_sum: torch.Tensor | None = None
        for b in self.head_bundles:
            cls_c = b["cls_proj"](b["cls_norm"](last_h[:, 0, :]))
            reg_c = b["reg_proj"](b["reg_norm"](last_h[:, 1:num_prefix, :].mean(dim=1)))
            ctx = torch.cat([cls_c, reg_c, exp_stats], dim=-1)
            z_ord_lr, feat_lr = b["head"](patch_feats, sem_tokens, rgb_patch, ctx, ht, wt)
            probs_lr = _ordinal_logits_to_probs(z_ord_lr)
            probs_hr = b["upsampler"](probs_lr, feat_lr, x)
            probs_hr = probs_hr / probs_hr.sum(dim=1, keepdim=True).clamp(min=1e-6)
            probs_hr = _apply_post_k_sharpen(probs_hr, temp_k=temp_k)
            feat_sum = feat_lr if feat_sum is None else (feat_sum + feat_lr)
            probs_sum = probs_hr if probs_sum is None else (probs_sum + probs_hr)

        n = float(len(self.head_bundles))
        assert feat_sum is not None and probs_sum is not None
        probs_avg = probs_sum / n
        d_spec = self.specular(x, feat_sum / n)
        with torch.amp.autocast("cuda", enabled=False):
            cls_n = F.normalize(last_h[:, 0, :].float(), dim=-1)
            reg_n = F.normalize(last_h[:, 1:num_prefix, :].float().mean(dim=1), dim=-1)
            b_amb = self.ambient_head(torch.cat([cls_n, reg_n], dim=-1)).squeeze(-1)
        return probs_avg, d_spec, b_amb


NadeshikoHdrV3Model = NadeshikoHdrV4Model


# ---------------------------------------------------------------------------
# Composer v2.6.0 (single-LR-inference + HR strip-safe composition)
# ---------------------------------------------------------------------------


@dataclass
class HdrLrContext:
    s_base_lr: torch.Tensor
    sp_clean_lr: torch.Tensor
    spark_core_lr: torch.Tensor
    ev_p95: float
    params: dict[str, float | None]


def _target_lr_hw(height: int, width: int) -> tuple[int, int]:
    """Compute aspect-preserving LR (H, W) divisible by 14; exact (630, 1120) for 16:9."""
    target_area = 630.0 * 1120.0
    scale = math.sqrt(target_area / max(1.0, float(height * width)))
    if max(height, width) * scale > 1120.0:
        scale = 1120.0 / float(max(height, width))
    lr_h = max(112, int(round(height * scale / 14.0)) * 14)
    lr_w = max(112, int(round(width * scale / 14.0)) * 14)
    return lr_h, lr_w


def _prepare_v240_lr(
    x_lr: torch.Tensor,
    probs_hr: torch.Tensor,
    d_spec_lr: torch.Tensor,
    b_amb: float | None = None,
    b_cal: float | None = None,
) -> HdrLrContext:
    srgb_lin = _srgb_to_linear(x_lr)
    y_lin = 0.2126 * srgb_lin[:, 0:1] + 0.7152 * srgb_lin[:, 1:2] + 0.0722 * srgb_lin[:, 2:3]
    peak_lin = srgb_lin.max(dim=1, keepdim=True).values
    l_y = y_lin.clamp(min=0.0).pow(1.0 / 3.0)

    p_k, p_d, p_l, p_w = probs_hr[:, 0:1], probs_hr[:, 1:2], probs_hr[:, 2:3], probs_hr[:, 3:4]
    a_k = float(p_k.mean().item())
    a_w = float(p_w.mean().item())

    non_w = p_w < 0.5
    y_non_w = y_lin[non_w] if int(non_w.sum().item()) > 1000 else y_lin.flatten()
    p50_lin = float(torch.quantile(y_non_w.flatten(), 0.50).item())
    p98_lin = float(torch.quantile(y_lin.flatten(), 0.98).item())
    c_stops = math.log2((p98_lin + 0.03) / (p50_lin + 0.03))
    dr_l = float(torch.quantile(l_y.flatten(), 0.98).item() - torch.quantile(l_y.flatten(), 0.15).item())

    sp_dz = d_spec_lr.clamp(min=0.0) * _smoothstep(0.08, 0.22, d_spec_lr)
    spec_bright_g = _smoothstep(0.08, 0.25, y_lin) * _smoothstep(0.20, 0.50, peak_lin)
    l_p = peak_lin.clamp(min=0.0).pow(1.0 / 3.0)
    delta_l = (l_p - _gaussian_blur_2d(l_p, sigma=12.0)).clamp(min=0.0)
    spec_loc_g = 0.15 + 0.85 * _smoothstep(0.04, 0.16, delta_l)
    sp_clean_lr = _gaussian_blur_2d(sp_dz * spec_bright_g * spec_loc_g, sigma=0.85)

    b_pixel = 0.65 * _sm(0.04, 0.48, p50_lin) + 0.35 * (1.0 - _sm(0.12, 0.55, a_k))
    w_up = 0.0
    w_down = 0.0
    b_cal_clamped: float | None = None
    if (b_amb is None) != (b_cal is None):
        raise ValueError("b_amb and b_cal must either both be provided or both be None")
    if b_cal is None:
        b_scene = b_pixel
    else:
        b_amb_f = float(b_amb)
        b_cal_f = float(b_cal)
        if not math.isfinite(b_amb_f) or not math.isfinite(b_cal_f):
            raise ValueError(f"Non-finite ambient values: b_amb={b_amb!r}, b_cal={b_cal!r}")
        b_cal_clamped = max(0.0, min(1.0, b_cal_f))
        # Asymmetric ambient blend (thresholds coupled to v4 Ridge head scale):
        # - Upward: rescue occluded bright daytime scenes (dark clothes/shadows outdoors)
        #   without lifting dark night scenes toward the g_dark (0.32..0.52) dropoff.
        # - Downward: gently restrain indoor scenes with large white props/walls
        #   without compressing genuine bright daylight scenes.
        w_up = round(_sm(0.60, 0.82, b_amb_f) * 256.0) / 256.0
        w_down = round(_sm(0.70, 0.90, b_pixel) * (1.0 - _sm(0.55, 0.72, b_amb_f)) * 0.50 * 256.0) / 256.0
        raw_b_scene = (
            b_pixel
            + w_up * max(0.0, b_cal_clamped - b_pixel)
            - w_down * max(0.0, b_pixel - b_cal_clamped)
        )
        b_scene = round(max(0.0, min(1.0, raw_b_scene)) * 128.0) / 128.0
    c_score = _sm(0.65, 2.35, c_stops) * (0.45 + 0.55 * _sm(0.25, 0.52, dr_l))
    pw_q995 = float(torch.quantile(p_w.flatten(), 0.995).item())
    sp_q995 = float(torch.quantile(sp_clean_lr.flatten(), 0.995).item())
    l_sig = max(_sm(0.003, 0.035, a_w), _sm(0.25, 0.75, pw_q995), _sm(0.20, 0.80, sp_q995))

    f_flat = ((1.0 - c_score) ** 2) * _sm(0.35, 0.55, p50_lin) * (1.0 - _sm(0.35, 0.55, a_k))
    d_drama = max(c_score, 0.80 * l_sig) * (1.0 - 0.75 * f_flat)

    d_lit = 0.22 + 0.60 * b_scene
    d_stop = (1.0 - f_flat) * d_lit + f_flat * (0.55 + 0.12 * b_scene)
    w_stop = 1.45 + 1.05 * d_drama
    l_stop = d_stop + (0.44 + 0.06 * b_scene) * (w_stop - d_stop)
    ev_cap = min(2.65, w_stop + 0.15)
    spec_scale = 0.25 + 0.70 * d_drama

    def q256(v: float) -> float:
        return round(v * 256.0) / 256.0

    d_stop, l_stop, w_stop, ev_cap = q256(d_stop), q256(l_stop), q256(w_stop), q256(ev_cap)
    s_base_lr = (d_stop * p_d + l_stop * p_l + w_stop * p_w).clamp(0.0, ev_cap)

    # Layer 2 localized point-light core gate (strictly LR -> 4x strip 0-LSB exact)
    w_local = _gaussian_blur_2d(p_w, sigma=18.0)
    y_bg_mid = _gaussian_blur_2d(y_lin, sigma=24.0)
    skin_lr = _compute_broad_skin_mask_v4(srgb_lin)
    skin_d = _smoothstep(0.15, 0.35, _gaussian_blur_2d(skin_lr, sigma=8.0))
    area_white_lr = _compute_area_white_mask(srgb_lin)
    ok_lr = _srgb_linear_to_oklab(srgb_lin)
    c_lr = torch.sqrt(ok_lr[:, 1:2] ** 2 + ok_lr[:, 2:3] ** 2 + 1e-8)
    white_bg_lr = (area_white_lr * (1.0 - skin_lr) * (1.0 - _smoothstep(0.012, 0.025, c_lr))).clamp(0.0, 1.0)

    g_pix_bright = _smoothstep(0.55, 0.88, peak_lin) * _smoothstep(0.32, 0.68, y_lin)
    g_compact = (
        _smoothstep(0.08, 0.22, delta_l)
        * (1.0 - _smoothstep(0.18, 0.42, w_local))
        * (1.0 - _smoothstep(0.30, 0.56, y_bg_mid))
        * (1.0 - skin_d)
        * (1.0 - white_bg_lr)
    )
    g_model = torch.maximum(
        _smoothstep(0.18, 0.55, sp_clean_lr),
        0.85 * _smoothstep(0.40, 0.80, p_w) * _smoothstep(0.16, 0.32, delta_l),
    )
    core_lr = _gaussian_blur_2d(g_pix_bright * g_compact * g_model, sigma=0.75).clamp(0.0, 1.0)
    core_gm = F.avg_pool2d(core_lr, kernel_size=2, stride=2)
    a_core_gm = float((core_gm > 0.25).float().mean().item())

    g_area_core = _sm(0.0025, 0.0055, a_core_gm) * (1.0 - _sm(0.015, 0.045, a_core_gm))
    g_area_w = 1.0 - _sm(0.025, 0.070, a_w)
    g_dark = 1.0 - _sm(0.32, 0.52, b_scene)
    g_drama = _sm(0.55, 0.85, d_drama) * (1.0 - _sm(0.10, 0.35, f_flat))
    raw_g = g_area_core * g_area_w * g_dark * g_drama
    g_over_scene = 0.0 if raw_g < 0.25 else (round(raw_g * 256.0) / 256.0)
    spark_core_lr = (g_over_scene * core_lr).clamp(0.0, 1.0)

    params: dict[str, float | None] = {
        "p50_lin": round(p50_lin, 4),
        "a_K": round(a_k, 3),
        "a_W": round(a_w, 4),
        "c_stops": round(c_stops, 3),
        "b_pixel": round(b_pixel, 4),
        "b_amb": None if b_amb is None else round(float(b_amb), 4),
        "b_cal": None if b_cal_clamped is None else round(b_cal_clamped, 4),
        "w_up": round(w_up, 4),
        "w_down": round(w_down, 4),
        "b_scene": round(b_scene, 4),
        "f_flat": round(f_flat, 3),
        "d_drama": round(d_drama, 3),
        "d_stop": round(d_stop, 3),
        "l_stop": round(l_stop, 3),
        "w_stop": round(w_stop, 3),
        "spec_scale": round(spec_scale, 3),
        "ev_cap": round(ev_cap, 3),
        "flat_pull": round(f_flat, 3),
        "knee": round(min(1.15, l_stop + 0.05), 3),
        "a_core_gm": round(a_core_gm, 5),
        "g_over_scene": round(g_over_scene, 4),
        "alt_h_layer1": None,
    }
    # Composer v2.6.0 Lightness-Anchored Geodesic (LA-Geo) at LR (Layer-1 s_base_lr only; scene stats & Layer 2 frozen):
    # 8-neighbor min-plus connectivity on ASF-cleaned Oklab edges + nearest-source lightness anchor,
    # gated by calibrated scene brightness (night => early exit, 0 lift) and face/white/light guards.
    scene_gate = _sm(0.40, 0.60, b_scene if b_cal is None else float(b_cal))
    if scene_gate > 1e-6:
        lr_h, lr_w = x_lr.shape[-2:]
        sk = (skin_lr > 0.35).float()
        face_g = torch.maximum(
            _morph_dilate(_morph_close(sk, 3), 3),
            _gaussian_blur_2d(_morph_dilate(_morph_close(_morph_open(sk, 2), 10), 2), 1.0),
        ).clamp(0.0, 1.0)
        white_g = ((area_white_lr > 0.30) & (c_lr < 0.03)).float()
        light_raw = ((p_w > 0.25) | (d_spec_lr > 0.20)).float()
        light_g = _morph_dilate(light_raw, 4)
        light_soft = _gaussian_blur_2d(light_raw, 1.0)
        guard_lr = torch.maximum(face_g, white_g)

        c_d = (1.0 - p_k).clamp(0.0, 1.0)
        src_lr = _smoothstep(0.60, 0.90, c_d) * (1.0 - face_g) * (1.0 - light_g)
        ok_h = F.interpolate(ok_lr, scale_factor=0.5, mode="bilinear", align_corners=False)
        okc_h = torch.cat([_asf_open_close(ok_h[:, 0:1], 2), _gaussian_blur_2d(ok_h[:, 1:3], 1.0)], dim=1)
        cost_h = 1.0 + 150.0 * _smoothstep(0.020, 0.045, _scharr_mag(okc_h))
        seed_h = (F.interpolate(src_lr, scale_factor=0.5, mode="bilinear", align_corners=False) > 0.5).float()
        dist_h, lab_h = _geodesic_propagate(seed_h, cost_h, _masked_gaussian_blur(ok_h[:, 0:1], seed_h, 2.0))
        s_conn = F.interpolate(
            1.0 - _smoothstep(20.0, 260.0, dist_h), size=(lr_h, lr_w), mode="bilinear", align_corners=False
        ).clamp(0.0, 1.0)
        l_src = F.interpolate(
            _masked_gaussian_blur(lab_h, (dist_h < 260.0).float(), 8.0),
            size=(lr_h, lr_w),
            mode="bilinear",
            align_corners=False,
        ).clamp(0.45, 1.0)
        r_luma = ((ok_lr[:, 0:1] - 0.40) / (l_src - 0.40).clamp(min=0.15)).clamp(0.0, 1.0)
        lift_pd = s_conn * r_luma * scene_gate * (1.0 - guard_lr) * (1.0 - light_soft) * _smoothstep(0.50, 0.60, l_src)
        p_ge_d = torch.maximum(c_d, lift_pd)
        p_d_new = (p_ge_d - p_l - p_w).clamp(min=0.0)
        s_base_lr = (d_stop * p_d_new + l_stop * p_l + w_stop * p_w).clamp(0.0, ev_cap)

    return HdrLrContext(
        s_base_lr=s_base_lr,
        sp_clean_lr=sp_clean_lr,
        spark_core_lr=spark_core_lr,
        ev_p95=0.0,
        params=params,
    )


def _compute_ev_map(
    srgb_hr: torch.Tensor,
    s_base_lr: torch.Tensor,
    sp_clean_lr: torch.Tensor,
    params: dict[str, float | None],
    full_h: int,
    srgb_lin: torch.Tensor | None = None,
) -> torch.Tensor:
    _, _, h, w = srgb_hr.shape
    scale_h = float(full_h) / 1440.0
    ev_cap = float(params["ev_cap"] or 2.65)
    spec_scale = float(params["spec_scale"] or 0.5)
    flat_pull = float(params["flat_pull"] or 0.0)
    knee = float(params["knee"] or 1.15)

    cap_base = (
        s_base_lr.clamp(0.0, ev_cap)
        if s_base_lr.shape[-2:] == (h, w)
        else F.interpolate(s_base_lr.clamp(0.0, ev_cap), size=(h, w), mode="bilinear", align_corners=False)
    )
    sp_hr = (
        sp_clean_lr.clamp(min=0.0)
        if sp_clean_lr.shape[-2:] == (h, w)
        else F.interpolate(sp_clean_lr.clamp(min=0.0), size=(h, w), mode="bilinear", align_corners=False)
    )
    if srgb_lin is None:
        srgb_lin = _srgb_to_linear(srgb_hr)
    peak_e = srgb_lin.max(dim=1, keepdim=True).values

    pe_blur = _gaussian_blur_2d(peak_e, sigma=7.0 * scale_h)
    luma_w = 0.65 + 0.35 * _smoothstep(0.01, 0.15, pe_blur)
    ev_b = (cap_base * luma_w).clamp(0.0, ev_cap)
    guide = _gaussian_blur_2d(peak_e.pow(0.45), sigma=3.0 * scale_h)
    ev_b = _gray_guided_filter(guide, ev_b, r=max(2, int(round(6 * scale_h))), eps=0.20).clamp(0.0, ev_cap)

    if flat_pull > 1e-4:
        over = (ev_b - knee).clamp(min=0.0)
        ev_b = torch.where(ev_b > knee, knee + over / (1.0 + 3.5 * flat_pull * over), ev_b)

    return (ev_b + sp_hr * spec_scale).clamp(0.0, ev_cap)


def _compose_layer1(
    srgb_hr: torch.Tensor,
    s_base_lr: torch.Tensor,
    sp_clean_lr: torch.Tensor,
    params: dict[str, float | None],
    full_h: int,
    ev_p95_fixed: float | None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    scale_h = float(full_h) / 1440.0
    srgb_lin = _srgb_to_linear(srgb_hr)
    peak_e = srgb_lin.max(dim=1, keepdim=True).values
    ev = _compute_ev_map(srgb_hr, s_base_lr, sp_clean_lr, params, full_h=full_h, srgb_lin=srgb_lin)
    gain = torch.pow(2.0, ev)
    skin_mask = _compute_broad_skin_mask_v4(srgb_lin)
    area_white = _compute_area_white_mask(srgb_lin)
    ok_in = _srgb_linear_to_oklab(srgb_lin)
    l_in = ok_in[:, 0:1]
    c_in = torch.sqrt(ok_in[:, 1:2] ** 2 + ok_in[:, 2:3] ** 2 + 1e-8)
    white_bg = (area_white * (1.0 - skin_mask) * (1.0 - _smoothstep(0.012, 0.025, c_in))).clamp(0.0, 1.0)
    cmin = srgb_lin.min(dim=1, keepdim=True).values
    srgb_sat = ((peak_e - cmin) / (peak_e + 1e-3)).clamp(0.0, 1.0)

    log_g = torch.log2(gain.clamp(min=1.0))
    # Restrained mid-highlight P3 boost only: sdr_p3 = 0, sat_skin = 0, roll off before 1200 nits,
    # and apply skin/white masks AFTER blur so chroma never leaks into skin or white backgrounds.
    lift = _smoothstep(0.25, 1.25, log_g) * (1.0 - _smoothstep(1.8, 2.6, log_g))
    room = (1.0 - srgb_sat).clamp(0.0, 1.0).sqrt()
    chroma_ok = _smoothstep(0.045, 0.11, c_in) * _smoothstep(0.18, 0.38, l_in)
    sat_raw = 0.12 * lift * room * chroma_ok
    sat_delta = _gaussian_blur_2d(sat_raw, sigma=2.0 * scale_h)
    sat_delta = (sat_delta * (1.0 - skin_mask) * (1.0 - white_bg)).clamp(0.0, 0.12)
    pq = _apply_v4_hdr_transform(srgb_hr, gain, sat_delta)
    return ev, pq, 0.0


def _apply_layer2_pointwise(
    pq_base: torch.Tensor,
    spark_hr: torch.Tensor,
    keep_rows: slice | None = None,
) -> tuple[torch.Tensor, float]:
    """Pointwise Layer-2 boost (1000->1400 nits) + returns HR Layer-1 max luminance on kept rows."""
    p3_base = _pq_to_nits(pq_base)
    y_base = _p3_luma(p3_base)
    y_kept = y_base[:, :, keep_rows, :] if keep_rows is not None else y_base
    y_base_max = float(y_kept.max().item())

    hi_gate = _smoothstep(550.0, 820.0, y_base)
    p3_lifted = p3_base * torch.pow(2.0, 0.68 * spark_hr * hi_gate)

    r1 = OVER_MAX_NITS - OVER_KNEE_NITS
    cmax = p3_lifted.max(dim=1, keepdim=True).values
    over = (cmax - OVER_KNEE_NITS).clamp(min=0.0)
    t = over / r1
    cmax_cap = OVER_KNEE_NITS + r1 * (t / torch.sqrt(1.0 + t * t))
    scale = torch.where(cmax > OVER_KNEE_NITS, cmax_cap / cmax.clamp(min=1e-6), torch.ones_like(cmax))
    p3_out = p3_lifted * scale

    y_out = _p3_luma(p3_out)
    desat = 0.28 * _smoothstep(OVER_KNEE_NITS, OVER_MAX_NITS, cmax_cap)
    p3_out = (1.0 - desat) * p3_out + desat * y_out
    return _nits_to_pq(p3_out), y_base_max


def _compose_full_or_strip(
    srgb_hr: torch.Tensor,
    ctx: HdrLrContext,
) -> tuple[torch.Tensor, float | None]:
    _, _, h, w = srgb_hr.shape
    g_over = float(ctx.params.get("g_over_scene") or 0.0)
    use_layer2 = g_over > 1e-6

    if h * w <= 2_500_000:
        _, pq_base, _ = _compose_layer1(srgb_hr, ctx.s_base_lr, ctx.sp_clean_lr, ctx.params, full_h=h, ev_p95_fixed=ctx.ev_p95)
        if not use_layer2:
            return pq_base, None
        spark_hr = (
            ctx.spark_core_lr
            if ctx.spark_core_lr.shape[-2:] == (h, w)
            else F.interpolate(ctx.spark_core_lr, size=(h, w), mode="bilinear", align_corners=False)
        )
        pq_out, y_base_max = _apply_layer2_pointwise(pq_base, spark_hr)
        alt_h = math.log2(max(y_base_max, SDR_WHITE_NITS) / SDR_WHITE_NITS)
        if alt_h <= 1e-3:
            return pq_base, None
        return pq_out, round(alt_h, 5)

    # Large HR (e.g. 4x 5120x2880): pre-upsample LR maps once on CPU/GPU, then strip-compose with overlap=112
    s_base_full = F.interpolate(ctx.s_base_lr, size=(h, w), mode="bilinear", align_corners=False)
    sp_full = F.interpolate(ctx.sp_clean_lr, size=(h, w), mode="bilinear", align_corners=False)
    spark_full = F.interpolate(ctx.spark_core_lr, size=(h, w), mode="bilinear", align_corners=False) if use_layer2 else None

    overlap = max(128, int(math.ceil(64.0 * (float(h) / 1440.0))))
    strip_h = max(256, 1_500_000 // max(1, w))
    out = torch.empty((1, 3, h, w), dtype=torch.float32, device="cpu")
    y_base_max_all = 0.0
    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        p0 = max(0, y0 - overlap)
        p1 = min(h, y1 + overlap)
        keep = slice(y0 - p0, y1 - p0)
        _, pq_base_s, _ = _compose_layer1(
            srgb_hr[:, :, p0:p1, :],
            s_base_full[:, :, p0:p1, :],
            sp_full[:, :, p0:p1, :],
            ctx.params,
            full_h=h,
            ev_p95_fixed=ctx.ev_p95,
        )
        if use_layer2 and spark_full is not None:
            pq_s, y_max_s = _apply_layer2_pointwise(pq_base_s, spark_full[:, :, p0:p1, :], keep_rows=keep)
            y_base_max_all = max(y_base_max_all, y_max_s)
        else:
            pq_s = pq_base_s
        out[:, :, y0:y1, :] = pq_s[:, :, keep, :].detach().to("cpu", dtype=torch.float32)

    if not use_layer2:
        return out, None
    alt_h = math.log2(max(y_base_max_all, SDR_WHITE_NITS) / SDR_WHITE_NITS)
    if alt_h <= 1e-3:
        # Degenerate dark image where Layer 1 never exceeds SDR white: re-run without Layer 2 is unnecessary
        # because hi_gate = smoothstep(550, 820, y_base) is identically 0 when y_base <= 203 nits.
        return out, None
    return out, round(alt_h, 5)


# ---------------------------------------------------------------------------
# Public API (single-LR reuse + backward-compatible infer_pq_u16 + CLI)
# ---------------------------------------------------------------------------


def verify_model_digest(path: Path, expected_sha256: str = MODEL_SHA256) -> str:
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"nadeshiko-hdr SHA mismatch for {path}: {digest} != {expected_sha256}")
    return digest


def load_model(
    path: Path,
    device: str = "cpu",
    expected_sha256: str | None = MODEL_SHA256,
) -> NadeshikoHdrV4Model:
    from safetensors.torch import load_file

    model_path = Path(path)
    if expected_sha256 is not None:
        verify_model_digest(model_path, expected_sha256)
    state_dict = load_file(str(model_path), device="cpu")
    model = NadeshikoHdrV4Model()
    model.load_state_dict(state_dict, strict=True)
    return model.eval().float().to(device)


def _u16_to_tensor(srgb_u16: np.ndarray, device: str | torch.device) -> torch.Tensor:
    if srgb_u16.ndim != 3 or srgb_u16.shape[2] != 3 or srgb_u16.dtype != np.uint16:
        raise ValueError(f"Expected uint16 [H, W, 3] sRGB input, got {srgb_u16.dtype} {srgb_u16.shape}")
    return torch.from_numpy(srgb_u16.astype(np.float32) / 65535.0).permute(2, 0, 1).unsqueeze(0).to(device)


@torch.inference_mode()
def predict_lr_context(model: NadeshikoHdrV4Model, srgb_u16: np.ndarray, device: str = "cpu") -> HdrLrContext:
    """Run DINOv2-B/14 + 3-head ensemble + ambient head ONCE at LR; reuse returned context for 1x / 2x / 4x."""
    dev = torch.device(device)
    x_in = _u16_to_tensor(srgb_u16, dev)
    lr_h, lr_w = _target_lr_hw(x_in.shape[2], x_in.shape[3])
    x_lr = F.interpolate(x_in, size=(lr_h, lr_w), mode="bilinear", align_corners=False)
    # Run LR inference in FP32 on CUDA as well to avoid FP16 drift vs CPU.
    probs_lr, d_spec_lr, b_amb_t = model(x_lr, temp_k=TEMP_K)
    b_amb_val = float(b_amb_t[0].item())
    b_cal_val = model.calibrate_ambient(b_amb_val)
    return _prepare_v240_lr(x_lr.float(), probs_lr.float(), d_spec_lr.float(), b_amb=b_amb_val, b_cal=b_cal_val)


@torch.inference_mode()
def compose_pq_u16(
    ctx: HdrLrContext,
    srgb_u16: np.ndarray,
    device: str = "cpu",
) -> tuple[np.ndarray, float | None]:
    """Compose Display P3 PQ uint16 [H, W, 3] + optional alt_headroom_max from a shared HdrLrContext."""
    dev = torch.device(device)
    x_hr = _u16_to_tensor(srgb_u16, dev)
    pq, alt_headroom_max = _compose_full_or_strip(x_hr, ctx)
    if not bool(torch.isfinite(pq).all()):
        raise ValueError("Non-finite PQ values produced during HDR composition")
    pq_np = pq[0].permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy()
    return np.ascontiguousarray(np.round(pq_np * 65535.0).astype(np.uint16)), alt_headroom_max


@torch.inference_mode()
def infer_pq_u16_with_meta(
    model: NadeshikoHdrV4Model,
    srgb_u16: np.ndarray,
    device: str = "cpu",
) -> tuple[np.ndarray, dict[str, float | None]]:
    """Infer Display P3 PQ uint16 [H, W, 3] and metadata (including alt_headroom_max)."""
    ctx = predict_lr_context(model, srgb_u16, device=device)
    pq_u16, alt_headroom_max = compose_pq_u16(ctx, srgb_u16, device=device)
    meta = {**ctx.params, "alt_h_layer1": alt_headroom_max}
    return pq_u16, meta


@torch.inference_mode()
def infer_pq_u16(model: NadeshikoHdrV4Model, srgb_u16: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Backward-compatible single-image inference returning Display P3 PQ uint16 [H, W, 3]."""
    pq_u16, _ = infer_pq_u16_with_meta(model, srgb_u16, device=device)
    return pq_u16


def _run_cli() -> None:
    """Standalone CLI for CPU subprocess isolation: predicts LR once and writes 1x/2x/4x PQ PNGs + JSON meta."""
    try:
        from . import png16
    except ImportError:
        import png16  # type: ignore[no-redef]

    parser = argparse.ArgumentParser(description="Run nadeshiko-hdr v4 on one image (1x/2x/4x) in an isolated process.")
    parser.add_argument("--model", required=True, help="Path to nadeshiko-hdr-v4.safetensors")
    parser.add_argument("--expected-sha256", default=MODEL_SHA256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scale-inputs-json", required=True, help="JSON file mapping scale -> {input, output}")
    parser.add_argument("--meta-out", required=True, help="Path to write JSON metadata ({alt_headroom_max: {scale: ...}})")
    args = parser.parse_args()

    if not args.expected_sha256 or len(args.expected_sha256) != 64:
        raise ValueError("--expected-sha256 must be a 64-character hex SHA-256 digest")
    if args.device == "cpu":
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass

    raw_map = json.loads(Path(args.scale_inputs_json).read_text(encoding="utf-8"))
    if not isinstance(raw_map, dict) or not raw_map:
        raise ValueError("--scale-inputs-json must be a non-empty JSON object")
    pairs: list[tuple[str, Path, Path]] = [
        (str(scale), Path(entry["input"]), Path(entry["output"]))
        for scale, entry in raw_map.items()
    ]

    # Prefer 1x input for LR prediction when present, else first scale
    lr_path = next((in_p for s, in_p, _ in pairs if s == "1x"), pairs[0][1])
    model = load_model(Path(args.model), device=args.device, expected_sha256=args.expected_sha256)
    ctx = predict_lr_context(model, png16.read_png_u16_rgb(lr_path), device=args.device)
    # Free DINOv2 model weights before HR 4x composition to minimize peak RSS on CPU
    del model

    alt_by_scale: dict[str, float | None] = {}
    outputs_sha: dict[str, str] = {}
    for scale, in_p, out_p in pairs:
        srgb_u16 = png16.read_png_u16_rgb(in_p)
        pq_u16, alt_h = compose_pq_u16(ctx, srgb_u16, device=args.device)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        png16.write_png_u16(out_p, pq_u16)
        with out_p.open("rb") as f:
            outputs_sha[scale] = hashlib.file_digest(f, "sha256").hexdigest()
        alt_by_scale[scale] = alt_h

    meta_out = Path(args.meta_out)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    meta_out.write_text(
        json.dumps(
            {
                "version": MODEL_VERSION,
                "composer": COMPOSER_VERSION,
                "outputs": outputs_sha,
                "alt_headroom_max": alt_by_scale,
                "params": ctx.params,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    _run_cli()
