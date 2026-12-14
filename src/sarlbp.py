from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np
from scipy.ndimage import median_filter

EncodingType = Literal["robust", "riu2"]


@dataclass(frozen=True)
class SARLBPConfig:
    max_radius: int = 7
    window_size: int = 3
    encoding: EncodingType = "robust"
    normalize: bool = True

    def __post_init__(self) -> None:
        if self.max_radius < 2:
            raise ValueError("max_radius must be at least 2.")
        if self.window_size < 1 or self.window_size % 2 == 0:
            raise ValueError("window_size must be a positive odd integer.")


SARLBP_7_ROBUST = SARLBPConfig(max_radius=7, encoding="robust")
SARLBP_9_ROBUST = SARLBPConfig(max_radius=9, encoding="robust")
SARLBP_11_ROBUST = SARLBPConfig(max_radius=11, encoding="robust")
SARLBP_7_RIU2 = SARLBPConfig(max_radius=7, encoding="riu2")


@lru_cache(maxsize=4)
def build_sarlbp_encoding_table(encoding: EncodingType) -> tuple[np.ndarray, int]:
    codes = np.arange(256, dtype=np.uint32)
    rotated = ((codes << 1) | (codes >> 7)) & 0xFF
    xor_bits = codes ^ rotated

    transitions = np.zeros(256, dtype=np.uint8)
    ones = np.zeros(256, dtype=np.uint8)
    for shift in range(8):
        transitions += ((xor_bits >> shift) & 1).astype(np.uint8)
        ones += ((codes >> shift) & 1).astype(np.uint8)

    if encoding == "riu2":
        table = np.where(transitions <= 2, ones, 9).astype(np.int32)
        return table, 10

    if encoding == "robust":
        # Uniform (T <= 2): 0..8 | T == 4 (ones in 2..6): 9..13 | T >= 6 (ones in 3..5): 14..16
        ones_i32 = ones.astype(np.int32)
        table = np.where(
            transitions <= 2,
            ones_i32,
            np.where(transitions <= 4, 9 + (ones_i32 - 2), 14 + (ones_i32 - 3)),
        )
        return table, 17

    raise ValueError(f"Unsupported encoding: {encoding}")


def sample_multiscale_rings(image: np.ndarray, max_radius: int, margin: int) -> np.ndarray:
    height, width = image.shape
    out_h = height - 2 * margin
    out_w = width - 2 * margin
    rings = np.empty((out_h, out_w, max_radius, 8), dtype=np.float64)

    for r_idx, radius in enumerate(range(1, max_radius + 1)):
        for k in range(8):
            theta = 2.0 * np.pi * k / 8.0
            y = margin - radius * np.sin(theta)
            x = margin + radius * np.cos(theta)

            if abs(y - round(y)) < 1e-12:
                y = float(round(y))
            if abs(x - round(x)) < 1e-12:
                x = float(round(x))

            y1 = int(np.floor(y))
            x1 = int(np.floor(x))
            fy = y - y1
            fx = x - x1
            y2 = y1 + 1 if fy > 0.0 else y1
            x2 = x1 + 1 if fx > 0.0 else x1

            q11 = image[y1 : y1 + out_h, x1 : x1 + out_w]
            if fx == 0.0 and fy == 0.0:
                rings[:, :, r_idx, k] = q11
            else:
                q21 = image[y1 : y1 + out_h, x2 : x2 + out_w]
                q12 = image[y2 : y2 + out_h, x1 : x1 + out_w]
                q22 = image[y2 : y2 + out_h, x2 : x2 + out_w]
                rings[:, :, r_idx, k] = (
                    (1.0 - fx) * (1.0 - fy) * q11
                    + fx * (1.0 - fy) * q21
                    + (1.0 - fx) * fy * q12
                    + fx * fy * q22
                )

    return rings


def select_adaptive_scales(
    rings: np.ndarray,
    center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    num_scales = rings.shape[2]
    diffs = rings - center[:, :, np.newaxis, np.newaxis]
    signs = diffs >= 0.0
    mags = np.abs(diffs)

    pos_count = np.sum(signs, axis=2)
    neg_count = num_scales - pos_count
    has_sign_tie = pos_count == neg_count
    majority_sign = pos_count > neg_count

    # Reverse scale axis so argmin/argmax break ties in favor of the larger radius
    is_candidate = signs == majority_sign[:, :, np.newaxis, :]
    masked_mags = np.where(is_candidate, mags, np.inf)
    majority_idx = (num_scales - 1) - np.argmin(masked_mags[:, :, ::-1, :], axis=2)
    tie_idx = (num_scales - 1) - np.argmax(mags[:, :, ::-1, :], axis=2)
    r_theta_idx = np.where(has_sign_tie, tie_idx, majority_idx)

    # Most frequent scale across the 8 directions, breaking ties toward the larger radius
    scale_counts = np.stack([np.sum(r_theta_idx == s, axis=-1) for s in range(num_scales)], axis=-1)
    r_fixed_idx = (num_scales - 1) - np.argmax(scale_counts[..., ::-1], axis=-1)

    r_small_idx = np.min(r_theta_idx, axis=-1)
    r_large_idx = np.max(r_theta_idx, axis=-1)

    is_constant = r_small_idx == r_large_idx
    is_min_scale = is_constant & (r_small_idx == 0)
    is_other_const = is_constant & (r_small_idx > 0)

    r_large_idx = np.where(is_min_scale, 1, r_large_idx)
    r_small_idx = np.where(is_other_const, r_small_idx - 1, r_small_idx)

    return r_theta_idx, r_fixed_idx, r_small_idx, r_large_idx


def encode_sign_magnitude_histograms(
    diffs: np.ndarray,
    lookup_table: np.ndarray,
    num_bins: int,
) -> tuple[np.ndarray, np.ndarray]:
    bit_weights = 1 << np.arange(8, dtype=np.uint32)

    sign_bits = diffs >= 0.0
    mags = np.abs(diffs)
    mag_bits = mags >= mags.mean()

    sign_codes = lookup_table[np.sum(sign_bits.astype(np.uint32) * bit_weights, axis=-1)]
    mag_codes = lookup_table[np.sum(mag_bits.astype(np.uint32) * bit_weights, axis=-1)]

    sign_hist = np.bincount(sign_codes.ravel(), minlength=num_bins).astype(np.float64)
    mag_hist = np.bincount(mag_codes.ravel(), minlength=num_bins).astype(np.float64)
    return sign_hist, mag_hist


def extract_sarlbp(
    image: np.ndarray,
    config: SARLBPConfig = SARLBP_7_ROBUST,
    eps: float = 1e-12,
) -> np.ndarray:
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}.")

    img = np.asarray(image, dtype=np.float64)
    filtered = median_filter(img, size=config.window_size) if config.window_size > 1 else img

    margin = config.max_radius + config.window_size // 2
    height, width = filtered.shape
    if height <= 2 * margin or width <= 2 * margin:
        raise ValueError(
            f"Image shape {image.shape} is too small for max_radius={config.max_radius} "
            f"and window_size={config.window_size}."
        )

    center = filtered[margin : height - margin, margin : width - margin]
    rings = sample_multiscale_rings(filtered, config.max_radius, margin)
    r_theta_idx, r_fixed_idx, r_small_idx, r_large_idx = select_adaptive_scales(rings, center)

    out_h, out_w = center.shape
    row_grid = np.arange(out_h)[:, np.newaxis]
    col_grid = np.arange(out_w)[np.newaxis, :]

    g_theta = np.take_along_axis(rings, r_theta_idx[:, :, np.newaxis, :], axis=2)[:, :, 0, :]
    g_fixed = rings[row_grid, col_grid, r_fixed_idx]
    g_large = rings[row_grid, col_grid, r_large_idx]
    g_small = rings[row_grid, col_grid, r_small_idx]

    lookup_table, num_bins = build_sarlbp_encoding_table(config.encoding)

    ci_codes = (center >= center.mean()).astype(np.int32)
    ci_hist = np.bincount(ci_codes.ravel(), minlength=2).astype(np.float64)

    rni_s, rni_m = encode_sign_magnitude_histograms(g_theta - center[..., np.newaxis], lookup_table, num_bins)
    ni_s, ni_m = encode_sign_magnitude_histograms(g_fixed - center[..., np.newaxis], lookup_table, num_bins)
    rd_s, rd_m = encode_sign_magnitude_histograms(g_large - g_small, lookup_table, num_bins)

    descriptor = np.concatenate((ci_hist, rni_s, rni_m, ni_s, ni_m, rd_s, rd_m))
    if config.normalize:
        descriptor /= descriptor.sum() + eps
    return descriptor