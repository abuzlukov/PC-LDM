from functools import lru_cache

import numpy as np
from scipy.ndimage import median_filter, uniform_filter


# Reference configurations from Tables V and VI of Liu et al. (2016)
MRELBP_TEMPLATES = {
    "template_1_riu2": {"radii": (1, 3, 5, 7), "window_sizes": (3, 3, 5, 7), "encoding": "riu2"},
    "template_2_riu2": {"radii": (2, 4, 6, 8), "window_sizes": (3, 5, 7, 9), "encoding": "riu2"},
    "template_2_num":  {"radii": (2, 4, 6, 8), "window_sizes": (3, 5, 7, 9), "encoding": "num"},
}


@lru_cache(maxsize=16)
def _build_encoding_table(num_neighbors, encoding):
    if num_neighbors < 4:
        raise ValueError("num_neighbors must be at least 4.")

    mask = (1 << num_neighbors) - 1
    codes = np.arange(1 << num_neighbors, dtype=np.uint32)
    rotated = ((codes << 1) | (codes >> (num_neighbors - 1))) & mask
    xor_bits = codes ^ rotated

    transitions = np.zeros_like(codes, dtype=np.uint8)
    ones_count = np.zeros_like(codes, dtype=np.uint8)
    for shift in range(num_neighbors):
        transitions += ((xor_bits >> shift) & 1).astype(np.uint8)
        ones_count += ((codes >> shift) & 1).astype(np.uint8)

    is_uniform = transitions <= 2

    if encoding == "riu2":
        table = np.where(is_uniform, ones_count, num_neighbors + 1).astype(np.int32)
        return table, num_neighbors + 2

    if encoding == "num":
        non_uniform_label = (num_neighbors + 1) + (ones_count.astype(np.int32) - 2)
        table = np.where(is_uniform, ones_count, non_uniform_label).astype(np.int32)
        return table, 2 * num_neighbors - 2

    raise ValueError(f"Unsupported encoding: {encoding}")


def _apply_regional_filter(img, window_size, filter_type):
    if window_size == 1:
        return img
    if callable(filter_type):
        return filter_type(img, window_size)
    if filter_type == "median":
        return median_filter(img, size=window_size)
    if filter_type == "mean":
        return uniform_filter(img, size=window_size)
    raise ValueError(f"Unsupported filter_type: {filter_type}")


def _sample_circular_neighbors(img, radius, num_neighbors, margin):
    height, width = img.shape
    out_h = height - 2 * margin
    out_w = width - 2 * margin
    neighbors = np.empty((out_h, out_w, num_neighbors), dtype=np.float64)

    for k in range(num_neighbors):
        theta = 2.0 * np.pi * k / num_neighbors
        y = margin - radius * np.sin(theta)
        x = margin + radius * np.cos(theta)

        if abs(y - round(y)) < 1e-12:
            y = float(round(y))
        if abs(x - round(x)) < 1e-12:
            x = float(round(x))

        y1, x1 = int(np.floor(y)), int(np.floor(x))
        fy, fx = y - y1, x - x1
        y2 = y1 + 1 if fy > 0.0 else y1
        x2 = x1 + 1 if fx > 0.0 else x1

        q11 = img[y1 : y1 + out_h, x1 : x1 + out_w]
        if fx == 0.0 and fy == 0.0:
            neighbors[:, :, k] = q11
        else:
            q21 = img[y1 : y1 + out_h, x2 : x2 + out_w]
            q12 = img[y2 : y2 + out_h, x1 : x1 + out_w]
            q22 = img[y2 : y2 + out_h, x2 : x2 + out_w]
            neighbors[:, :, k] = (
                (1.0 - fx) * (1.0 - fy) * q11
                + fx * (1.0 - fy) * q21
                + (1.0 - fx) * fy * q12
                + fx * fy * q22
            )

    return neighbors


def _encode_binary_patterns(differences, lookup_table):
    bit_weights = 1 << np.arange(differences.shape[-1], dtype=np.uint32)
    raw_codes = np.sum((differences >= 0.0).astype(np.uint32) * bit_weights, axis=-1)
    return lookup_table[raw_codes]


def _compute_scale_histogram(
    outer_filtered,
    inner_filtered,
    center_filtered,
    outer_radius,
    inner_radius,
    num_neighbors,
    margin,
    lookup_table,
    num_bins,
    histogram_mode,
):
    height, width = center_filtered.shape
    valid_slice = (slice(margin, height - margin), slice(margin, width - margin))

    center_patch = center_filtered[valid_slice]
    ci_code = (center_patch >= center_patch.mean()).astype(np.int32)

    outer_neighbors = _sample_circular_neighbors(outer_filtered, outer_radius, num_neighbors, margin)
    if inner_radius == 0:
        inner_neighbors = inner_filtered[valid_slice][..., np.newaxis]
    else:
        inner_neighbors = _sample_circular_neighbors(inner_filtered, inner_radius, num_neighbors, margin)

    ni_diff = outer_neighbors - outer_neighbors.mean(axis=-1, keepdims=True)
    rd_diff = outer_neighbors - inner_neighbors

    ni_code = _encode_binary_patterns(ni_diff, lookup_table)
    rd_code = _encode_binary_patterns(rd_diff, lookup_table)

    if histogram_mode == "joint":
        joint_index = ci_code * (num_bins * num_bins) + ni_code * num_bins + rd_code
        return np.bincount(joint_index.ravel(), minlength=2 * num_bins * num_bins).astype(np.float64)

    if histogram_mode == "ni_only":
        return np.bincount(ni_code.ravel(), minlength=num_bins).astype(np.float64)

    if histogram_mode == "rd_only":
        return np.bincount(rd_code.ravel(), minlength=num_bins).astype(np.float64)

    if histogram_mode == "marginal":
        ci_hist = np.bincount(ci_code.ravel(), minlength=2).astype(np.float64)
        ni_hist = np.bincount(ni_code.ravel(), minlength=num_bins).astype(np.float64)
        rd_hist = np.bincount(rd_code.ravel(), minlength=num_bins).astype(np.float64)
        return np.concatenate((ci_hist, ni_hist, rd_hist))

    raise ValueError(f"Unsupported histogram_mode: {histogram_mode}")


def extract_mrelbp(
    img,
    radii=(2, 4, 6, 8),
    window_sizes=(3, 5, 7, 9),
    neighbors=8,
    center_window=3,
    encoding="riu2",
    filter_type="median",
    histogram_mode="joint",
    crop_mode="per_scale",
    normalize=True,
    eps=1e-12,
    **kwargs,
):
    """Extract MRELBP descriptor (default matches Template 2 RIU2 from Liu et al., 2016)."""
    if img.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}.")
    if len(radii) != len(window_sizes):
        raise ValueError("radii and window_sizes must have the same length.")

    if isinstance(neighbors, int):
        neighbors_per_scale = [neighbors] * len(radii)
    else:
        if len(neighbors) != len(radii):
            raise ValueError("neighbors must match the number of scales.")
        neighbors_per_scale = list(neighbors)

    img_f64 = np.asarray(img, dtype=np.float64)
    scaled = (img_f64 - img_f64.mean()) / (img_f64.std() + eps)

    unique_windows = set(window_sizes) | {center_window}
    filtered_cache = {
        w: _apply_regional_filter(scaled, w, filter_type)
        for w in unique_windows
    }

    scale_margins = []
    for i, (r_out, w_out) in enumerate(zip(radii, window_sizes)):
        r_in = 0.0 if i == 0 else radii[i - 1]
        w_in = center_window if i == 0 else window_sizes[i - 1]
        margin = max(
            int(np.ceil(r_out)) + w_out // 2,
            int(np.ceil(r_in)) + w_in // 2,
            center_window // 2,
        )
        scale_margins.append(margin)

    global_margin = max(scale_margins)
    min_dim = 2 * global_margin + 1
    if img_f64.shape[0] < min_dim or img_f64.shape[1] < min_dim:
        raise ValueError(f"Image shape {img_f64.shape} too small (min {min_dim}x{min_dim}).")

    scale_histograms = []
    for i, (r_out, w_out, num_p) in enumerate(zip(radii, window_sizes, neighbors_per_scale)):
        r_in = 0.0 if i == 0 else radii[i - 1]
        w_in = center_window if i == 0 else window_sizes[i - 1]
        margin = global_margin if crop_mode == "global" else scale_margins[i]

        lookup_table, num_bins = _build_encoding_table(num_p, encoding)
        hist = _compute_scale_histogram(
            filtered_cache[w_out],
            filtered_cache[w_in],
            filtered_cache[center_window],
            r_out,
            r_in,
            num_p,
            margin,
            lookup_table,
            num_bins,
            histogram_mode,
        )
        if normalize:
            hist /= hist.sum() + eps
        scale_histograms.append(hist)

    descriptor = np.concatenate(scale_histograms)
    if normalize:
        descriptor /= len(scale_histograms)
    return descriptor