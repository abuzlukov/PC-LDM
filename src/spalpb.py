from dataclasses import dataclass

import numpy as np
from scipy.ndimage import correlate


KIRSCH_MASKS = np.array(
    [
        [[-3, -3, 5], [-3, 0, 5], [-3, -3, 5]],
        [[-3, 5, 5], [-3, 0, 5], [-3, -3, -3]],
        [[5, 5, 5], [-3, 0, -3], [-3, -3, -3]],
        [[5, 5, -3], [5, 0, -3], [-3, -3, -3]],
        [[5, -3, -3], [5, 0, -3], [5, -3, -3]],
        [[-3, -3, -3], [5, 0, -3], [5, 5, -3]],
        [[-3, -3, -3], [-3, 0, -3], [5, 5, 5]],
        [[-3, -3, -3], [-3, 0, 5], [-3, 5, 5]],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class SPALBPConfig:
    radius_sets: tuple[tuple[int, int, int, int], ...] = ((1, 2, 3, 4), (3, 4, 5, 6))
    normalize: bool = True


SPALBP_BEST = SPALBPConfig(radius_sets=((1, 2, 3, 4), (3, 4, 5, 6)))
SPALBP_TRIPLE = SPALBPConfig(radius_sets=((1, 2, 3, 4), (2, 3, 4, 5), (3, 4, 5, 6)))


def sample_circle(image: np.ndarray, radius: int, num_points: int, margin: int) -> np.ndarray:
    height, width = image.shape
    out_h = height - 2 * margin
    out_w = width - 2 * margin
    sampled = np.empty((out_h, out_w, num_points), dtype=np.float64)

    for k in range(num_points):
        theta = 2.0 * np.pi * k / num_points
        y = margin - radius * np.sin(theta)
        x = margin + radius * np.cos(theta)

        if abs(y - round(y)) < 1e-6:
            y = float(round(y))
        if abs(x - round(x)) < 1e-6:
            x = float(round(x))

        y1 = int(np.floor(y))
        x1 = int(np.floor(x))
        fy = y - y1
        fx = x - x1
        y2 = y1 + 1 if fy > 0.0 else y1
        x2 = x1 + 1 if fx > 0.0 else x1

        q11 = image[y1 : y1 + out_h, x1 : x1 + out_w]
        if fx == 0.0 and fy == 0.0:
            sampled[:, :, k] = q11
        else:
            q21 = image[y1 : y1 + out_h, x2 : x2 + out_w]
            q12 = image[y2 : y2 + out_h, x1 : x1 + out_w]
            q22 = image[y2 : y2 + out_h, x2 : x2 + out_w]
            sampled[:, :, k] = (
                (1.0 - fx) * (1.0 - fy) * q11
                + fx * (1.0 - fy) * q21
                + (1.0 - fx) * fy * q12
                + fx * fy * q22
            )

    return sampled


def build_ring_templates(image: np.ndarray, radius: int, margin: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if radius == 1:
        ring = sample_circle(image, radius=1, num_points=8, margin=margin)
        return ring, ring, ring

    if radius == 2:
        pts = sample_circle(image, radius=2, num_points=16, margin=margin)
        ring = pts.reshape(pts.shape[0], pts.shape[1], 8, 2).mean(axis=-1)
        return ring, ring, ring

    pts = sample_circle(image, radius=radius, num_points=24, margin=margin)
    out_h, out_w, _ = pts.shape
    st1 = np.roll(pts, 1, axis=-1).reshape(out_h, out_w, 8, 3).mean(axis=-1)
    st2 = pts.reshape(out_h, out_w, 8, 3).mean(axis=-1)
    st3 = np.roll(pts, 2, axis=-1).reshape(out_h, out_w, 8, 3).mean(axis=-1)
    return st1, st2, st3


def compute_adaptive_scale_indices(image: np.ndarray, margin: int) -> np.ndarray:
    height, width = image.shape
    out_h = height - 2 * margin
    out_w = width - 2 * margin
    scale_indices = np.empty((out_h, out_w, 8), dtype=np.intp)

    for k in range(8):
        grad = np.abs(correlate(image, KIRSCH_MASKS[k], mode="constant", cval=0.0))
        grad = grad[margin : height - margin, margin : width - margin]

        t1 = grad.mean()
        low = grad[grad <= t1]
        high = grad[grad > t1]
        t2 = low.mean() if low.size > 0 else t1
        t3 = high.mean() if high.size > 0 else t1

        # Index 0 maps to smallest radius (highest gradient), index 3 to largest radius (smoothest area)
        idx = np.zeros_like(grad, dtype=np.intp)
        idx[grad <= t2] = 3
        idx[(grad > t2) & (grad <= t1)] = 2
        idx[(grad > t1) & (grad <= t3)] = 1
        scale_indices[:, :, k] = idx

    return scale_indices


def encode_riu2(bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    transitions = np.sum(bits != np.roll(bits, -1, axis=-1), axis=-1)
    ones = np.sum(bits, axis=-1, dtype=np.int32)
    riu2 = np.where(transitions > 2, 9, ones)
    return riu2, ones


def recover_uniform_patterns(
    riu2_1: np.ndarray,
    riu2_2: np.ndarray,
    riu2_3: np.ndarray,
    ones_1: np.ndarray,
) -> np.ndarray:
    dist_2 = np.where(riu2_2 == 9, 50, np.abs(riu2_2 - ones_1))
    dist_3 = np.where(riu2_3 == 9, 50, np.abs(riu2_3 - ones_1))
    best_alt = np.where(dist_2 <= dist_3, riu2_2, riu2_3)
    return np.where(riu2_1 == 9, best_alt, riu2_1)


def extract_spalbp_block(
    image: np.ndarray,
    radii: tuple[int, int, int, int],
) -> np.ndarray:
    sorted_radii = tuple(sorted(radii))
    margin = sorted_radii[-1]
    height, width = image.shape
    if height <= 2 * margin or width <= 2 * margin:
        raise ValueError(f"Image shape {image.shape} is too small for max radius {margin}.")

    scale_idx = compute_adaptive_scale_indices(image, margin)
    rings = [build_ring_templates(image, r, margin) for r in sorted_radii]

    center = image[margin : height - margin, margin : width - margin]
    center_expanded = center[..., np.newaxis]

    s_riu2_list, m_riu2_list = [], []
    s_ones_1 = m_ones_1 = None

    for template_idx in range(3):
        stacked = np.stack([rings[s][template_idx] for s in range(4)], axis=-1)
        selected = np.take_along_axis(stacked, scale_idx[..., np.newaxis], axis=-1)[..., 0]

        sign_bits = selected >= center_expanded
        mag = np.abs(selected - center_expanded)
        mag_bits = mag >= mag.mean()

        s_riu2, s_ones = encode_riu2(sign_bits)
        m_riu2, m_ones = encode_riu2(mag_bits)
        s_riu2_list.append(s_riu2)
        m_riu2_list.append(m_riu2)

        if template_idx == 0:
            s_ones_1 = s_ones
            m_ones_1 = m_ones

    clbp_s = recover_uniform_patterns(s_riu2_list[0], s_riu2_list[1], s_riu2_list[2], s_ones_1)
    clbp_m = recover_uniform_patterns(m_riu2_list[0], m_riu2_list[1], m_riu2_list[2], m_ones_1)
    clbp_c = (center >= image.mean()).astype(np.int32)

    joint_index = clbp_s + (clbp_m + clbp_c * 10) * 10
    return np.bincount(joint_index.ravel(), minlength=200).astype(np.float64)


def extract_spalbp(
    image: np.ndarray,
    config: SPALBPConfig = SPALBP_BEST,
    eps: float = 1e-12,
) -> np.ndarray:
    if image.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {image.shape}.")

    img = np.asarray(image, dtype=np.float64)
    blocks = []
    for radii in config.radius_sets:
        hist = extract_spalbp_block(img, radii)
        if config.normalize:
            hist /= hist.sum() + eps
        blocks.append(hist)

    descriptor = np.concatenate(blocks)
    if config.normalize:
        descriptor /= len(blocks)
    return descriptor
