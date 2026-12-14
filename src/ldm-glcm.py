import logging
import multiprocessing as mp
import os
import sys
from itertools import combinations, product
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import weibull_min
from tqdm import tqdm

logger = logging.getLogger(__name__)

_GLOBAL_CACHE: dict | None = None
_DEFAULT_PATCH_T_MIN = 15.0 / (128 * 128 * 4)


def _init_worker(cache: dict) -> None:
    global _GLOBAL_CACHE
    _GLOBAL_CACHE = cache


def fit_weibull(data: np.ndarray) -> tuple[float, float]:
    positive_data = data[data > 0]
    shape, _, scale = weibull_min.fit(positive_data, floc=0)
    return float(shape), float(scale)


@njit(fastmath=True, cache=True)
def fit_weibull_fast(data: np.ndarray) -> tuple[float, float]:
    """Fit a Weibull distribution in O(N log N) via least squares on median ranks."""
    valid = data[data > 1e-8]
    n = len(valid)
    if n < 2:
        return 0.0, 0.0

    x = np.sort(valid)
    f_vals = (np.arange(1, n + 1) - 0.3) / (n + 0.4)

    log_x = np.log(x)
    y = np.log(-np.log(1.0 - f_vals))

    mean_x = np.mean(log_x)
    mean_y = np.mean(y)

    ss_xy = np.sum((log_x - mean_x) * (y - mean_y))
    ss_xx = np.sum((log_x - mean_x) ** 2)

    if ss_xx == 0.0:
        return 0.0, 0.0

    alpha = ss_xy / ss_xx
    if abs(alpha) < 1e-12:
        return 0.0, 0.0

    intercept = mean_y - alpha * mean_x
    beta = np.exp(-intercept / alpha)
    return alpha, beta


def get_distance_transform(binary_mask: np.ndarray) -> np.ndarray:
    if np.sum(binary_mask) == 0:
        padded = np.pad(binary_mask, 1, mode="constant", constant_values=1).astype(np.uint8)
        dist = cv2.distanceTransform(1 - padded, cv2.DIST_L2, 3)
        return dist[1:-1, 1:-1]
    return cv2.distanceTransform((1 - binary_mask).astype(np.uint8), cv2.DIST_L2, 3)


def get_adaptive_thresholds(image_uint8: np.ndarray, n_thresholds: int) -> np.ndarray:
    hist, _ = np.histogram(image_uint8.ravel(), bins=256, range=(0, 256))
    cdf = np.cumsum(hist)
    cdf_norm = cdf / cdf[-1]

    min_cdf, max_cdf = cdf_norm.min(), cdf_norm.max()
    gray_levels = np.arange(256, dtype=np.float32)

    targets = min_cdf + np.arange(1, n_thresholds + 1) * (max_cdf - min_cdf) / (n_thresholds + 1)
    indices = np.argmin(np.abs(cdf_norm[:, None] - targets[None, :]), axis=0)
    return gray_levels[indices]


def precompute_distance_transforms(
    matrix: np.ndarray, thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    bins = []
    dts = []
    for threshold in thresholds:
        bin_mask = ((matrix >= threshold) & (matrix > 0)).astype(np.uint8)
        bins.append(bin_mask)
        dts.append(get_distance_transform(bin_mask))

    return np.stack(bins).astype(np.uint8), np.stack(dts).astype(np.float32)


def cache_all_distance_transforms(
    vignettes_with_glcm: dict,
    n_thresholds: int = 15,
    adaptive_th: bool = False,
) -> dict:
    """Build 4D binary and distance-transform tensors for all vignettes."""
    cache = {}
    logger.info("Caching distance transforms (n_th=%d, adaptive=%s)", n_thresholds, adaptive_th)

    for label, entries in vignettes_with_glcm.items():
        cache[label] = []
        for entry in entries:
            if len(entry) != 3:
                raise ValueError(
                    f"Unexpected entry length {len(entry)}; expected (vignette, glcm_list, aug_label)."
                )

            _, glcm_list, aug_label = entry
            bins_list = []
            dts_list = []
            masses_list = []

            for glcm in glcm_list:
                matrix = glcm.astype(np.float32)
                masses_list.append(np.sum(matrix))

                if adaptive_th:
                    max_val = float(matrix.max())
                    matrix_uint8 = (matrix / (max_val + 1e-8) * 255).astype(np.uint8)
                    thresholds = (get_adaptive_thresholds(matrix_uint8, n_thresholds) / 255.0) * max_val
                else:
                    min_val, max_val = float(matrix.min()), float(matrix.max())
                    if min_val == max_val:
                        thresholds = np.full(n_thresholds, min_val, dtype=np.float32)
                    else:
                        thresholds = np.linspace(min_val, max_val, n_thresholds, dtype=np.float32)

                bin_stack, dt_stack = precompute_distance_transforms(matrix, thresholds)
                bins_list.append(bin_stack)
                dts_list.append(dt_stack)

            cache[label].append(
                {
                    "aug_label": aug_label,
                    "tensor_bin": np.stack(bins_list),
                    "tensor_dt": np.stack(dts_list),
                    "tensor_mass": np.array(masses_list, dtype=np.float32),
                }
            )

    return cache


def compute_ldm_tensor(
    tensor_bin_a: np.ndarray,
    tensor_dt_a: np.ndarray,
    tensor_bin_b: np.ndarray,
    tensor_dt_b: np.ndarray,
) -> np.ndarray:
    n_th = min(tensor_bin_a.shape[1], tensor_bin_b.shape[1])
    ldm_stack = (tensor_bin_b[:, :n_th] * tensor_dt_a[:, :n_th]) + (
        tensor_bin_a[:, :n_th] * tensor_dt_b[:, :n_th]
    )
    return np.mean(ldm_stack, axis=1)


def _process_pair_task(
    label1: str,
    idx1: int,
    label2: str,
    idx2: int,
    min_samples: int,
    patch_t_min: float,
) -> dict:
    entry1 = _GLOBAL_CACHE[label1][idx1]
    entry2 = _GLOBAL_CACHE[label2][idx2]

    all_ldms = compute_ldm_tensor(
        entry1["tensor_bin"],
        entry1["tensor_dt"],
        entry2["tensor_bin"],
        entry2["tensor_dt"],
    )

    mass1 = entry1["tensor_mass"]
    mass2 = entry2["tensor_mass"]
    num_glcms = all_ldms.shape[0]
    is_patch_mode = num_glcms > 1

    alphas = np.zeros(num_glcms, dtype=np.float32)
    betas = np.zeros(num_glcms, dtype=np.float32)

    for k in range(num_glcms):
        if is_patch_mode:
            m1, m2 = mass1[k], mass2[k]
            if m1 < patch_t_min and m2 < patch_t_min:
                continue
            ldm_matrix = all_ldms[k] * ((m1 + m2) * 0.5)
        else:
            ldm_matrix = all_ldms[k]

        vals = ldm_matrix.ravel()
        vals = vals[vals > 1e-8]

        if len(vals) >= min_samples and np.var(vals) > 1e-6 and len(np.unique(vals)) > 2:
            alpha, beta = fit_weibull_fast(vals)
            alphas[k] = alpha
            betas[k] = beta

    result = {
        "texture1": label1,
        "texture2": label2,
        "idx1": idx1,
        "idx2": idx2,
    }
    for k in range(num_glcms):
        result[f"alpha_{k}"] = float(alphas[k])
        result[f"beta_{k}"] = float(betas[k])

    return result


def _worker_wrapper(args: tuple) -> dict:
    return _process_pair_task(*args)


def _resolve_n_jobs(n_jobs: int) -> int:
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    total_cores = int(slurm_cpus) if slurm_cpus is not None else (os.cpu_count() or 1)
    if n_jobs > 0:
        return min(n_jobs, total_cores)
    return total_cores


def _write_parquet_chunk(results: list[dict], output_dir: Path, chunk_index: int) -> None:
    df_chunk = pd.DataFrame(results)
    df_chunk["texture1"] = df_chunk["texture1"].astype("category")
    df_chunk["texture2"] = df_chunk["texture2"].astype("category")
    df_chunk["idx1"] = df_chunk["idx1"].astype("int32")
    df_chunk["idx2"] = df_chunk["idx2"].astype("int32")

    float_cols = [c for c in df_chunk.columns if c.startswith(("alpha_", "beta_"))]
    df_chunk[float_cols] = df_chunk[float_cols].astype("float32")

    chunk_path = output_dir / f"part_{chunk_index:04d}.parquet"
    df_chunk.to_parquet(chunk_path, engine="pyarrow", compression="zstd", index=False)


def _build_pair_tasks(
    vignettes_with_glcm: dict,
    min_samples: int,
    patch_t_min: float,
) -> list[tuple]:
    tasks = []

    # Intra-class pairs
    for label, vigs in vignettes_with_glcm.items():
        if len(vigs) < 2:
            continue
        for i, j in combinations(range(len(vigs)), 2):
            tasks.append((label, i, label, j, min_samples, patch_t_min))

    # Inter-class pairs
    labels = list(vignettes_with_glcm.keys())
    for label1, label2 in combinations(labels, 2):
        n1, n2 = len(vignettes_with_glcm[label1]), len(vignettes_with_glcm[label2])
        for i, j in product(range(n1), range(n2)):
            tasks.append((label1, i, label2, j, min_samples, patch_t_min))

    return tasks


def run_glcm_ldm_weibull(
    vignettes_with_glcm: dict,
    output_dir: str | Path,
    n_thresholds: int = 15,
    adaptive_th: bool = False,
    n_jobs: int = -1,
    chunk_size: int = 500_000,
    imap_chunksize: int = 2000,
    min_samples: int = 15,
    patch_t_min: float = _DEFAULT_PATCH_T_MIN,
) -> int:
    global _GLOBAL_CACHE

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    cache = cache_all_distance_transforms(vignettes_with_glcm, n_thresholds, adaptive_th)
    tasks = _build_pair_tasks(vignettes_with_glcm, min_samples=min_samples, patch_t_min=patch_t_min)
    actual_n_jobs = _resolve_n_jobs(n_jobs)

    logger.info("Computing LDM for %d pairs on %d cores", len(tasks), actual_n_jobs)

    use_fork = sys.platform.startswith("linux")
    if use_fork:
        _GLOBAL_CACHE = cache
        ctx = mp.get_context("fork")
        pool_kwargs = {}
    else:
        ctx = mp.get_context("spawn")
        pool_kwargs = {"initializer": _init_worker, "initargs": (cache,)}

    results: list[dict] = []
    chunk_index = 0
    total_samples = 0

    try:
        with ctx.Pool(processes=actual_n_jobs, **pool_kwargs) as pool:
            iterator = pool.imap_unordered(_worker_wrapper, tasks, chunksize=imap_chunksize)
            for res in tqdm(
                iterator,
                total=len(tasks),
                desc="LDM Computation",
                file=sys.stdout,
                leave=True,
                mininterval=60.0,
                maxinterval=120.0,
                ascii=True,
            ):
                total_samples += 1
                results.append(res)
                if len(results) >= chunk_size:
                    _write_parquet_chunk(results, output_path, chunk_index)
                    results.clear()
                    chunk_index += 1

        if results:
            _write_parquet_chunk(results, output_path, chunk_index)
    finally:
        _GLOBAL_CACHE = None

    return total_samples