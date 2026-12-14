import json
import logging
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from skimage.feature import graycomatrix
from tqdm import tqdm

from src import descriptors_main, ldm_glcm, utils_main as utils

logger = logging.getLogger(__name__)

DESCRIPTOR_REGISTRY: dict[str, Callable] = {
    "lbp": descriptors_main.extract_lbp,
    "mrelbp": descriptors_main.extract_mrelbp,
    "letrist": descriptors_main.extract_letrist,
    "hog": descriptors_main.extract_hog,
    "lpq": descriptors_main.extract_lpq,
    "lgop": descriptors_main.extract_lgop,
    "nlbp": descriptors_main.extract_nlbp,
    "lgnbp": descriptors_main.extract_lgnbp,
}

_META_KEYS = {"name", "dataset", "descriptor_type", "use_ldm", "enabled", "patch_size", "label"}


def load_manifest(manifest_path: Path) -> dict:
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def update_manifest(
    manifest_path: Path,
    job_label: str,
    job_params: dict,
    n_samples: int,
    elapsed_sec: float,
) -> None:
    manifest = load_manifest(manifest_path)
    manifest[job_label] = {
        "timestamp": time.ctime(),
        "elapsed_time_sec": round(elapsed_sec, 2),
        "n_samples": n_samples,
        "params": job_params,
    }
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=4)


def make_job_label(dataset_name: str, job_params: dict) -> str:
    if "name" in job_params:
        return f"{dataset_name}__{job_params['name']}"

    ignored = {"descriptor_type", "use_ldm", "label", "dataset", "enabled"}
    hparams = [
        f"{k}_{str(v).replace(' ', '')}"
        for k, v in sorted(job_params.items())
        if k not in ignored
    ]
    return f"{dataset_name}__{job_params['descriptor_type']}_" + "_".join(hparams)


def _split_glcm_into_patches(glcm: np.ndarray, patch_size: int) -> list[np.ndarray]:
    h, w = glcm.shape
    cropped = glcm[: h - (h % patch_size), : w - (w % patch_size)]
    new_h, new_w = cropped.shape
    patches = (
        cropped.reshape(new_h // patch_size, patch_size, new_w // patch_size, patch_size)
        .swapaxes(1, 2)
        .reshape(-1, patch_size, patch_size)
    )
    return list(patches)


def build_vignettes_ldm(
    vignettes: dict[str, list[np.ndarray]],
    job_params: dict,
    common_params: dict,
    job_label: str,
) -> dict:
    levels = job_params.get("levels", 128)
    radii = job_params.get("radii", [5])
    patch_size = job_params.get("patch_size")
    mask_selection = job_params.get("mask_selection")

    angles_deg = common_params.get("angles_deg", [0, 45, 90, 135])
    angles_rad = np.deg2rad(angles_deg)
    symmetric = common_params.get("symmetric", True)

    rotation_angles = common_params.get("rotation_angles", [0])
    noise_types = common_params.get("noise_types", [None])
    noise_params = common_params.get("noise_params", {})

    mask_full_res = None
    if mask_selection:
        import get_mask_patch_ldm as mask_utils

        n_feat = job_params.get("n_features") if mask_selection == "n-best" else None
        mask = mask_utils.get_importance_betas(radii[0], plot=False, get_mask=True, N_features=n_feat)
        mask_full_res = np.kron(mask > 0, np.ones((16, 16)))

    vignettes_with_features = {}
    quant_step = 256 // levels

    for label, vigs in tqdm(
        vignettes.items(),
        desc=f"Building GLCMs ({job_label})",
        leave=True,
        mininterval=60.0,
        maxinterval=120.0,
        ascii=True,
        file=sys.stdout,
    ):
        vignettes_with_features[label] = []
        for vignette in vigs:
            aug_list = utils.augment_vignette(
                vignette,
                rotation_angles=rotation_angles,
                noise_types=noise_types,
                noise_params=noise_params,
            )

            for aug_vig, aug_label, _, _ in aug_list:
                quantized = (aug_vig // quant_step).astype(np.uint8)
                feature_channels = []

                for radius in radii:
                    glcm_4d = graycomatrix(
                        quantized,
                        distances=[radius],
                        angles=angles_rad,
                        levels=levels,
                        symmetric=symmetric,
                        normed=True,
                    )
                    glcm_sum = np.sum(glcm_4d, axis=3).squeeze()

                    if patch_size is not None:
                        feature_channels.extend(_split_glcm_into_patches(glcm_sum, patch_size))
                    elif mask_full_res is not None:
                        feature_channels.append(glcm_sum * mask_full_res)
                    else:
                        feature_channels.append(glcm_sum)

                vignettes_with_features[label].append((aug_vig, feature_channels, aug_label))

    return vignettes_with_features


def extract_unary_features(
    vignettes: dict[str, list[np.ndarray]],
    job_params: dict,
) -> pd.DataFrame:
    desc_type = job_params["descriptor_type"]
    if desc_type not in DESCRIPTOR_REGISTRY:
        raise ValueError(f"Unknown descriptor '{desc_type}'. Available: {list(DESCRIPTOR_REGISTRY)}")

    desc_func = DESCRIPTOR_REGISTRY[desc_type]
    patch_size = job_params.get("patch_size")
    desc_kwargs = {k: v for k, v in job_params.items() if k not in _META_KEYS}

    rows = []
    for label, vig_list in tqdm(
        vignettes.items(),
        desc=f"Extracting {desc_type}",
        leave=False,
        mininterval=1.0,
        file=sys.stdout,
    ):
        for vig_idx, vig in enumerate(vig_list):
            feats_list = utils.process_image_spatial(vig, desc_func, patch_size, **desc_kwargs)
            for patch_idx, feat in enumerate(feats_list):
                rows.append([label, vig_idx, patch_idx, *feat.tolist()])

    if not rows:
        raise RuntimeError(f"No features extracted for descriptor '{desc_type}'.")

    n_features = len(rows[0]) - 3
    columns = ["texture_id", "vig_idx", "patch_idx"] + [f"f_{i}" for i in range(n_features)]
    return pd.DataFrame(rows, columns=columns)


def run_single_job(
    dataset_name: str,
    vignettes: dict[str, list[np.ndarray]],
    job_params: dict,
    common_params: dict,
    output_dir: str | Path,
    force: bool = False,
) -> None:
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.json"
    manifest = load_manifest(manifest_path)

    job_label = make_job_label(dataset_name, job_params)
    if not force and job_label in manifest:
        logger.info("Skipping already completed job: %s", job_label)
        return

    t0 = time.perf_counter()
    use_ldm = job_params.get("use_ldm", False)

    if use_ldm:
        vignettes_with_features = build_vignettes_ldm(
            vignettes, job_params, common_params, job_label
        )
        n_samples = ldm_glcm.run_glcm_ldm_weibull(
            vignettes_with_features,
            output_dir=out_root / job_label,
            n_thresholds=common_params.get("n_thresholds", 15),
            adaptive_th=common_params.get("adaptive_th", False),
            n_jobs=common_params.get("n_jobs", -1),
            chunk_size=common_params.get("chunk_size", 500_000),
            imap_chunksize=common_params.get("imap_chunksize", 2000),
        )
    else:
        df_results = extract_unary_features(vignettes, job_params)
        df_results.to_parquet(out_root / f"{job_label}.parquet", index=False)
        n_samples = len(df_results)

    elapsed = time.perf_counter() - t0
    update_manifest(manifest_path, job_label, job_params, n_samples, elapsed)
    logger.info("Finished %s (%d samples in %.1fs)", job_label, n_samples, elapsed)