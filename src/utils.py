import logging
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.util import view_as_blocks

logger = logging.getLogger(__name__)


def load_grayscale_image(image_path: Path) -> np.ndarray:
    with Image.open(image_path) as img:
        return np.asarray(img.convert("L"), dtype=np.uint8)


def center_crop(image: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    height, width = image.shape
    start_y = (height - target_height) // 2
    start_x = (width - target_width) // 2
    return image[start_y : start_y + target_height, start_x : start_x + target_width]


def extract_non_overlapping_patches(
    image: np.ndarray,
    patch_size: int,
    crop_size: int | None = None,
) -> list[np.ndarray]:
    height, width = image.shape

    if crop_size is not None:
        if crop_size % patch_size != 0:
            raise ValueError(
                f"crop_size ({crop_size}) must be divisible by patch_size ({patch_size})."
            )
        if height < crop_size or width < crop_size:
            raise ValueError(f"Image too small ({height}x{width}) for crop_size={crop_size}.")
        working_image = center_crop(image, crop_size, crop_size)
    else:
        usable_height = (height // patch_size) * patch_size
        usable_width = (width // patch_size) * patch_size
        if usable_height == 0 or usable_width == 0:
            raise ValueError(f"Image too small ({height}x{width}) for patch_size={patch_size}.")
        working_image = center_crop(image, usable_height, usable_width)

    blocks = view_as_blocks(working_image, block_shape=(patch_size, patch_size))
    return list(blocks.reshape(-1, patch_size, patch_size))


def load_texture_dataset(
    base_dir: str | Path,
    patch_size: int | None = None,
    crop_size: int | None = None,
    file_pattern: str = "*.png",
) -> dict[str, list[np.ndarray]]:
    """Load a texture dataset as a mapping from class name to grayscale uint8 images.

    Supports two directory layouts:
    - Subdirectories per class (e.g., KTH-TIPS) when `patch_size` is None.
    - Flat directory with one image per class subdivided into patches (e.g., Brodatz, STex)
      when `patch_size` is provided.
    """
    root = Path(base_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    logger.info("Loading dataset from %s", root)
    dataset: dict[str, list[np.ndarray]] = {}

    if patch_size is None:
        class_dirs = sorted(path for path in root.iterdir() if path.is_dir())
        for class_dir in class_dirs:
            image_paths = sorted(class_dir.glob(file_pattern))
            if not image_paths:
                logger.warning("No files matching '%s' in %s", file_pattern, class_dir)
                continue
            dataset[class_dir.name] = [load_grayscale_image(path) for path in image_paths]
        return dataset

    image_paths = sorted(root.glob(file_pattern))
    if not image_paths:
        logger.warning("No files matching '%s' in %s", file_pattern, root)
        return dataset

    for image_path in image_paths:
        class_name = image_path.stem
        image = load_grayscale_image(image_path)

        try:
            dataset[class_name] = extract_non_overlapping_patches(
                image,
                patch_size=patch_size,
                crop_size=crop_size,
            )
        except ValueError as exc:
            logger.warning("Skipping %s: %s", class_name, exc)

    return dataset


def _apply_noise(
    image: np.ndarray,
    noise_type: str | None,
    params: dict | float | None,
    rng: np.random.default_rng,
) -> np.ndarray:
    if noise_type is None or noise_type == "none":
        return image.copy()

    if noise_type == "gaussian":
        sigma = params["sigma"] if isinstance(params, dict) else (params or 10.0)
        noisy = image.astype(np.float32) + rng.normal(0.0, sigma, size=image.shape)
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)

    if noise_type == "salt_pepper":
        amount = params["amount"] if isinstance(params, dict) else (params or 0.02)
        noisy = image.copy()
        draw = rng.random(image.shape)
        noisy[draw < amount / 2.0] = 0
        noisy[(draw >= amount / 2.0) & (draw < amount)] = 255
        return noisy

    if noise_type == "speckle":
        sigma = params["sigma"] if isinstance(params, dict) else (params or 0.1)
        img_float = image.astype(np.float32)
        noisy = img_float + img_float * rng.normal(0.0, sigma, size=image.shape)
        return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)

    raise ValueError(f"Unsupported noise_type: {noise_type!r}")
 

def augment_vignette(
        vignette:np.ndarray,
        rotation_angles: list[int] | None = None,
        noise_types: list[str |None] | None = None,
        noise_params: dict | None = None,
        rng: np.random.Generator | None = None,
        ) -> list[tuple[np.ndarray, str, int, str]]:
    if rng is None:
        rng = np.random.default_rng(42)

    angles = rotation_angles if rotation_angles is not None else [0]
    noises = noise_types if noise_types is not None else ["none"]
    params_map = noise_params or {}

    augmented = []

    for angle in angles:
        if angle % 90 != 0:
            raise ValueError(f"Rotation angle must be a multiple of 90 degrees, got {angle}")

        # Exact lossless rotation without interpolation artifacts
        rotated = np.rot90(vignette, k=(angle // 90) % 4)

        for noise_type in noises:
            noise_name = "none" if noise_type is None else noise_type
            aug_vig = _apply_noise(rotated, noise_name, params_map.get(noise_name), rng)
            aug_label = f"rot{angle}_nt{noise_name}"
            augmented.append((aug_vig, aug_label, angle, noise_name))

    return augmented