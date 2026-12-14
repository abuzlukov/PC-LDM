import numpy as np
import cv2
from skimage.feature import local_binary_pattern

from .letrist import get_letrist_features, make_GD_filters
from .mrelbp import get_mrelbp_features
from .lgonbp import get_lgonbp_features
from .sarlbp import get_sarlbp_features 
from .spalpb import get_spalbp_features

def extract_lbp(img: np.ndarray, P=8, R=1, method='uniform'):
    if img.ndim != 2:
            raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}.")
    lbp = local_binary_pattern(img, P, R, method)
    n_bins = int(lbp.max() + 1)
    descriptor, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    return descriptor


def extract_letrist(img: np.ndarray, sigmas=[1, 2, 4], Ls=3, Lr=5, K=2, C=1):
    if img.ndim != 2:
                raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}.")
    F_filters = make_GD_filters(sigmas)
    img_norm = img.astype(np.float64) / 255.
    img_norm = (img_norm - np.mean(img_norm)) / (np.std(img_norm) + 1e-8)
    
    descriptor = get_letrist_features(F_filters, sigmas, img_norm, Ls, Lr, K, C)
    return descriptor


def extract_mrelbp(
        img: np.ndarray, radii=(2, 4, 6, 8), window_sizes=(3, 5, 7, 9),
        neighbors=8, center_window=3, encoding="riu2",
        filter_type="median", histogram_mode="joint",
        crop_mode="per_scale", **kwargs, ):
    """Extract MRELBP descriptor (default matches Template 2 RIU2 from Liu et al., 2016)."""
    if img.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}.")
    
    img_norm = np.asarray(img, dtype=np.float64)
    img_norm = (img_norm - img_norm.mean()) / (img_norm.std() + 1e-8)

    descriptor = get_mrelbp_features(img_norm, radii, window_sizes, neighbors, center_window, encoding, filter_type, histogram_mode, crop_mode)
    return descriptor


def extract_lgonbp(img, radii=[3, 5, 7], mean_filters=[1, 3, 5], anchors=3, **kwargs):
    """Combines LGOP and NLBP by applying mean filters as defined in paper."""
    if img.ndim != 2:
            raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}.")
    img_norm = np.asarray(img, dtype=np.float64)
    img_norm = (img_norm - img_norm.mean()) / (img_norm.std() + 1e-8)

    descriptor = get_lgonbp_features(img_norm, radii, mean_filters, anchors, **kwargs)
    return descriptor


def extract_sarlbp(img: np.ndarray, max_radius=7, window_size=3, encoding="robust", **kwargs, ):
    if img.ndim != 2:
            raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}.")
    img = np.asarray(img, dtype=np.float64)

    descriptor = get_sarlbp_features(img, max_radius, window_size, encoding, **kwargs, )
    return descriptor


def extract_spalbp(img: np.ndarray, radius_sets=((1, 2, 3, 4), (3, 4, 5, 6))):
    if img.ndim != 2:
            raise ValueError(f"Expected a 2D grayscale image, got shape {img.shape}.")
    
    img = np.asarray(img, dtype=np.float64)
    
    descriptor = get_spalbp_features(img, radius_sets)
    return descriptor

img_test = np.random.rand(256, 256)
print(extract_spalbp(img_test).shape)