import numpy as np
import cv2
from skimage.feature import local_binary_pattern

from letrist import get_letrist_features, make_GD_filters
# from mrelbp import MRELBP
from lgonbp import _get_liop_mapping, _compute_LGOP_core, _compute_NLBP_core, _get_P_for_radius

def extract_lbp(patch, P=8, R=1, method='uniform'):
    lbp = local_binary_pattern(patch, P, R, method)
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins))
    return hist / (hist.sum() + 1e-8)


def extract_letrist(patch, sigmas=[1, 2, 4], Ls=3, Lr=5, K=2, C=1):
    F_filters = make_GD_filters(sigmas)
    img_norm = patch.astype(np.float64) / 255.
    img_norm = (img_norm - np.mean(img_norm)) / (np.std(img_norm) + 1e-8)
    
    hist = get_letrist_features(F_filters, sigmas, img_norm, Ls, Lr, K, C)
    return hist / (np.sum(hist) + 1e-8)

# def extract_mrelbp(patch, **kwargs):
#     """Extrait l'histogramme MRELBP."""
#     hist = MRELBP(patch, parameters=kwargs, normalize=True)
#     return hist.flatten() # S'assurer que c'est bien 1D

def extract_lgonbp(img, radii=[3, 5, 7], mean_filters=[1, 3, 5], anchors=3, **kwargs):
    """Combines LGOP and NLBP by applying mean filters as defined in paper."""
    img = (img.astype(np.float32) - np.mean(img)) / (np.std(img) + 1e-6)
    liop_map = _get_liop_mapping()
    
    hists = []
    for i, r in enumerate(radii):
        P = _get_P_for_radius(r)
        
        ksize = mean_filters[i] if i < len(mean_filters) else 1
        if ksize > 1:
            img_filtered = cv2.blur(img, (ksize, ksize), borderType=cv2.BORDER_REFLECT)
        else:
            img_filtered = img
            
        lgop_feat = _compute_LGOP_core(img_filtered, r, P, liop_map)
        nlbp_feat = _compute_NLBP_core(img_filtered, r, P, J=anchors)
        hists.append(np.concatenate([lgop_feat, nlbp_feat]))
        
    hist = np.concatenate(hists)
    return hist / (np.sum(hist) + 1e-10)

