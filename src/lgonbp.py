import numpy as np
from scipy.ndimage import map_coordinates

"""
Reimplementation of LGONBP from: https://github.com/stc-cqupt/LGONBP/
"""

def _get_liop_mapping():
    """Mapping of 24 possible permutations."""
    perms = [
        1234, 1243, 1324, 1342, 1423, 1432, 2134, 2143, 2314, 2341, 2413, 2431,
        3124, 3142, 3214, 3241, 3412, 3421, 4123, 4132, 4213, 4231, 4312, 4321
    ]
    return {val: idx for idx, val in enumerate(perms)}

def _get_P_for_radius(R):
    if R == 1: return 8
    elif R == 2: return 16
    else: return 24

def _extract_circular_neighbors(img, R, P):
    H, W = img.shape
    angles = np.linspace(0, 2 * np.pi, P, endpoint=False)
    dy = -R * np.sin(angles)
    dx = R * np.cos(angles)
    
    margin = int(np.ceil(R))
    if H <= 2*margin or W <= 2*margin:
        return np.zeros((P, H, W)), img
        
    y_grid, x_grid = np.meshgrid(np.arange(margin, H - margin), 
                                 np.arange(margin, W - margin), indexing='ij')
    
    neighbors = np.zeros((P, y_grid.shape[0], y_grid.shape[1]), dtype=np.float32)
    for i in range(P):
        coords = np.vstack((y_grid.ravel() + dy[i], x_grid.ravel() + dx[i]))
        neighbors[i] = map_coordinates(img, coords, order=1, mode='nearest').reshape(y_grid.shape)
        
    center = img[margin:H-margin, margin:W-margin]
    return neighbors, center

def _compute_LGOP_core(img, R, P, liop_map):
    neighbors, center = _extract_circular_neighbors(img, R, P)
    n_groups = P // 4
    if neighbors.shape[1] == 0: return np.zeros(48 * n_groups)
    
    P_dim = neighbors.shape[0]
    
    # Dominant direction and circular shift
    DN = np.abs(neighbors - np.mean(neighbors, axis=0))
    max_idx = np.argmax(DN, axis=0)
    idx_grid = np.arange(P_dim)[:, None, None]
    shift_idx = (idx_grid + max_idx[None, :, :]) % P_dim
    N_shifted = np.take_along_axis(neighbors, shift_idx, axis=0)
    
    M = [N_shifted[np.arange(i, P_dim, n_groups), :, :] for i in range(n_groups)]
    weights = np.array([1000, 100, 10, 1])[:, None, None]
    
    mask_center = (center >= np.mean(img)).astype(int)
    histograms = []
    
    for m in M:
        m_sorted_idx = np.argsort(-m, axis=0, kind='stable')
        order_vals = m_sorted_idx + 1 
        liop_code = np.sum(order_vals * weights, axis=0)
        
        mapped_liop = np.vectorize(lambda x: liop_map.get(x, 0))(liop_code)
        mapped_liop_split = mapped_liop + (mask_center * 24)
        
        hist, _ = np.histogram(mapped_liop_split.ravel(), bins=48, range=(0, 48))
        histograms.append(hist)
        
    return np.concatenate(histograms)

def _compute_NLBP_core(img, R, P, J=3):
    """NLBP computation with Extended RIU2 encoding (eriu2)."""
    neighbors, center = _extract_circular_neighbors(img, R, P)
    if neighbors.shape[1] == 0: return np.zeros((P+6) * 2 * J)
    
    # Split valid central pixels into J equal intervals to compute anchors
    sorted_center = np.sort(center.ravel())
    split_size = len(sorted_center) // J
    nlms = [np.mean(sorted_center[j * split_size : (j + 1) * split_size]) for j in range(J)]

    mask_center = (center >= np.mean(img)).astype(int)
    num_bins = P + 6 # ERIU2 encoding
    histograms = []
    
    for nlm in nlms:
        binary_neighbors = (neighbors >= nlm).astype(int)
        
        shifted_binary = np.roll(binary_neighbors, -1, axis=0)
        transitions = np.sum(np.abs(binary_neighbors - shifted_binary), axis=0)
        num_ones = np.sum(binary_neighbors, axis=0)
        
        # ERIU2 (Eq. 15 paper)
        mapped_lbp = np.zeros_like(num_ones)
        mapped_lbp = np.where(transitions <= 2, num_ones, mapped_lbp)
        mapped_lbp = np.where(transitions == 4, P + 1, mapped_lbp)
        mapped_lbp = np.where(transitions == 6, P + 2, mapped_lbp)
        mapped_lbp = np.where(transitions == 8, P + 3, mapped_lbp)
        mapped_lbp = np.where(transitions == 10, P + 4, mapped_lbp)
        mapped_lbp = np.where(transitions > 10, P + 5, mapped_lbp)
        
        # Séparation liée au centre
        mapped_lbp_split = mapped_lbp + (mask_center * num_bins)
        
        hist, _ = np.histogram(mapped_lbp_split.ravel(), bins=num_bins*2, range=(0, num_bins*2))
        histograms.append(hist)
        
    return np.concatenate(histograms)


def get_lgonbp_features(img, radii=[3, 5, 7], mean_filters=[1, 3, 5], anchors=3, **kwargs):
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
        
    descriptor = np.concatenate(hists)
    return descriptor

