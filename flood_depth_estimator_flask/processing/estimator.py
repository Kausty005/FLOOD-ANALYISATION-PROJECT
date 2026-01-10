# processing/estimator.py
import numpy as np

def _safe_sample_median(arr, cx, cy, w=7, h=7):
    H, W = arr.shape[:2]
    x1 = max(0, int(cx - w//2))
    x2 = min(W, int(cx + w//2) + 1)
    y1 = max(0, int(cy - h//2))
    y2 = min(H, int(cy + h//2) + 1)
    patch = arr[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    return float(np.median(patch))

def _find_waterline_y_in_bbox(water_mask, x1, y1, x2, y2, scan_step=1):
    """
    Scan from bottom of bbox upwards to find the first row with sufficient water pixels.
    Returns the y coordinate of the waterline (row index) or None.
    """
    H, W = water_mask.shape[:2]
    x1 = max(0, min(W-1, int(x1)))
    x2 = max(0, min(W-1, int(x2)))
    y1 = max(0, min(H-1, int(y1)))
    y2 = max(0, min(H-1, int(y2)))
    if x2 <= x1 or y2 <= y1:
        return None

    # threshold of fraction of water pixels in the row to consider it "waterline"
    row_threshold_frac = 0.25
    for y in range(y2, y1, -scan_step):  # bottom -> up
        row = water_mask[y, x1:x2]
        if row.size == 0:
            continue
        frac = float(np.count_nonzero(row)) / float(row.size)
        if frac >= row_threshold_frac:
            return y
    return None

def estimate_scale_from_person(depth_rel, person_bbox,
                               water_mask=None,
                               top_frac=0.12,
                               bottom_frac=0.02,
                               person_real_height_feet=5.5,
                               min_delta=0.045,
                               min_scale=0.5,
                               max_scale=8.0,
                               sample_w=9,
                               sample_h=9):
    """
    Robustly estimate feet-per-depth-unit scale using a person bounding box and optional water_mask.

    - depth_rel: HxW numpy array normalized roughly 0..1 (MiDaS output)
    - person_bbox: [x1,y1,x2,y2] in pixel coordinates (ints/floats)
    - water_mask: optional boolean mask (True where water) same HxW
    - top_frac: fraction from top of bbox downwards where to sample (avoid hair)
    - bottom_frac: fallback fraction from bottom upwards if waterline not found
    - Returns: (scale, top_point, bottom_point, reliability, debug) where debug is a dict
    """

    debug = {}
    if depth_rel is None:
        debug['reason'] = 'no_depth'
        return None, None, None, 0.0, debug

    x1, y1, x2, y2 = [int(v) for v in person_bbox]
    H, W = depth_rel.shape[:2]
    # clamp bbox
    x1 = max(0, min(W-1, x1))
    x2 = max(0, min(W-1, x2))
    y1 = max(0, min(H-1, y1))
    y2 = max(0, min(H-1, y2))
    if x2 <= x1 or y2 <= y1:
        debug['reason'] = 'invalid_bbox'
        return None, (x1, y1), (x2, y2), 0.0, debug

    cx = int((x1 + x2) / 2)

    # choose top sample point (upper chest / shoulder area)
    top_y = int(y1 + (y2 - y1) * top_frac)

    # choose bottom sample:
    bottom_y = None
    if water_mask is not None:
        # try to find waterline row inside the bbox (scan bottom->up)
        waterline_y = _find_waterline_y_in_bbox(water_mask, x1, y1, x2, y2, scan_step=1)
        if waterline_y is not None:
            # sample slightly above the waterline to avoid foam / splash (clamp)
            bottom_y = max(y1, waterline_y - 1)
            debug['waterline_y'] = int(waterline_y)
        else:
            # fallback to bottom_frac sampling if waterline not found
            bottom_y = int(y2 - (y2 - y1) * bottom_frac)
            debug['waterline_y'] = None
    else:
        bottom_y = int(y2 - (y2 - y1) * bottom_frac)
        debug['waterline_y'] = None

    # sample medians
    d_top = _safe_sample_median(depth_rel, cx, top_y, w=sample_w, h=sample_h)
    d_bottom = _safe_sample_median(depth_rel, cx, bottom_y, w=sample_w, h=sample_h)

    debug['top_sample'] = (int(cx), int(top_y))
    debug['bottom_sample'] = (int(cx), int(bottom_y))
    debug['d_top_val'] = None if d_top is None else float(d_top)
    debug['d_bottom_val'] = None if d_bottom is None else float(d_bottom)

    if d_top is None or d_bottom is None:
        debug['reason'] = 'no_samples'
        return None, (cx, top_y), (cx, bottom_y), 0.0, debug

    delta = abs(d_bottom - d_top)
    debug['delta'] = float(delta)

    # require a minimum delta (larger delta => better estimate)
    if delta < 1e-6 or delta < min_delta:
        debug['reason'] = 'delta_too_small'
        debug['delta_threshold'] = float(min_delta)
        return None, (cx, top_y), (cx, bottom_y), 0.0, debug

    raw_scale = float(person_real_height_feet) / float(delta)
    scale = max(min_scale, min(max_scale, raw_scale))

    # reliability: scaled from delta.. saturates at delta = min_delta*4
    rel = (delta - min_delta) / (min_delta * 3.0)
    rel = float(max(0.0, min(1.0, rel)))

    debug['raw_scale'] = float(raw_scale)
    debug['clamped_scale'] = float(scale)
    debug['reliability'] = float(rel)
    debug['reason'] = 'ok'

    return scale, (cx, top_y), (cx, bottom_y), float(rel), debug

def compute_water_depths(depth_rel, water_mask, scale):
    """
    Convert normalized depth to feet and mask by water_mask.
    """
    if depth_rel is None:
        return None
    depth_feet = depth_rel * float(scale)
    if water_mask is None:
        return depth_feet
    if not np.any(water_mask):
        return None
    water_mask_bool = (water_mask.astype(bool))
    water_depths = depth_feet * water_mask_bool.astype(float)
    return water_depths