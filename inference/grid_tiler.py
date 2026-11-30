"""
Direct Grid Tiler (Stage 1) for high-resolution drone captures.
Slices incoming full-resolution frames into clean 512x512 grid tiles
feeding directly into batched 4-Class ResNet-50 classification.
"""
import os
from typing import List, Tuple


def _parse_int_env(name: str, default: int, min_val: int, max_val: int = None) -> int:
    """Reads and bounds-clamps an integer environment variable."""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        val = max(min_val, int(float(str(raw).strip())))
        return min(max_val, val) if max_val is not None else val
    except (ValueError, TypeError):
        return default


def _parse_float_env(name: str, default: float, min_val: float, max_val: float) -> float:
    """Reads and bounds-clamps a float environment variable."""
    raw = os.environ.get(name)
    if raw is None or str(raw).strip() == "":
        return default
    try:
        val = float(str(raw).strip())
        return max(min_val, min(max_val, val))
    except (ValueError, TypeError):
        return default


def get_grid_tile_size() -> int:
    """Returns configured square grid tile size in pixels (default 512, min 128)."""
    return _parse_int_env("GRID_TILE_SIZE", default=512, min_val=128)


def get_grid_overlap_ratio() -> float:
    """Returns configured grid tile overlap ratio (default 0.0, clamped [0.0, 0.50])."""
    return _parse_float_env("GRID_OVERLAP_RATIO", default=0.0, min_val=0.0, max_val=0.50)


def get_grid_blb_conf_threshold() -> float:
    """Returns minimum BLB probability required to confirm a grid tile (default 0.50)."""
    return _parse_float_env("GRID_BLB_CONF_THRESHOLD", default=0.50, min_val=0.05, max_val=0.99)


def get_grid_resnet_batch_size() -> int:
    """Returns CPU-safe ResNet mini-batch size for grid tiles (default 16, clamped [1, 64])."""
    return _parse_int_env("GRID_RESNET_BATCH_SIZE", default=16, min_val=1, max_val=64)


def get_grid_max_unet_tiles() -> int:
    """Returns maximum confirmed BLB tiles passed to Stage-3 U-Net segmentation (default 20)."""
    return _parse_int_env("GRID_MAX_UNET_TILES", default=20, min_val=1)


def get_grid_unet_subdivide() -> int:
    """
    Returns how many sub-crops per side each confirmed tile is split into before the
    Stage-3 U-Net (default 2 -> 2x2 sub-crops of 256 px for a 512 px tile, clamped [1, 4]).

    The U-Net was trained on ~320 px drone slices / 384 px crops; feeding a whole 512 px
    tile resized to 384 shrinks lesions ~1.6x and the model misses them. Subdividing
    restores the training-time pixel scale.
    """
    return _parse_int_env("GRID_UNET_SUBDIVIDE", default=2, min_val=1, max_val=4)


def generate_grid_tiles(
    width: int,
    height: int,
    tile_size: int = 512,
    overlap_ratio: float = 0.0,
) -> List[Tuple[int, int, int, int]]:
    """
    Computes `(x1, y1, x2, y2)` edge-snapped grid tile bounds for an image.
    Images <= tile_size in both dimensions return 1 tile [(0, 0, width, height)].
    """
    if width <= 0 or height <= 0:
        return []
    tile_size = max(128, int(tile_size))
    overlap_ratio = max(0.0, min(0.50, float(overlap_ratio)))

    if width <= tile_size and height <= tile_size:
        return [(0, 0, width, height)]

    stride = max(64, int(round(tile_size * (1.0 - overlap_ratio))))

    def _axis_starts(total: int) -> List[int]:
        if total <= tile_size:
            return [0]
        starts: List[int] = []
        pos = 0
        while pos + tile_size < total:
            starts.append(pos)
            pos += stride
        last = max(0, total - tile_size)
        if not starts or starts[-1] != last:
            starts.append(last)
        return sorted(set(starts))

    xs = _axis_starts(width)
    ys = _axis_starts(height)
    return [
        (x, y, min(width, x + tile_size), min(height, y + tile_size))
        for y in ys
        for x in xs
    ]


def calculate_iou(box1: List[float], box2: List[float]) -> float:
    """Computes Intersection-over-Union (IoU) between two `[x1, y1, x2, y2]` boxes."""
    inter_left = max(float(box1[0]), float(box2[0]))
    inter_top = max(float(box1[1]), float(box2[1]))
    inter_right = min(float(box1[2]), float(box2[2]))
    inter_bottom = min(float(box1[3]), float(box2[3]))

    inter_w = max(0.0, inter_right - inter_left)
    inter_h = max(0.0, inter_bottom - inter_top)
    inter_area = inter_w * inter_h

    area1 = max(0.0, float(box1[2]) - float(box1[0])) * max(0.0, float(box1[3]) - float(box1[1]))
    area2 = max(0.0, float(box2[2]) - float(box2[0])) * max(0.0, float(box2[3]) - float(box2[1]))
    union = area1 + area2 - inter_area
    return inter_area / union if union > 0.0 else 0.0
