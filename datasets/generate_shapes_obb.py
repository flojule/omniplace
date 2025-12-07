import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

# =========================
# CONFIGURATION
# =========================

IMG_SIZE = 640

TRAIN_IMAGES = 500
VAL_IMAGES = 100

# Shape classes
SHAPES = ["triangle", "rectangle", "square", "circle"]
CLASS_MAP = {name: i for i, name in enumerate(SHAPES)}

BASE_DIR = Path("datasets/obb_shapes")
IMG_TRAIN_DIR = BASE_DIR / "images" / "train"
IMG_VAL_DIR = BASE_DIR / "images" / "val"
LBL_TRAIN_DIR = BASE_DIR / "labels" / "train"
LBL_VAL_DIR = BASE_DIR / "labels" / "val"

MAX_PLACEMENT_TRIES = 50


# =========================
# UTILS
# =========================

def ensure_dirs():
    for d in [IMG_TRAIN_DIR, IMG_VAL_DIR, LBL_TRAIN_DIR, LBL_VAL_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def random_color():
    return tuple(int(x) for x in np.random.randint(0, 255, size=3))


def clip(val, lo, hi):
    return max(lo, min(hi, val))


def iou(box1, box2) -> float:
    """
    Intersection-over-Union of two axis-aligned bounding boxes.
    box = (x_min, y_min, x_max, y_max)
    """
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2

    inter_xmin = max(x1_min, x2_min)
    inter_ymin = max(y1_min, y2_min)
    inter_xmax = min(x1_max, x2_max)
    inter_ymax = min(y1_max, y2_max)

    inter_w = max(0, inter_xmax - inter_xmin)
    inter_h = max(0, inter_ymax - inter_ymin)
    inter_area = inter_w * inter_h

    area1 = max(0, x1_max - x1_min) * max(0, y1_max - y1_min)
    area2 = max(0, x2_max - x2_min) * max(0, y2_max - y2_min)

    union_area = area1 + area2 - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def no_overlap(bbox, existing_bboxes, iou_threshold=0.0) -> bool:
    """
    Returns True if 'bbox' does not overlap (IoU <= threshold) with any box in existing_bboxes.
    iou_threshold = 0.0 => disallow any intersection.
    """
    for b in existing_bboxes:
        if iou(b, bbox) > iou_threshold:
            return False
    return True


def bbox_from_points(points: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Axis-aligned bbox from an N x 2 set of points.
    """
    xs = points[:, 0]
    ys = points[:, 1]
    x_min = int(np.min(xs))
    y_min = int(np.min(ys))
    x_max = int(np.max(xs))
    y_max = int(np.max(ys))
    return x_min, y_min, x_max, y_max


def obb_from_mask_points(mask: np.ndarray):
    """
    Compute 4-point OBB polygon from a binary mask.
    Returns:
        box_points: np.ndarray of shape (4, 2), int (x, y)
    """
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None

    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    rect = cv2.minAreaRect(pts)          # ((cx, cy), (w, h), angle)
    box = cv2.boxPoints(rect).astype(int)  # 4x2 points
    return box


def obb_points_to_yolo_line(
    box_points: np.ndarray, cls_id: int, img_w: int, img_h: int
) -> str:
    """
    Convert 4x2 box_points to Ultralytics YOLO-OBB label line:
    class x1 y1 x2 y2 x3 y3 x4 y4
    with all coordinates normalized to [0,1].
    """
    assert box_points.shape == (4, 2)
    # Ensure consistent order: cv2.boxPoints already returns a quadrilateral
    # in a consistent order (but we won't enforce a specific winding here).
    norm = box_points.astype(np.float32)
    norm[:, 0] /= img_w
    norm[:, 1] /= img_h

    x1, y1 = norm[0]
    x2, y2 = norm[1]
    x3, y3 = norm[2]
    x4, y4 = norm[3]

    return (
        f"{cls_id} "
        f"{x1:.6f} {y1:.6f} "
        f"{x2:.6f} {y2:.6f} "
        f"{x3:.6f} {y3:.6f} "
        f"{x4:.6f} {y4:.6f}"
    )


# =========================
# BACKGROUND GENERATION
# =========================

def random_noisy_background() -> np.ndarray:
    """
    Generate a noisy background:
      - random base color (light or mid-tone)
      - added Gaussian noise
    """
    base_color = np.random.randint(160, 256, size=(1, 1, 3), dtype=np.uint8)
    img = np.ones((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8) * base_color

    noise_std = random.uniform(5, 25)
    noise = np.random.normal(0, noise_std, img.shape).astype(np.float32)

    noisy = img.astype(np.float32) + noise
    noisy = np.clip(noisy, 0, 255).astype(np.uint8)
    return noisy


# =========================
# SHAPE DRAWING (ROTATED)
# =========================

def draw_circle(img, mask) -> Tuple[str, Tuple[int, int, int, int], np.ndarray]:
    """
    Circle: orientation irrelevant, but we still compute 4-pt OBB from mask.
    """
    r = random.randint(20, 100)
    cx = random.randint(r, IMG_SIZE - r)
    cy = random.randint(r, IMG_SIZE - r)
    color = random_color()
    thickness = -1

    cv2.circle(img, (cx, cy), r, color, thickness)
    cv2.circle(mask, (cx, cy), r, 255, thickness)

    x_min, y_min = cx - r, cy - r
    x_max, y_max = cx + r, cy + r
    return "circle", (x_min, y_min, x_max, y_max), mask


def draw_rotated_rectangle_like(
    img, mask, w: int, h: int, cls_name: str
) -> Tuple[str, Tuple[int, int, int, int], np.ndarray]:
    """
    Draw a rotated rectangle or square:
      - w, h are the side lengths before rotation
      - random center, random angle
    """
    margin = max(w, h)
    cx = random.randint(margin, IMG_SIZE - margin)
    cy = random.randint(margin, IMG_SIZE - margin)

    # Unrotated rectangle corners
    x1, y1 = cx - w // 2, cy - h // 2
    x2, y2 = cx + w // 2, cy - h // 2
    x3, y3 = cx + w // 2, cy + h // 2
    x4, y4 = cx - w // 2, cy + h // 2
    pts = np.array([[x1, y1], [x2, y2], [x3, y3], [x4, y4]], dtype=np.float32)

    angle = random.uniform(0, 360)
    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    pts_rot = cv2.transform(pts[None, :, :], rot_mat)[0].astype(int)

    color = random_color()
    cv2.fillPoly(img, [pts_rot], color)
    cv2.fillPoly(mask, [pts_rot], 255)

    x_min, y_min, x_max, y_max = bbox_from_points(pts_rot)
    x_min = clip(x_min, 0, IMG_SIZE - 1)
    y_min = clip(y_min, 0, IMG_SIZE - 1)
    x_max = clip(x_max, 0, IMG_SIZE - 1)
    y_max = clip(y_max, 0, IMG_SIZE - 1)

    return cls_name, (x_min, y_min, x_max, y_max), mask


def draw_square(img, mask) -> Tuple[str, Tuple[int, int, int, int], np.ndarray]:
    side = random.randint(30, 120)
    return draw_rotated_rectangle_like(img, mask, side, side, "square")


def draw_rectangle(img, mask) -> Tuple[str, Tuple[int, int, int, int], np.ndarray]:
    w = random.randint(100, 160)
    h = random.randint(30, 100)
    if w == h:
        h += 10
    return draw_rotated_rectangle_like(img, mask, w, h, "rectangle")


def draw_triangle(
    img, mask
) -> Tuple[str, Tuple[int, int, int, int], np.ndarray]:
    """
    Draw an equilateral triangle in a random orientation.
    """
    size = random.randint(40, 140)
    cx = random.randint(size, IMG_SIZE - size)
    cy = random.randint(size, IMG_SIZE - size)

    h = int(np.sqrt(3) / 2 * size)

    pts = np.array(
        [
            [cx, cy - 2 * h // 3],
            [cx - size // 2, cy + h // 3],
            [cx + size // 2, cy + h // 3],
        ],
        dtype=np.float32,
    )

    angle = random.uniform(0, 360)
    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    pts_rot = cv2.transform(pts[None, :, :], rot_mat)[0].astype(int)

    color = random_color()
    cv2.fillPoly(img, [pts_rot], color)
    cv2.fillPoly(mask, [pts_rot], 255)

    x_min, y_min, x_max, y_max = bbox_from_points(pts_rot)
    x_min = clip(x_min, 0, IMG_SIZE - 1)
    y_min = clip(y_min, 0, IMG_SIZE - 1)
    x_max = clip(x_max, 0, IMG_SIZE - 1)
    y_max = clip(y_max, 0, IMG_SIZE - 1)

    return "triangle", (x_min, y_min, x_max, y_max), mask


def try_place_shape(
    img,
    existing_bboxes: List[Tuple[int, int, int, int]],
):
    """
    Try to place a random shape without axis-aligned overlap.
    Returns (class_name, bbox, shape_mask) or (None, None, None) if placement failed.
    """
    for _ in range(MAX_PLACEMENT_TRIES):
        shape_type = random.choice(SHAPES)

        img_copy = img.copy()
        shape_mask = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

        if shape_type == "circle":
            cls_name, bbox, shape_mask = draw_circle(img_copy, shape_mask)
        elif shape_type == "square":
            cls_name, bbox, shape_mask = draw_square(img_copy, shape_mask)
        elif shape_type == "rectangle":
            cls_name, bbox, shape_mask = draw_rectangle(img_copy, shape_mask)
        elif shape_type == "triangle":
            cls_name, bbox, shape_mask = draw_triangle(img_copy, shape_mask)
        else:
            continue

        if no_overlap(bbox, existing_bboxes, iou_threshold=0.0):
            img[:, :, :] = img_copy
            return cls_name, bbox, shape_mask

    return None, None, None


# =========================
# IMAGE + LABEL GENERATION
# =========================

def make_image(idx: int, split: str = "train"):
    # Noisy background
    img = random_noisy_background()

    existing_bboxes: List[Tuple[int, int, int, int]] = []
    label_lines: List[str] = []

    # 1–5 shapes per image
    n_shapes = random.randint(1, 5)

    for _ in range(n_shapes):
        cls_name, bbox, shape_mask = try_place_shape(img, existing_bboxes)
        if cls_name is None:
            break

        existing_bboxes.append(bbox)
        cls_id = CLASS_MAP[cls_name]

        # 4-point OBB from shape mask
        box_points = obb_from_mask_points(shape_mask)
        if box_points is None:
            continue

        # Convert to Ultralytics 4-point OBB format
        line = obb_points_to_yolo_line(box_points, cls_id, IMG_SIZE, IMG_SIZE)
        label_lines.append(line)

    if not label_lines:
        return

    if split == "train":
        img_dir = IMG_TRAIN_DIR
        lbl_dir = LBL_TRAIN_DIR
    else:
        img_dir = IMG_VAL_DIR
        lbl_dir = LBL_VAL_DIR

    img_path = img_dir / f"{idx:06d}.jpg"
    lbl_path = lbl_dir / f"{idx:06d}.txt"

    cv2.imwrite(str(img_path), img)
    with open(lbl_path, "w") as f:
        f.write("\n".join(label_lines))


def main():
    ensure_dirs()
    print(f"Generating {TRAIN_IMAGES} training images...")
    for i in range(TRAIN_IMAGES):
        make_image(i, split="train")

    print(f"Generating {VAL_IMAGES} validation images...")
    for i in range(VAL_IMAGES):
        make_image(i, split="val")

    print("Done.")


if __name__ == "__main__":
    main()