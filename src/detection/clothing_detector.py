"""Clothing item detection and cropping from outfit photographs.

Detection pipeline (priority order):
1. YOLOv8 Pose (yolov8n-pose.pt) → 17-keypoint skeleton → anatomical garment crops
2. YOLOv8/v5 object detection (yolov5s.pt) → person bbox → proportional split
3. OpenCV HOG/Canny fallback → full-frame proportional split

Using pose keypoints gives far more accurate upper/lower/footwear region boundaries
than fixed-proportion splits.
"""

from pathlib import Path
from typing import Any

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# YOLO Pose model for anatomical garment region extraction
# ---------------------------------------------------------------------------

# COCO keypoint indices
_KP_NOSE = 0
_KP_LEFT_SHOULDER = 5
_KP_RIGHT_SHOULDER = 6
_KP_LEFT_HIP = 11
_KP_RIGHT_HIP = 12
_KP_LEFT_KNEE = 13
_KP_RIGHT_KNEE = 14
_KP_LEFT_ANKLE = 15
_KP_RIGHT_ANKLE = 16


def _anatomical_regions_from_keypoints(
    kp_xy: np.ndarray,       # shape (17, 2) — pixel coords
    img_h: int,
    img_w: int,
    person_x1: int,
    person_y1: int,
    person_x2: int,
    person_y2: int,
    conf: float,
) -> list[dict[str, Any]]:
    """Derive Upper / Lower / Footwear bounding boxes from pose keypoints."""

    def _kp(idx: int) -> tuple[float, float] | None:
        x, y = float(kp_xy[idx][0]), float(kp_xy[idx][1])
        return (x, y) if x > 0 and y > 0 else None

    ls, rs = _kp(_KP_LEFT_SHOULDER), _kp(_KP_RIGHT_SHOULDER)
    lh, rh = _kp(_KP_LEFT_HIP), _kp(_KP_RIGHT_HIP)
    la, ra = _kp(_KP_LEFT_ANKLE), _kp(_KP_RIGHT_ANKLE)
    lk, rk = _kp(_KP_LEFT_KNEE), _kp(_KP_RIGHT_KNEE)

    # We need at least shoulders or hips to do anything useful
    if ls is None and rs is None:
        return []  # fall back to proportional

    # ── Shoulder y (top of torso) ──
    shoulder_ys = [p[1] for p in [ls, rs] if p]
    shoulder_y = min(shoulder_ys) - 20   # a little above shoulder for collar

    # ── Hip y (bottom of upper garment / top of lower garment) ──
    hip_ys = [p[1] for p in [lh, rh] if p]
    if hip_ys:
        hip_y = max(hip_ys) + 10
    else:
        # Fallback: shoulder to 55% of person height
        hip_y = person_y1 + int(0.55 * (person_y2 - person_y1))

    # ── Ankle y (bottom of trouser / top of footwear) ──
    ankle_ys = [p[1] for p in [la, ra] if p]
    if ankle_ys:
        ankle_y = min(ankle_ys) - 5
    else:
        # Fallback: 85% of person height
        ankle_y = person_y1 + int(0.85 * (person_y2 - person_y1))

    # ── x bounds: use person bbox ──
    x1_pad = max(0, person_x1 - 5)
    x2_pad = min(img_w, person_x2 + 5)

    # Clamp all y coordinates
    shoulder_y = max(person_y1, int(shoulder_y))
    hip_y = min(person_y2, int(hip_y))
    ankle_y = min(person_y2, int(ankle_y))

    regions = []

    # Upper garment: shoulder → hip
    if hip_y - shoulder_y > 20:
        regions.append({
            "bbox": (x1_pad, shoulder_y, x2_pad, hip_y),
            "label": "Upper Garment",
            "confidence": conf,
        })

    # Lower garment: hip → ankle
    if ankle_y > hip_y and ankle_y - hip_y > 20:
        regions.append({
            "bbox": (x1_pad, hip_y, x2_pad, ankle_y),
            "label": "Lower Garment",
            "confidence": conf,
        })

    # Footwear: ankle → bottom of person
    if person_y2 - ankle_y > 10:
        foot_x_margin = int(0.08 * (x2_pad - x1_pad))
        regions.append({
            "bbox": (x1_pad + foot_x_margin, ankle_y, x2_pad - foot_x_margin, person_y2),
            "label": "Footwear",
            "confidence": conf,
        })

    return regions


def _detect_with_pose(image_bgr: np.ndarray, pose_weights: Path) -> list[dict[str, Any]]:
    """Run YOLOv8 Pose and extract anatomical garment regions from keypoints."""
    from ultralytics import YOLO  # type: ignore

    model = YOLO(str(pose_weights))
    results = model.predict(image_bgr, verbose=False)
    if not results:
        return []

    result = results[0]
    h, w = image_bgr.shape[:2]
    detections: list[dict[str, Any]] = []

    # --- Person regions via pose keypoints ---
    if result.keypoints is not None and result.boxes is not None:
        boxes = result.boxes
        kps_data = result.keypoints.xy  # (N, 17, 2)

        # Pick the largest-area person detection
        best_person_idx = None
        best_area = -1
        for i, box in enumerate(boxes):
            if int(box.cls[0]) == 0:  # class 0 = person in COCO
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                area = (x2 - x1) * (y2 - y1)
                if area > best_area:
                    best_area = area
                    best_person_idx = i
                    best_box = (x1, y1, x2, y2)
                    best_conf = float(box.conf[0])

        if best_person_idx is not None and best_area > 0:
            kp_xy = kps_data[best_person_idx].cpu().numpy() if hasattr(kps_data[best_person_idx], "cpu") else np.array(kps_data[best_person_idx])
            px1, py1, px2, py2 = best_box
            regions = _anatomical_regions_from_keypoints(
                kp_xy, h, w, px1, py1, px2, py2, best_conf
            )
            if regions:
                detections.extend(regions)
            else:
                # Pose keypoints insufficient → proportional fallback
                detections.extend(_proportional_split(px1, py1, px2, py2, best_conf))

    # --- Non-person accessories from pose model (if any boxes) ---
    accessory_labels = {"backpack", "handbag", "suitcase", "tie", "umbrella"}
    if result.boxes is not None:
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls[0])
            lbl = str(names.get(cls_id, "item")).lower()
            if lbl in accessory_labels and float(box.conf[0]) >= 0.30:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "label": lbl,
                    "confidence": float(box.conf[0]),
                })

    return detections


def _detect_with_yolo(image_bgr: np.ndarray, weights_path: Path) -> list[dict[str, Any]]:
    """Run Ultralytics YOLO (object-detection) inference for person + accessories."""
    from ultralytics import YOLO  # type: ignore

    model = YOLO(str(weights_path))
    results = model.predict(image_bgr, verbose=False)
    detections: list[dict[str, Any]] = []
    if not results:
        return detections

    names = results[0].names
    raw_boxes: list[dict[str, Any]] = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        label = str(names.get(cls_id, "item"))
        raw_boxes.append({"bbox": (x1, y1, x2, y2), "label": label, "confidence": conf})

    accessory_labels = {"backpack", "handbag", "suitcase", "tie", "umbrella"}
    person_boxes = [b for b in raw_boxes if b["label"].lower() == "person"]
    other_boxes = [
        b for b in raw_boxes
        if b["label"].lower() != "person"
        and (b["label"].lower() in accessory_labels or b["confidence"] >= 0.35)
    ]

    detections.extend(other_boxes)
    if person_boxes:
        best_person = max(person_boxes, key=lambda b: (b["bbox"][2] - b["bbox"][0]) * (b["bbox"][3] - b["bbox"][1]))
        px1, py1, px2, py2 = best_person["bbox"]
        detections.extend(_proportional_split(px1, py1, px2, py2, best_person["confidence"]))

    return detections


def _proportional_split(
    px1: int, py1: int, px2: int, py2: int, conf: float
) -> list[dict[str, Any]]:
    """Split a person bounding box proportionally into Upper/Lower/Footwear regions."""
    pw, ph = px2 - px1, py2 - py1
    if ph < pw * 1.1:
        # Short/wide detection → treat as single garment
        return [{"bbox": (px1, py1, px2, py2), "label": "Upper Garment", "confidence": conf}]
    return [
        {"bbox": (px1, py1 + int(0.14 * ph), px2, py1 + int(0.52 * ph)), "label": "Upper Garment", "confidence": conf},
        {"bbox": (px1, py1 + int(0.48 * ph), px2, py1 + int(0.86 * ph)), "label": "Lower Garment", "confidence": conf},
        {"bbox": (px1 + int(0.08 * pw), py1 + int(0.82 * ph), px2 - int(0.08 * pw), py2), "label": "Footwear", "confidence": conf},
    ]


def _detect_person_box_opencv(image_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """Locate the main person/outfit bounding box via OpenCV HOG or foreground mask."""
    h, w = image_bgr.shape[:2]
    if hasattr(cv2, "HOGDescriptor"):
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        scale = min(1.0, 640.0 / max(h, w))
        resized = cv2.resize(image_bgr, (int(w * scale), int(h * scale)))
        rects, _ = hog.detectMultiScale(resized, winStride=(8, 8), padding=(8, 8), scale=1.05)
        if len(rects) > 0:
            x, y, rw, rh = max(rects, key=lambda r: r[2] * r[3])
            return (max(0, int(x / scale)), max(0, int(y / scale)), min(w, int((x + rw) / scale)), min(h, int((y + rh) / scale)))

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 40, 120)
    pts = cv2.findNonZero(edges)
    if pts is not None and len(pts) > 50:
        x, y, bw, bh = cv2.boundingRect(pts)
        if bw > w * 0.15 and bh > h * 0.2:
            return (x, y, x + bw, y + bh)

    return (int(w * 0.1), int(h * 0.05), int(w * 0.9), int(h * 0.95))


def detect_and_crop(
    image_path: Path,
    output_dir: Path,
    yolo_weights: Path | None = None,
    pose_weights: Path | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Detect clothing items, save cropped images + annotated preview, and return metadata."""
    output_dir.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    raw_detections: list[dict[str, Any]] = []
    detector_used = "OpenCV Region Detector"

    # Priority 1: Pose model for anatomically correct crops
    if pose_weights and pose_weights.is_file():
        try:
            raw_detections = _detect_with_pose(image_bgr, pose_weights)
            if raw_detections:
                detector_used = "YOLO Pose"
        except Exception as e:
            print(f"[Pose detection failed: {e}] falling back to object detection")
            raw_detections = []

    # Priority 2: YOLO object detection
    if not raw_detections and yolo_weights and yolo_weights.is_file():
        try:
            raw_detections = _detect_with_yolo(image_bgr, yolo_weights)
            if raw_detections:
                detector_used = "YOLO"
        except Exception as e:
            print(f"[YOLO detection failed: {e}] falling back to OpenCV")
            raw_detections = []

    # Priority 3: OpenCV fallback
    if not raw_detections:
        px1, py1, px2, py2 = _detect_person_box_opencv(image_bgr)
        raw_detections = _proportional_split(px1, py1, px2, py2, conf=0.80)
        if not raw_detections:
            raw_detections = [{"bbox": (px1, py1, px2, py2), "label": "Main Garment", "confidence": 0.75}]

    annotated = image_bgr.copy()
    crops: list[dict[str, Any]] = []
    h, w = image_bgr.shape[:2]

    COLORS = [(34, 139, 34), (210, 105, 30), (180, 60, 120), (60, 120, 220), (220, 190, 30)]

    for idx, det in enumerate(raw_detections, start=1):
        x1, y1, x2, y2 = det["bbox"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        crop_bgr = image_bgr[y1:y2, x1:x2]
        crop_path = output_dir / f"item_{idx}_{det['label'].lower().replace(' ', '_')}.png"
        cv2.imwrite(str(crop_path), crop_bgr)

        color = COLORS[(idx - 1) % len(COLORS)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            annotated,
            f"#{idx} {det['label']}",
            (x1 + 4, max(24, y1 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )

        crops.append({
            "item_id": idx,
            "crop_path": crop_path,
            "region_label": det["label"],
            "confidence": round(det["confidence"], 2),
            "bbox": (x1, y1, x2, y2),
            "detector": detector_used,
        })

    annotated_path = output_dir / "annotated_outfit.png"
    cv2.imwrite(str(annotated_path), annotated)
    return crops, annotated_path
