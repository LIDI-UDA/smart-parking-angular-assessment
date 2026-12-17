from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

import numpy as np
from shapely.geometry import Point, Polygon
from ultralytics import YOLO

if TYPE_CHECKING:
    try:
        from .associator import PlatePlazaModel, PlazaIndex
    except ImportError:
        from associator import PlatePlazaModel, PlazaIndex


logger = logging.getLogger(__name__)

COCO_VEH_CLASSES: set[int] = {2, 3, 5, 7}
VEH_DUP_IOU: float = 0.65
VEH_DUP_CENTER_DIST: float = 45.0
PLATE_DUP_IOU: float = 0.50
PLATE_DUP_CENTER_DIST: float = 25.0


def _bbox_iou(a: dict, b: dict) -> float:
    ax1, ay1, ax2, ay2 = float(a["x1"]), float(a["y1"]), float(a["x2"]), float(a["y2"])
    bx1, by1, bx2, by2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return inter_area / union


def _center_distance(a: dict, b: dict) -> float:
    return float(np.hypot(float(a["cx"]) - float(b["cx"]), float(a["cy"]) - float(b["cy"])))


def _dedupe_overlapping_detections(
    detections: list[dict],
    *,
    iou_threshold: float,
    center_threshold: float,
) -> list[dict]:
    if len(detections) < 2:
        return detections

    ranked = list(enumerate(detections))
    ranked.sort(key=lambda item: float(item[1].get("conf", 0.0)), reverse=True)

    kept: list[tuple[int, dict]] = []
    for idx, det in ranked:
        is_duplicate = False
        for _, prev in kept:
            iou = _bbox_iou(det, prev)
            if iou >= iou_threshold or (
                iou > 0.10 and _center_distance(det, prev) <= center_threshold
            ):
                is_duplicate = True
                break
        if not is_duplicate:
            kept.append((idx, det))

    kept.sort(key=lambda item: item[0])
    filtered = [det for _, det in kept]
    if len(filtered) != len(detections):
        logger.debug(
            "Deduplicacion geometrica: %d -> %d detecciones",
            len(detections),
            len(filtered),
        )
    return filtered


def detect_vehicles(
    img: np.ndarray,
    model: YOLO,
    conf: float,
    iou: float,
    device: int | str,
    plaza_index: PlazaIndex,
    roi_poly: Optional[Polygon],
) -> list[dict]:
    """Detects vehicles. plaza_id comes from the centroid inside the hull."""
    res = model.predict(source=img, conf=conf, iou=iou, device=device, verbose=False)[0]
    vehicles: list[dict] = []
    if res.boxes is None or len(res.boxes) == 0:
        return vehicles
    for b in res.boxes:
        cls_id = int(b.cls[0].item()) if b.cls is not None else -1
        score = float(b.conf[0].item()) if b.conf is not None else 0.0
        if cls_id not in COCO_VEH_CLASSES:
            continue
        x1, y1, x2, y2 = b.xyxy[0].tolist()
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        pt = Point(cx, cy)
        if roi_poly is not None and not roi_poly.covers(pt):
            continue
        plaza_id, inside = plaza_index.best_plaza(pt)
        vehicles.append(
            {
                "cls_id": cls_id,
                "cx": cx,
                "cy": cy,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "conf": score,
                "plaza_id": plaza_id,
                "inside": inside,
                "cat": None,
                "theta": None,
                "theta_n": None,
                "plate": None,
            }
        )
    return _dedupe_overlapping_detections(
        vehicles,
        iou_threshold=VEH_DUP_IOU,
        center_threshold=VEH_DUP_CENTER_DIST,
    )


def detect_plates(
    img: np.ndarray,
    model: YOLO,
    imgsz: int,
    conf: float,
    device: int | str,
    plaza_index: PlazaIndex,
    plate_plaza_model: Optional[PlatePlazaModel],
) -> list[dict]:
    """
    Detects plates.

    Slot priority for the plate:
      1. Historical plate -> slot model (x_window + Mahalanobis offset)
      2. Legacy fallback by hull X range, only if the model does not exist
    """
    res = model.predict(source=img, imgsz=imgsz, conf=conf, device=device, verbose=False)[0]
    plates: list[dict] = []
    if res.boxes is None or len(res.boxes) == 0:
        return plates
    for (x1, y1, x2, y2), sc in zip(
        res.boxes.xyxy.cpu().numpy(),
        res.boxes.conf.cpu().numpy(),
    ):
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        plaza_id_pred, plaza_score = (None, None)
        if plate_plaza_model is not None:
            plaza_id_pred, plaza_score = plate_plaza_model.predict(float(cx), float(cy))
        if plaza_id_pred is None and plate_plaza_model is None:
            plaza_id_pred = plaza_index.assign_plaza_by_x_range(cx)
        plates.append(
            {
                "cx": float(cx),
                "cy": float(cy),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "conf": float(sc),
                "plaza_id_pred": plaza_id_pred,
                "plaza_score": plaza_score,
                "used": False,
            }
        )
    return _dedupe_overlapping_detections(
        plates,
        iou_threshold=PLATE_DUP_IOU,
        center_threshold=PLATE_DUP_CENTER_DIST,
    )
