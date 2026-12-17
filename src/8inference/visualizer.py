#visualizer.py
from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from shapely.geometry import Polygon


CAT_COLORS: dict[str, tuple[int, int, int]] = {
    "Bien Estacionado": (0, 255, 0),
    "Normal": (0, 255, 0),
    "Estacionamiento Irregular": (255, 0, 0),
    "Mal posicionado": (255, 0, 0),
    "Mal Estacionado": (0, 0, 180),
    "No permitido": (255, 0, 255),
    "Sin placa": (120, 120, 120),
    "Circulando": (255, 200, 0),
}


def put_text_bg(
    img: np.ndarray,
    text: str,
    org: tuple[int, int],
    font_scale: float = 0.7,
    thickness: int = 2,
    text_color: tuple = (255, 255, 255),
    bg_color: tuple = (0, 0, 0),
    pad: int = 4,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    safe_text = text.replace("\u00b0", " deg")
    (w, h), baseline = cv2.getTextSize(safe_text, font, font_scale, thickness)
    x, y = org
    cv2.rectangle(
        img,
        (x - pad, y - h - pad),
        (x + w + pad, y + baseline + pad),
        bg_color,
        -1,
    )
    cv2.putText(
        img,
        safe_text,
        (x, y),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def draw_hulls(vis: np.ndarray, hull_pts: dict[int, list]) -> None:
    for pid, pts in hull_pts.items():
        for j in range(len(pts) - 1):
            cv2.line(vis, pts[j], pts[j + 1], (0, 255, 0), 2)
        cx = int(np.mean([p[0] for p in pts]))
        cy = int(np.mean([p[1] for p in pts]))
        cv2.putText(
            vis,
            str(pid),
            (cx - 5, cy),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


def draw_roi(vis: np.ndarray, roi_poly: Optional[Polygon]) -> None:
    if roi_poly is None or roi_poly.is_empty:
        return
    pts = [(int(x), int(y)) for x, y in roi_poly.exterior.coords]
    for i in range(len(pts) - 1):
        cv2.line(vis, pts[i], pts[i + 1], (255, 255, 0), 2)
    put_text_bg(
        vis,
        "ROI",
        pts[0],
        font_scale=0.6,
        thickness=2,
        text_color=(0, 0, 0),
        bg_color=(255, 255, 0),
        pad=3,
    )


def draw_vehicles(vis: np.ndarray, vehicles: list[dict]) -> None:
    for v in vehicles:
        x1, y1, x2, y2 = int(v["x1"]), int(v["y1"]), int(v["x2"]), int(v["y2"])
        cat = v.get("cat")
        color = CAT_COLORS.get(cat, (160, 160, 160)) if cat else (160, 160, 160)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cx, cy = int(v["cx"]), int(v["cy"])
        cv2.circle(vis, (cx, cy), 7, (255, 255, 255), -1)
        cv2.circle(vis, (cx, cy), 5, color, -1)
        if cat:
            theta_n = v.get("theta_n")
            if theta_n is not None:
                label = f"{cat} Desv {theta_n:.1f}"
            else:
                label = str(cat)
            put_text_bg(
                vis,
                label,
                (x1, max(y1 - 6, 14)),
                font_scale=0.65,
                thickness=2,
                text_color=(255, 255, 255),
                bg_color=color,
                pad=3,
            )


def draw_results(vis: np.ndarray, results: list[dict]) -> None:
    """Plate centroid + vehicle -> plate line for visual verification."""
    for r in results:
        if r["px"] is None or r["py"] is None:
            continue
        px, py = int(r["px"]), int(r["py"])
        cat = r.get("cat")
        color = CAT_COLORS.get(cat, (0, 255, 255)) if cat else (0, 255, 255)

        origin_x = r.get("refx", r.get("vx"))
        origin_y = r.get("refy", r.get("vy"))
        if origin_x is not None and origin_y is not None:
            cv2.line(
                vis,
                (int(origin_x), int(origin_y)),
                (px, py),
                color,
                1,
                cv2.LINE_AA,
            )
            cv2.circle(vis, (int(origin_x), int(origin_y)), 6, (255, 255, 255), -1)
            cv2.circle(vis, (int(origin_x), int(origin_y)), 4, color, -1)

        cv2.circle(vis, (px, py), 8, (255, 255, 255), -1)
        cv2.circle(vis, (px, py), 6, color, -1)
