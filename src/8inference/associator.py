from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from shapely import STRtree
from shapely.geometry import Point, Polygon


logger = logging.getLogger(__name__)


class PlazaIndex:
    """
    STRtree for vehicles (centroid inside the hull).
    assign_plaza_by_x_range() remains as a legacy fallback for plates
    when the historical plate -> slot model is not available.
    """

    def __init__(self, hull_polys: dict[int, Polygon]) -> None:
        self._ids = list(hull_polys.keys())
        self._polys = [hull_polys[pid] for pid in self._ids]
        self._tree = STRtree(self._polys)

        self._x_ranges: dict[int, tuple[float, float]] = {
            pid: (float(poly.bounds[0]), float(poly.bounds[2]))
            for pid, poly in hull_polys.items()
        }
        self._sorted_by_x = sorted(self._x_ranges.items(), key=lambda item: item[1][0])

        self.plaza_order_rtl: list[int] = [
            pid
            for pid, _ in sorted(
                self._x_ranges.items(),
                key=lambda item: item[1][0],
                reverse=True,
            )
        ]

    def best_plaza(self, pt: Point) -> tuple[Optional[int], bool]:
        """For vehicles: centroid inside the hull."""
        candidates = [
            (self._ids[i], self._polys[i].area)
            for i in self._tree.query(pt)
            if self._polys[i].covers(pt)
        ]
        if not candidates:
            return None, False
        return min(candidates, key=lambda x: x[1])[0], True

    def assign_plaza_by_x_range(self, px: float) -> Optional[int]:
        """
        For plates: slot according to the X range of the polygon.
        1. If px falls inside the X range of a slot -> that slot.
        2. If it lies in the gap -> the slot with the nearest X edge.
        """
        for pid, (xmin, xmax) in self._sorted_by_x:
            if xmin <= px <= xmax:
                return pid
        best_pid, best_dist = None, float("inf")
        for pid, (xmin, xmax) in self._x_ranges.items():
            dist = min(abs(px - xmin), abs(px - xmax))
            if dist < best_dist:
                best_dist, best_pid = dist, pid
        return best_pid


@dataclass
class PlatePlazaModel:
    """
    Lightweight plate -> slot model based on the real history.

    It uses two components:
      1. an X window per slot, learned from real plates,
      2. an offset (dx, dy) with respect to the mean vehicle centroid of that
         slot, scored with the Mahalanobis distance.
    """

    plaza_center_mean: dict[int, np.ndarray]
    offset_model: dict[int, tuple[np.ndarray, np.ndarray]]
    x_window: dict[int, tuple[float, float]]
    maha_threshold: float = 15.0

    @staticmethod
    def mahalanobis2(d: np.ndarray, mean: np.ndarray, inv_cov: np.ndarray) -> float:
        u = d - mean
        return float(u.T @ inv_cov @ u)

    def predict(self, px: float, py: float) -> tuple[Optional[int], Optional[float]]:
        point = np.array([px, py], dtype=np.float64)
        candidate_pids = [
            pid for pid, (xmin, xmax) in self.x_window.items() if xmin <= px <= xmax
        ]
        if not candidate_pids:
            return None, None

        scores: list[tuple[float, int]] = []
        for pid in candidate_pids:
            mean_off, inv_cov = self.offset_model.get(pid, (None, None))
            center = self.plaza_center_mean.get(pid)
            if mean_off is None or inv_cov is None or center is None:
                continue
            score = self.mahalanobis2(point - center, mean_off, inv_cov)
            scores.append((score, pid))

        if not scores:
            return None, None

        scores.sort(key=lambda item: item[0])
        best_score, best_pid = scores[0]
        if best_score > self.maha_threshold:
            return None, best_score
        return best_pid, best_score


def _plate_in_expanded_bbox(
    plate: dict,
    vehicle: dict,
    pad_frac: float = 0.15,
    min_pad: float = 20.0,
) -> bool:
    w = max(float(vehicle["x2"] - vehicle["x1"]), 1.0)
    h = max(float(vehicle["y2"] - vehicle["y1"]), 1.0)
    pad_x = max(min_pad, w * pad_frac)
    pad_y = max(min_pad, h * pad_frac)
    return (
        vehicle["x1"] - pad_x <= plate["cx"] <= vehicle["x2"] + pad_x
        and vehicle["y1"] - pad_y <= plate["cy"] <= vehicle["y2"] + pad_y
    )


def _assign_plates_two_pass(
    vehicles_in_plazas: list[dict],
    plates: list[dict],
    plaza_order_rtl: list[int],
) -> None:
    """
    Assigns plates to vehicles in 2 passes (modifies `vehicles_in_plazas` in place).

    PASS 1 - strict, right to left.
    PASS 2 - bbox fallback, only for vehicles without a plate.
    """
    for v in vehicles_in_plazas:
        v["plate"] = None
    for p in plates:
        p["used"] = False

    veh_by_plaza: dict[int, dict] = {}
    for v in vehicles_in_plazas:
        pid = v.get("plaza_id")
        if pid is None:
            continue
        current = veh_by_plaza.get(pid)
        if current is None or float(v.get("conf", 0.0)) > float(current.get("conf", 0.0)):
            veh_by_plaza[pid] = v

    logger.debug("  [Pass 1] strict assignment by plaza_id (RTL):")
    for pid in plaza_order_rtl:
        v = veh_by_plaza.get(pid)
        if v is None:
            continue
        candidates = [p for p in plates if not p["used"] and p["plaza_id_pred"] == pid]
        if not candidates:
            logger.debug("    slot %s: no plate (pass 1)", pid)
            continue
        best = min(
            candidates,
            key=lambda p: (
                (p["cx"] - v["cx"]) ** 2 + (p["cy"] - v["cy"]) ** 2,
                -p["conf"],
            ),
        )
        best["used"] = True
        v["plate"] = best
        logger.debug(
            "    slot %s: ✓ plate (%.0f,%.0f) conf=%.2f",
            pid,
            best["cx"],
            best["cy"],
            best["conf"],
        )

    unmatched_vehicles = [v for v in vehicles_in_plazas if v["plate"] is None]
    free_plates = [p for p in plates if not p["used"]]

    if not unmatched_vehicles or not free_plates:
        return

    logger.debug(
        "  [Pass 2] bbox fallback: %d vehicles without a plate, %d free plates",
        len(unmatched_vehicles),
        len(free_plates),
    )

    unmatched_sorted = sorted(
        unmatched_vehicles,
        key=lambda v: plaza_order_rtl.index(v["plaza_id"])
        if v["plaza_id"] in plaza_order_rtl
        else 999,
    )

    for v in unmatched_sorted:
        w = max(float(v["x2"] - v["x1"]), 1.0)
        h = max(float(v["y2"] - v["y1"]), 1.0)
        max_dist2 = (0.8 * float(np.hypot(w, h))) ** 2

        candidates = [p for p in free_plates if not p["used"] and _plate_in_expanded_bbox(p, v)]
        if not candidates:
            candidates = [
                p
                for p in free_plates
                if not p["used"]
                and (p["cx"] - v["cx"]) ** 2 + (p["cy"] - v["cy"]) ** 2 <= max_dist2
            ]
        if not candidates:
            logger.debug("    slot %s: no plate (pass 2)", v["plaza_id"])
            continue

        best = min(
            candidates,
            key=lambda p: (
                (p["cx"] - v["cx"]) ** 2 + (p["cy"] - v["cy"]) ** 2,
                -p["conf"],
            ),
        )
        best["used"] = True
        v["plate"] = best
        logger.debug(
            "    slot %s: fallback plate (%.0f,%.0f) conf=%.2f",
            v["plaza_id"],
            best["cx"],
            best["cy"],
            best["conf"],
        )
