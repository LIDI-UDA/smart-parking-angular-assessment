from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

import numpy as np

try:
    from .associator import _assign_plates_two_pass
except ImportError:
    from associator import _assign_plates_two_pass

if TYPE_CHECKING:
    try:
        from .associator import PlazaIndex
    except ImportError:
        from associator import PlazaIndex


logger = logging.getLogger(__name__)

NOT_ALLOWED_VEH_CLASSES: set[int] = {3}
MIN_VECTOR_NORM: float = 1e-6
CAT_BIEN = "Bien Estacionado"
CAT_MAL_POS = "Estacionamiento Irregular"
CAT_MAL_EST = "Mal Estacionado"


def normalize_theta(theta: float) -> float:
    return float(min(theta, 180.0 - theta))


def calc_axis_angle_deg(v: np.ndarray) -> Optional[float]:
    nv = np.linalg.norm(v)
    if nv < MIN_VECTOR_NORM:
        return None
    return float(np.degrees(np.arctan2(v[1], v[0])))


def calc_theta_deg(
    veh_cen: tuple[float, float],
    plate_cen: tuple[float, float],
    v: np.ndarray,
) -> Optional[float]:
    w = np.array(plate_cen, dtype=float) - np.array(veh_cen, dtype=float)
    nw, nv = np.linalg.norm(w), np.linalg.norm(v)
    if nw < MIN_VECTOR_NORM or nv < MIN_VECTOR_NORM:
        return None
    return float(
        np.degrees(np.arccos(np.clip(np.dot(w, v) / (nw * nv), -1.0, 1.0)))
    )


def classify_theta(theta: float, thr: dict) -> str:
    if theta <= thr["T1"]:
        return CAT_BIEN
    if theta <= thr["T2"]:
        return CAT_MAL_POS
    return CAT_MAL_EST


def associate_and_classify(
    plates: list[dict],
    vehicles: list[dict],
    plaza_index: PlazaIndex,
    thr_by_plaza: dict[int, dict],
    v_by_plaza: dict[int, np.ndarray],
    centroid_by_plaza: dict[int, np.ndarray],
) -> list[dict]:
    """
    Per-vehicle flow:
      1. Class not allowed (motorcycle)  -> "No permitido" (Not Allowed)
      2. Outside the hull                -> "Mal estacionado" (Improperly Parked)
      3. Two-pass assignment (right to left)
      4. No plate or no usable angle     -> "Sin placa" (No Plate)
      5. With plate -> theta -> MAD      -> Properly / Irregularly / Improperly Parked
    """
    results: list[dict] = []

    vehicles_not_allowed = [
        v for v in vehicles if int(v.get("cls_id", -1)) in NOT_ALLOWED_VEH_CLASSES
    ]
    vehicles_remaining = [
        v for v in vehicles if int(v.get("cls_id", -1)) not in NOT_ALLOWED_VEH_CLASSES
    ]
    vehicles_mal = [
        v
        for v in vehicles_remaining
        if not v.get("inside", False) or v.get("plaza_id") is None
    ]
    vehicles_ok = [
        v
        for v in vehicles_remaining
        if v.get("inside", False) and v.get("plaza_id") is not None
    ]

    for v in vehicles_not_allowed:
        v["cat"] = "No permitido"
        v["theta"] = None
        v["theta_n"] = None
        plaza_id = v.get("plaza_id")
        axis_angle_deg = None
        if plaza_id is not None:
            axis_angle_deg = calc_axis_angle_deg(
                v_by_plaza.get(int(plaza_id), np.array([1.0, 0.0]))
            )
        v["axis_angle_deg"] = axis_angle_deg
        results.append(
            {
                "px": None,
                "py": None,
                "pconf": None,
                "plaza_id": v.get("plaza_id"),
                "veh_inside": bool(v.get("inside", False)),
                "theta": None,
                "theta_n": None,
                "axis_angle_deg": axis_angle_deg,
                "cat": "No permitido",
                "vx": float(v["cx"]),
                "vy": float(v["cy"]),
                "refx": None,
                "refy": None,
            }
        )

    for v in vehicles_mal:
        v["cat"] = CAT_MAL_EST
        v["theta"] = None
        v["theta_n"] = None
        plaza_id = v.get("plaza_id")
        axis_angle_deg = None
        if plaza_id is not None:
            axis_angle_deg = calc_axis_angle_deg(
                v_by_plaza.get(int(plaza_id), np.array([1.0, 0.0]))
            )
        v["axis_angle_deg"] = axis_angle_deg
        results.append(
            {
                "px": None,
                "py": None,
                "pconf": None,
                "plaza_id": v.get("plaza_id"),
                "veh_inside": False,
                "theta": None,
                "theta_n": None,
                "axis_angle_deg": axis_angle_deg,
                "cat": CAT_MAL_EST,
                "vx": float(v["cx"]),
                "vy": float(v["cy"]),
                "refx": None,
                "refy": None,
            }
        )

    _assign_plates_two_pass(vehicles_ok, plates, plaza_index.plaza_order_rtl)

    for v in vehicles_ok:
        vx, vy = float(v["cx"]), float(v["cy"])
        plaza_id = int(v["plaza_id"])
        v_vec = v_by_plaza.get(plaza_id, np.array([1.0, 0.0]))
        ref_cen = centroid_by_plaza.get(plaza_id, np.array([vx, vy]))
        axis_angle_deg = calc_axis_angle_deg(v_vec)
        v["axis_angle_deg"] = axis_angle_deg

        entry: dict = {
            "px": None,
            "py": None,
            "pconf": None,
            "plaza_id": plaza_id,
            "veh_inside": True,
            "theta": None,
            "theta_n": None,
            "axis_angle_deg": axis_angle_deg,
            "cat": None,
            "vx": vx,
            "vy": vy,
            "refx": float(ref_cen[0]),
            "refy": float(ref_cen[1]),
        }

        thr = thr_by_plaza.get(plaza_id)
        if thr is None:
            entry["cat"] = "Sin placa"
            v["cat"] = "Sin placa"
            v["theta"] = None
            v["theta_n"] = None
            results.append(entry)
            continue

        plate = v.get("plate")
        if plate is None:
            entry["cat"] = "Sin placa"
            v["cat"] = "Sin placa"
            v["theta"] = None
            v["theta_n"] = None
            results.append(entry)
            continue

        entry["px"] = plate["cx"]
        entry["py"] = plate["cy"]
        entry["pconf"] = plate["conf"]

        theta = calc_theta_deg(
            tuple(ref_cen),
            (float(plate["cx"]), float(plate["cy"])),
            v_vec,
        )

        if theta is None:
            entry["cat"] = "Sin placa"
            v["cat"] = "Sin placa"
            v["theta"] = None
            v["theta_n"] = None
            results.append(entry)
            continue

        theta_n = normalize_theta(theta)
        cat = classify_theta(theta_n, thr)

        entry.update({"theta": theta, "theta_n": theta_n, "cat": cat})
        v["cat"] = cat
        v["theta"] = theta
        v["theta_n"] = theta_n
        results.append(entry)

        logger.debug(
            "veh(%.0f,%.0f) slot=%s ref=(%.0f,%.0f) plate(%.0f,%.0f) axis=%.1f thetaN=%.1f -> %s",
            vx,
            vy,
            plaza_id,
            ref_cen[0],
            ref_cen[1],
            plate["cx"],
            plate["cy"],
            axis_angle_deg if axis_angle_deg is not None else float("nan"),
            theta_n,
            cat,
        )

    return results
