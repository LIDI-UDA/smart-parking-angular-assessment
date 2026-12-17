#loader.py
from __future__ import annotations

import json
import logging
import pickle
import struct
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from shapely.geometry import Polygon
from ultralytics import YOLO

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import MODELS_DIR

try:
    from .associator import PlatePlazaModel
except ImportError:
    from associator import PlatePlazaModel


logger = logging.getLogger(__name__)

VEH_MODEL_PATH = MODELS_DIR / "yolo12l.pt"
PLATE_MODEL_PATH = MODELS_DIR / "license-plate-finetune-v1l.pt"
PLATE_MODEL_MIN_ROWS: int = 20
PLATE_X_MARGIN: float = 60.0
PLATE_MAHA_MAX: float = 15.0


def _parse_wkb_polygon_coords(wkb_bytes: bytes) -> np.ndarray:
    b = wkb_bytes
    idx = 0
    byte_order = b[idx]
    idx += 1
    endian = "<" if byte_order == 1 else ">"
    geom_type = struct.unpack_from(endian + "I", b, idx)[0]
    idx += 4
    if geom_type != 3:
        raise ValueError(f"WKB is not a Polygon (type={geom_type})")
    idx += 4
    num_pts = struct.unpack_from(endian + "I", b, idx)[0]
    idx += 4
    pts = []
    for _ in range(num_pts):
        x = struct.unpack_from(endian + "d", b, idx)[0]
        idx += 8
        y = struct.unpack_from(endian + "d", b, idx)[0]
        idx += 8
        pts.append((x, y))
    return np.array(pts[:-1], dtype=np.float64)


def _require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"[{label}] Not found: {path}")


def _load_pkl_with_stub(pkl_path: Path) -> dict:
    """Loads the PKL using minimal stubs to extract the WKB bytes."""
    from types import ModuleType

    class _WKBHolder:
        def __init__(self, data: bytes) -> None:
            self.wkb = data

    saved = {k: sys.modules[k] for k in list(sys.modules) if k.startswith("shapely")}
    for name in ["shapely.io", "shapely.wkb"]:
        stub = ModuleType(name)
        stub.from_wkb = _WKBHolder  # type: ignore[attr-defined]
        stub.loads = _WKBHolder  # type: ignore[attr-defined]
        sys.modules[name] = stub
    try:
        with open(pkl_path, "rb") as f:
            raw = pickle.load(f)
    finally:
        for name in ["shapely.io", "shapely.wkb"]:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                sys.modules.pop(name, None)

    result = {}
    for plaza_id, v in raw.items():
        poly_obj = v["polygon"]
        raw_obj = v["raw_polygon"]
        poly_coords = (
            np.array(poly_obj.exterior.coords[:-1], dtype=np.float64)
            if isinstance(poly_obj, Polygon)
            else _parse_wkb_polygon_coords(poly_obj.wkb)
        )
        raw_coords = (
            np.array(raw_obj.exterior.coords[:-1], dtype=np.float64)
            if isinstance(raw_obj, Polygon)
            else _parse_wkb_polygon_coords(raw_obj.wkb)
        )
        poly = Polygon(poly_coords)
        if not poly.is_valid:
            poly = poly.buffer(0)
        result[int(plaza_id)] = {
            "polygon": poly,
            "raw_coords": raw_coords,
            "centroid": v["centroid"],
            "buffer_px": float(v["buffer_px"]),
        }
        if "v_pca_plates" in v:
            result[int(plaza_id)]["v_pca_plates"] = np.array(
                v["v_pca_plates"],
                dtype=np.float64,
            )
    return result


def load_mad(csv_path: Path, preferred_tipo: str = "placa") -> dict[int, dict]:
    """
    Loads the MAD thresholds per slot.

    If the CSV has several rows per slot (for example `placa` and `vehiculo`),
    `preferred_tipo` is given priority because real-time classification uses
    the plate angle against the PCA vector of the slot.
    """
    _require_file(csv_path, "MAD CSV")
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    if "tipo" in df.columns:
        df["tipo"] = df["tipo"].fillna("_all").astype(str).str.strip().str.lower()
        preferred_tipo = preferred_tipo.strip().lower()
        selected_rows: list[pd.Series] = []

        for plaza_id, group in df.groupby("plaza_id", sort=True):
            preferred = group[group["tipo"] == preferred_tipo]
            if not preferred.empty:
                row = preferred.iloc[0]
            else:
                fallback = group[group["tipo"].isin({"_all", "all"})]
                row = fallback.iloc[0] if not fallback.empty else group.iloc[0]

            selected_rows.append(row)

            if len(group) > 1:
                available = ", ".join(sorted(group["tipo"].unique()))
                logger.info(
                    "MAD slot %s: using type=%s (available: %s)",
                    int(plaza_id),
                    row["tipo"],
                    available,
                )

        df = pd.DataFrame(selected_rows)

    return {
        int(r["plaza_id"]): {
            "T1": float(r["T1"]),
            "T2": float(r["T2"]),
            "mediana": float(r["mediana"]),
            "sigma_r": float(r["sigma_r"]),
            "tipo": str(r["tipo"]) if "tipo" in df.columns else "_all",
        }
        for _, r in df.iterrows()
    }


def compute_pca_vector(coords: np.ndarray) -> np.ndarray:
    """
    Principal PCA vector of the slot polygon.

    Convention: Y >= 0 (points towards the plate area, which is always
    BELOW the vehicle hull in image coordinates).

    FIX: X >= 0 was used before, which caused ambiguity in slots where the
    correct vector has a negative X. Forcing X >= 0 inverted the vector ->
    wrong angles (~34 degrees instead of ~146 degrees) that normalize_theta
    cannot correct if the MAD thresholds were computed with the other direction.
    """
    centered = coords - coords.mean(axis=0)
    _, vecs = np.linalg.eigh(np.cov(centered.T))
    v = vecs[:, -1].astype(np.float64)
    return -v if v[1] < 0 else v


def normalize_stored_pca_vector(v: np.ndarray) -> np.ndarray:
    vec = np.array(v, dtype=np.float64)
    norm = np.linalg.norm(vec)
    if norm > 1e-8:
        vec = vec / norm
    return -vec if vec[1] < 0 else vec


def load_plate_plaza_model(
    veh_csv_path: Path,
    plate_csv_path: Path,
    *,
    min_rows: int = PLATE_MODEL_MIN_ROWS,
    x_margin: float = PLATE_X_MARGIN,
    maha_threshold: float = PLATE_MAHA_MAX,
) -> Optional[PlatePlazaModel]:
    if not veh_csv_path.exists() or not plate_csv_path.exists():
        logger.warning(
            "Historical plate->slot model not available. "
            "The legacy fallback by hull X range will be used."
        )
        return None

    veh_df = pd.read_csv(veh_csv_path)
    plate_df = pd.read_csv(plate_csv_path)

    veh_df.columns = veh_df.columns.str.strip()
    plate_df.columns = plate_df.columns.str.strip()

    if not {"plaza_id", "x_cen", "y_cen"} <= set(veh_df.columns):
        logger.warning("Vehicle CSV without the expected columns. The historical model is skipped.")
        return None
    if not {"plaza_id", "x_platecen", "y_platecen"} <= set(plate_df.columns):
        logger.warning("Plate CSV without the expected columns. The historical model is skipped.")
        return None

    veh_df = veh_df[veh_df["plaza_id"].notna()].copy()
    plate_df = plate_df[plate_df["plaza_id"].notna()].copy()
    veh_df["plaza_id"] = veh_df["plaza_id"].astype(int)
    plate_df["plaza_id"] = plate_df["plaza_id"].astype(int)

    veh_df = veh_df[veh_df["plaza_id"] >= 0]
    plate_df = plate_df[plate_df["plaza_id"] >= 0]

    plaza_center_mean: dict[int, np.ndarray] = {}
    for pid, sub in veh_df.groupby("plaza_id"):
        plaza_center_mean[int(pid)] = sub[["x_cen", "y_cen"]].to_numpy(
            dtype=np.float64
        ).mean(axis=0)

    offset_model: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    x_window: dict[int, tuple[float, float]] = {}

    for pid, sub in plate_df.groupby("plaza_id"):
        pid = int(pid)
        if pid not in plaza_center_mean or len(sub) < min_rows:
            continue

        plate_pts = sub[["x_platecen", "y_platecen"]].to_numpy(dtype=np.float64)
        offsets = plate_pts - plaza_center_mean[pid]
        mean = offsets.mean(axis=0)
        cov = np.cov((offsets - mean).T) + np.eye(2, dtype=np.float64) * 1e-3
        inv_cov = np.linalg.pinv(cov)

        offset_model[pid] = (mean, inv_cov)
        xs = plate_pts[:, 0]
        x_window[pid] = (float(xs.min() - x_margin), float(xs.max() + x_margin))

    if not offset_model or not x_window:
        logger.warning("Could not train the historical plate->slot model.")
        return None

    logger.info(
        "Historical plate->slot model loaded: %d slots (%s)",
        len(offset_model),
        sorted(offset_model.keys()),
    )
    return PlatePlazaModel(
        plaza_center_mean=plaza_center_mean,
        offset_model=offset_model,
        x_window=x_window,
        maha_threshold=maha_threshold,
    )


def load_hulls(
    pkl_path: Path,
) -> tuple[
    dict[int, Polygon],
    dict[int, np.ndarray],
    dict[int, list],
    dict[int, np.ndarray],
]:
    _require_file(pkl_path, "Hulls PKL")
    data = _load_pkl_with_stub(pkl_path)

    hull_polys: dict[int, Polygon] = {}
    v_by_plaza: dict[int, np.ndarray] = {}
    hull_pts: dict[int, list] = {}
    centroid_by_plaza: dict[int, np.ndarray] = {}

    for pid, v in data.items():
        poly = v["polygon"]
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            logger.warning("Slot %s: empty polygon, skipped.", pid)
            continue
        hull_polys[pid] = poly
        stored_v = v.get("v_pca_plates")
        if stored_v is not None:
            vec = np.array(stored_v, dtype=np.float64)
            if vec.shape == (2,) and np.linalg.norm(vec) > 1e-8:
                v_by_plaza[pid] = normalize_stored_pca_vector(vec)
                logger.info("Slot %s: using v_pca_plates from the PKL", pid)
            else:
                v_by_plaza[pid] = compute_pca_vector(v["raw_coords"])
                logger.warning("Slot %s: invalid v_pca_plates, using hull PCA", pid)
        else:
            v_by_plaza[pid] = compute_pca_vector(v["raw_coords"])
            logger.warning("Slot %s: v_pca_plates not found, using hull PCA", pid)
        hull_pts[pid] = [(int(x), int(y)) for x, y in poly.exterior.coords]
        centroid_by_plaza[pid] = np.array(v["centroid"], dtype=np.float64)

    logger.info("Slots loaded: %s", sorted(hull_polys.keys()))
    for pid, poly in sorted(hull_polys.items()):
        xmin, ymin, xmax, ymax = poly.bounds
        logger.debug(
            "  Slot %s: X=[%.0f..%.0f]  Y=[%.0f..%.0f]",
            pid,
            xmin,
            xmax,
            ymin,
            ymax,
        )

    return hull_polys, v_by_plaza, hull_pts, centroid_by_plaza


def load_roi(json_path: Path, img_w: int, img_h: int) -> Optional[Polygon]:
    if not json_path.exists():
        logger.warning(
            "ROI JSON not found (%s). ROI filter disabled.",
            json_path.name,
        )
        return None
    with open(json_path) as f:
        pts = json.load(f)
    roi = Polygon([(p["x"] * img_w, p["y"] * img_h) for p in pts])
    if not roi.is_valid:
        roi = roi.buffer(0)
    logger.info("ROI loaded: %d vertices", len(pts))
    return roi


def load_models(veh_path: Path, plate_path: Path) -> tuple[YOLO, YOLO]:
    _require_file(veh_path, "Vehicle model")
    _require_file(plate_path, "Modelo placas")
    logger.info("Loading vehicle model: %s", veh_path.name)
    logger.info("Loading plate model:    %s", plate_path.name)
    return YOLO(str(veh_path)), YOLO(str(plate_path))
