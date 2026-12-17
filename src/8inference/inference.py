"""
inference.py
============
Pipeline for the detection and classification of plate orientation in a parking lot.

PLATE -> VEHICLE ASSIGNMENT ALGORITHM (2 passes, right to left)
===============================================================

PASS 1 - Strict assignment by plaza_id (from right to left):
  For each vehicle (sorted from highest to lowest plaza_id), look for a plate
  whose plaza_id_pred matches the slot of the vehicle exactly.
  - Right to left because the leftmost slot is the one most likely to have
    no visible plate (camera angle + distance).
  - plaza_id_pred is estimated with a historical plate -> slot model
    (X window + offset dx, dy per slot), not with the X range of the vehicle hull.
  - If several plates belong to the same slot, the one closest to the vehicle
    is chosen and, in case of a tie, the one with the highest confidence.
  - An assigned plate is marked as "used" and cannot be assigned again.

PASS 2 - Bbox fallback (only vehicles without a plate after pass 1):
  For the vehicles that remain without a plate, search among the unused plates
  using the expanded vehicle bbox + a maximum distance.
  - Avoids false negatives if a plate has no plaza_id_pred because of a low score.
  - It only acts if there are more vehicles than detected plates.

WHY RIGHT TO LEFT
=================
The slots on the right have better visibility from the camera.
If the process started on the left, a "loose" plate (without a clear
plaza_id_pred) could be assigned to the left car when it actually belongs to
the right one. Starting on the right, the cars with a clear plate take it
first, and the left car (possibly without a visible plate) is handled in
pass 2 or correctly receives "Sin placa" (No Plate).

FIX - PCA vector convention (Y >= 0)
====================================
compute_pca_vector() now uses Y >= 0 instead of X >= 0.
Plates are always BELOW the vehicle hull (larger Y in image coordinates),
so anchoring to Y >= 0 guarantees that the vector points towards the plate
area in all slots. The previous convention (X >= 0) caused the vector to be
inverted in some images, producing angles of ~34 degrees when the correct
value was ~146 degrees (or vice versa).
IMPORTANT: mad.py uses the same Y >= 0 convention so that the thresholds
T1, T2 are consistent with the real-time classification.
"""

from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
from shapely.geometry import Polygon

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
PROJECT_ROOT = SRC_ROOT.parent
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, first_existing_path, resolve_dataset_dir

if __package__:
    from .associator import (
        PlatePlazaModel,
        PlazaIndex,
    )
    from .classifier import (
        MIN_VECTOR_NORM,
        NOT_ALLOWED_VEH_CLASSES,
        associate_and_classify,
        calc_theta_deg,
        classify_theta,
        normalize_theta,
    )
    from .detector import COCO_VEH_CLASSES, detect_plates, detect_vehicles
    from .loader import (
        PLATE_MODEL_MIN_ROWS,
        PLATE_MODEL_PATH,
        PLATE_MAHA_MAX,
        PLATE_X_MARGIN,
        VEH_MODEL_PATH,
        compute_pca_vector,
        load_hulls,
        load_mad,
        load_models,
        load_plate_plaza_model,
        load_roi,
    )
    from .visualizer import (
        CAT_COLORS,
        draw_hulls,
        draw_results,
        draw_roi,
        draw_vehicles,
        put_text_bg,
    )
else:
    CURRENT_DIR = Path(__file__).resolve().parent
    if str(CURRENT_DIR) not in sys.path:
        sys.path.insert(0, str(CURRENT_DIR))

    from associator import (
        PlatePlazaModel,
        PlazaIndex,
    )
    from classifier import (
        MIN_VECTOR_NORM,
        NOT_ALLOWED_VEH_CLASSES,
        associate_and_classify,
        calc_theta_deg,
        classify_theta,
        normalize_theta,
    )
    from detector import COCO_VEH_CLASSES, detect_plates, detect_vehicles
    from loader import (
        PLATE_MODEL_MIN_ROWS,
        PLATE_MODEL_PATH,
        PLATE_MAHA_MAX,
        PLATE_X_MARGIN,
        VEH_MODEL_PATH,
        compute_pca_vector,
        load_hulls,
        load_mad,
        load_models,
        load_plate_plaza_model,
        load_roi,
    )
    from visualizer import (
        CAT_COLORS,
        draw_hulls,
        draw_results,
        draw_roi,
        draw_vehicles,
        put_text_bg,
    )


logging.basicConfig(level=logging.INFO, format="%(levelname)-8s | %(message)s")
logger = logging.getLogger(__name__)

FILENAME_DT_RE = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})")
_CEN_ROUND = 2
STATE_CSV_FIELDNAMES = [
    "nombre_imagen",
    "fecha_hora",
    "fecha",
    "hora",
    "plaza_id",
    "estado",
    "x_cen",
    "y_cen",
    "plate_x_cen",
    "plate_y_cen",
    "desv_deg",
    "veh_inside",
    "veh_conf",
    "plate_conf",
    "veh_cls_id",
    "veh_x1",
    "veh_y1",
    "veh_x2",
    "veh_y2",
]


def extract_fecha_hora_parts(img_path: Path) -> tuple[str, str, str]:
    match = FILENAME_DT_RE.search(img_path.stem)
    if match:
        dt = datetime.strptime(
            f"{match.group(1)} {match.group(2).replace('-', ':')}",
            "%Y-%m-%d %H:%M:%S",
        )
    else:
        logger.warning(
            "Could not extract the date/time from %s. The modification date will be used.",
            img_path.name,
        )
        dt = datetime.fromtimestamp(img_path.stat().st_mtime)

    fecha_hora = dt.strftime("%Y-%m-%d %H:%M:%S")
    return fecha_hora, dt.strftime("%Y-%m-%d"), dt.strftime("%H:%M:%S")


def sort_result_key(result: dict) -> tuple[int, int, float, float]:
    plaza_id = result.get("plaza_id")
    plaza_sort = int(plaza_id) if plaza_id is not None else 10**9
    vx = float(result.get("vx") or 0.0)
    vy = float(result.get("vy") or 0.0)
    return (0 if plaza_id is not None else 1, plaza_sort, vx, vy)


def build_state_rows(
    img_path: Path,
    results: list[dict],
    vehicles: list[dict],
) -> list[dict[str, object]]:
    fecha_hora, fecha, hora = extract_fecha_hora_parts(img_path)

    veh_lookup: dict[tuple[float, float], dict] = {
        (
            round(float(v["cx"]), _CEN_ROUND),
            round(float(v["cy"]), _CEN_ROUND),
        ): v
        for v in vehicles
    }

    rows: list[dict[str, object]] = []
    for result in sorted(results, key=sort_result_key):
        vx = result.get("vx")
        vy = result.get("vy")
        key = (
            round(float(vx), _CEN_ROUND) if vx is not None else None,
            round(float(vy), _CEN_ROUND) if vy is not None else None,
        )
        vehicle = veh_lookup.get(key) if key[0] is not None else None
        plaza_id = result.get("plaza_id")

        rows.append(
            {
                "nombre_imagen": img_path.name,
                "fecha_hora": fecha_hora,
                "fecha": fecha,
                "hora": hora,
                "plaza_id": int(plaza_id) if plaza_id is not None else -1,
                "estado": str(result.get("cat") or ""),
                "x_cen": round(float(vx), 2) if vx is not None else None,
                "y_cen": round(float(vy), 2) if vy is not None else None,
                "plate_x_cen": (
                    round(float(result["px"]), 2)
                    if result.get("px") is not None
                    else None
                ),
                "plate_y_cen": (
                    round(float(result["py"]), 2)
                    if result.get("py") is not None
                    else None
                ),
                "desv_deg": (
                    round(float(result["theta_n"]), 2)
                    if result.get("theta_n") is not None
                    else None
                ),
                "veh_inside": bool(result.get("veh_inside", False)),
                "veh_conf": (
                    round(float(vehicle["conf"]), 4)
                    if vehicle is not None and vehicle.get("conf") is not None
                    else None
                ),
                "plate_conf": (
                    round(float(result["pconf"]), 4)
                    if result.get("pconf") is not None
                    else None
                ),
                "veh_cls_id": (
                    int(vehicle["cls_id"])
                    if vehicle is not None and vehicle.get("cls_id") is not None
                    else None
                ),
                "veh_x1": (
                    round(float(vehicle["x1"]), 2)
                    if vehicle is not None and vehicle.get("x1") is not None
                    else None
                ),
                "veh_y1": (
                    round(float(vehicle["y1"]), 2)
                    if vehicle is not None and vehicle.get("y1") is not None
                    else None
                ),
                "veh_x2": (
                    round(float(vehicle["x2"]), 2)
                    if vehicle is not None and vehicle.get("x2") is not None
                    else None
                ),
                "veh_y2": (
                    round(float(vehicle["y2"]), 2)
                    if vehicle is not None and vehicle.get("y2") is not None
                    else None
                ),
            }
        )

    return rows


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plate orientation pipeline (CAM1)")
    p.add_argument("--dataset-dir", type=Path, default=None)
    p.add_argument("--output-csv", type=Path, default=None)
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--veh-conf", type=float, default=0.45)
    p.add_argument("--veh-iou", type=float, default=0.60)
    p.add_argument("--plate-conf", type=float, default=0.30)
    p.add_argument("--plate-imgsz", type=int, default=1088)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    paths = WorkspacePaths.from_dataset_dir(dataset_dir)
    paths.ensure_workspace_dirs()

    images_dir = paths.dataset_dir
    output_csv = (
        args.output_csv.resolve()
        if args.output_csv is not None
        else paths.test_real_time_states_csv
    )
    hulls_pkl = first_existing_path(paths.hulls_pkl_candidates, "PKL de hulls")
    mad_csv = paths.mad_csv
    roi_json = next((candidate for candidate in paths.roi_candidates if candidate.exists()), paths.roi_file)
    veh_csv_path = paths.car_clusters_with_plaza_csv
    plate_csv_path = paths.plate_plaza_csv

    thr_by_plaza = load_mad(mad_csv)
    hull_polys, v_by_plaza, hull_pts, centroid_by_plaza = load_hulls(hulls_pkl)
    plaza_index = PlazaIndex(hull_polys)
    plate_plaza_model = load_plate_plaza_model(veh_csv_path, plate_csv_path)
    veh_model, plate_model = load_models(VEH_MODEL_PATH, PLATE_MODEL_PATH)

    roi_poly: Optional[Polygon] = None

    image_paths = sorted(
        p for ext in ("*.jpg", "*.jpeg", "*.png") for p in images_dir.glob(ext)
    )
    if not image_paths:
        raise FileNotFoundError(f"No images in {images_dir}")

    logger.info("Images: %d  | STEP=%s", len(image_paths), args.step)
    logger.info("RTL assignment order: %s", plaza_index.plaza_order_rtl)
    logger.info("Teclas: cualquiera = siguiente | ESC = salir")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    logger.info("CSV estados: %s", output_csv)
    cv2.namedWindow("DEBUG", cv2.WINDOW_NORMAL)

    csv_fh = output_csv.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_fh, fieldnames=STATE_CSV_FIELDNAMES)
    writer.writeheader()
    rows_written = 0
    images_processed = 0

    for idx in range(0, len(image_paths), args.step):
        img_path = image_paths[idx]
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning("Could not read %s", img_path.name)
            continue

        img_h, img_w = img.shape[:2]
        if roi_poly is None:
            roi_poly = load_roi(roi_json, img_w, img_h)

        vis = img.copy()
        draw_roi(vis, roi_poly)
        draw_hulls(vis, hull_pts)

        logger.info("[%d/%d] %s", idx + 1, len(image_paths), img_path.name)

        vehicles = detect_vehicles(
            img,
            veh_model,
            conf=args.veh_conf,
            iou=args.veh_iou,
            device=args.device,
            plaza_index=plaza_index,
            roi_poly=roi_poly,
        )
        plates = detect_plates(
            img,
            plate_model,
            imgsz=args.plate_imgsz,
            conf=args.plate_conf,
            device=args.device,
            plaza_index=plaza_index,
            plate_plaza_model=plate_plaza_model,
        )

        logger.info("  Vehicles: %d | Plates: %d", len(vehicles), len(plates))
        for i, p in enumerate(plates, 1):
            score_txt = "None" if p["plaza_score"] is None else f"{p['plaza_score']:.2f}"
            logger.info(
                "    plate#%d conf=%.2f pos=(%.0f,%.0f) plaza_pred=%s score=%s",
                i,
                p["conf"],
                p["cx"],
                p["cy"],
                p["plaza_id_pred"],
                score_txt,
            )

        results = associate_and_classify(
            plates,
            vehicles,
            plaza_index,
            thr_by_plaza,
            v_by_plaza,
            centroid_by_plaza,
        )

        for i, r in enumerate(results, 1):
            cat = r["cat"]
            if cat == "Mal estacionado":
                logger.info(
                    "  veh#%02d (%.0f,%.0f) slot=%s -> Mal estacionado",
                    i,
                    r["vx"],
                    r["vy"],
                    r["plaza_id"],
                )
            elif cat in ("Sin placa", "No permitido"):
                logger.info(
                    "  veh#%02d (%.0f,%.0f) slot=%s -> %s",
                    i,
                    r["vx"],
                    r["vy"],
                    r["plaza_id"],
                    cat,
                )
            elif cat:
                logger.info(
                    "  veh#%02d slot=%s ref=(%.0f,%.0f) veh=(%.0f,%.0f) plate=(%.0f,%.0f) dev=%.1f deg -> %s",
                    i,
                    r["plaza_id"],
                    r["refx"] if r["refx"] is not None else float("nan"),
                    r["refy"] if r["refy"] is not None else float("nan"),
                    r["vx"],
                    r["vy"],
                    r["px"],
                    r["py"],
                    r["theta_n"],
                    cat,
                )

        state_rows = build_state_rows(img_path, results, vehicles)
        writer.writerows(state_rows)
        csv_fh.flush()
        rows_written += len(state_rows)
        images_processed += 1

        draw_vehicles(vis, vehicles)
        draw_results(vis, results)

        cv2.imshow("DEBUG", vis)
        if cv2.waitKey(0) & 0xFF == 27:
            logger.info("ESC presionado. Terminando.")
            break

    csv_fh.close()
    cv2.destroyAllWindows()
    logger.info(
        "CSV generated: %s | images processed=%d | rows=%d",
        output_csv,
        images_processed,
        rows_written,
    )
    logger.info("Fin.")


__all__ = [
    "CAT_COLORS",
    "COCO_VEH_CLASSES",
    "MIN_VECTOR_NORM",
    "NOT_ALLOWED_VEH_CLASSES",
    "PLATE_MODEL_MIN_ROWS",
    "PLATE_MODEL_PATH",
    "PLATE_MAHA_MAX",
    "PLATE_X_MARGIN",
    "PlatePlazaModel",
    "PlazaIndex",
    "PROJECT_ROOT",
    "VEH_MODEL_PATH",
    "associate_and_classify",
    "calc_theta_deg",
    "classify_theta",
    "compute_pca_vector",
    "detect_plates",
    "detect_vehicles",
    "draw_hulls",
    "draw_results",
    "draw_roi",
    "draw_vehicles",
    "load_hulls",
    "load_mad",
    "load_models",
    "load_plate_plaza_model",
    "load_roi",
    "main",
    "normalize_theta",
    "parse_args",
    "put_text_bg",
]


if __name__ == "__main__":
    main()
