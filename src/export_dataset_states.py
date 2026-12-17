from __future__ import annotations

import argparse
import csv
import logging
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
from shapely.geometry import Polygon

# Run:
# python src\export_dataset_states.py --dataset-dir workspaces\cam2\data\capturas_CAM2


SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, first_existing_path, resolve_dataset_dir
from test_real_time import (
    PLATE_MODEL_PATH,
    VEH_MODEL_PATH,
    PlazaIndex,
    associate_and_classify,
    detect_plates,
    detect_vehicles,
    load_hulls,
    load_mad,
    load_models,
    load_plate_plaza_model,
    load_roi,
)


logging.basicConfig(level=logging.INFO, format="%(levelname)-8s | %(message)s")
logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS    = {".jpg", ".jpeg", ".png"}
DEFAULT_OUTPUT_NAME = "estado_estacionamiento_dataset.csv"
FILENAME_DT_RE      = re.compile(r"(\d{4}-\d{2}-\d{2})_(\d{2}-\d{2}-\d{2})")

# Rounding precision for the centroid -> bbox lookup key.
# It must be the same in build_csv_rows and in the lookup to avoid
# silent failures caused by floating-point differences.
_CEN_ROUND = 2


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Process the whole dataset without displaying images and export a CSV "
            "with the state and bbox of each detected vehicle."
        )
    )
    p.add_argument("--dataset-dir",  type=Path,  default=None)
    p.add_argument("--output-csv",   type=Path,  default=None)
    p.add_argument("--recursive",    action="store_true")
    p.add_argument("--limit",        type=int,   default=None)
    p.add_argument("--log-every",    type=int,   default=25)
    p.add_argument("--device",       default="0")
    p.add_argument("--veh-conf",     type=float, default=0.25)
    p.add_argument("--veh-iou",      type=float, default=0.45)
    p.add_argument("--plate-conf",   type=float, default=0.30)
    p.add_argument("--plate-imgsz",  type=int,   default=1088)
    return p.parse_args()


def list_image_paths(images_dir: Path, recursive: bool) -> list[Path]:
    if recursive:
        image_paths = [
            p for p in images_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
    else:
        image_paths = [
            p for p in images_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not image_paths:
            logger.info(
                "No images found at the top level of %s. "
                "A recursive search will be used.",
                images_dir,
            )
            image_paths = [
                p for p in images_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ]

    image_paths      = sorted(image_paths)
    timestamped_paths = [p for p in image_paths if FILENAME_DT_RE.search(p.stem)]
    if timestamped_paths:
        skipped = len(image_paths) - len(timestamped_paths)
        if skipped:
            logger.info(
                "%d images without a date_time pattern will be skipped.", skipped
            )
        return timestamped_paths
    return image_paths


def extract_fecha_hora(img_path: Path) -> str:
    match = FILENAME_DT_RE.search(img_path.stem)
    if match:
        dt = datetime.strptime(
            f"{match.group(1)} {match.group(2).replace('-', ':')}",
            "%Y-%m-%d %H:%M:%S",
        )
        return dt.isoformat(sep=" ")
    logger.warning(
        "Could not extract the date/time from %s. The modification date will be used.",
        img_path.name,
    )
    dt = datetime.fromtimestamp(img_path.stat().st_mtime)
    return dt.isoformat(sep=" ", timespec="seconds")


def normalize_estado(raw_estado: str | None) -> str:
    """
    Collapses the internal model categories into 3 evaluable classes
    plus 2 special cases that are excluded from the main analysis.

    Evaluable classes:
      - Excelente       : properly positioned and aligned
      - Mal parcial     : slight or moderate deviation
      - Mal estacionado : outside the slot, strongly misaligned or invading boundaries

    Special cases (excluded from the metrics):
      - Sin placa  : no plate detected -> angle cannot be computed
      - Special cases: Sin placa, No permitido and Circulando
    """
    # Normalizes the internal labels to the 3 evaluable states and
    # preserves the special cases that are outside the human evaluation.
    _MAP = {
        "Excelente":       "Excelente",
        "Bueno":           "Mal parcial",
        "Regular":         "Mal parcial",
        "Bien estacionado (normal)": "Mal parcial",
        "Normal":          "Mal parcial",
        "Mal posicionado (estacionamiento irregular)": "Mal parcial",
        "Mal posicionado": "Mal parcial",
        "Malo":            "Mal estacionado",
        "Fuera de rango":  "Mal estacionado",
        "Mal estacionado": "Mal estacionado",
        "Sin placa":       "Sin placa",
        "Sin datos":       "Sin placa",
        "No permitido":    "No permitido",
        "Circulando":      "Circulando",
    }
    return _MAP.get(raw_estado or "", "Sin placa")


def sort_result_key(result: dict) -> tuple[int, int, float, float]:
    plaza_id   = result.get("plaza_id")
    plaza_sort = int(plaza_id) if plaza_id is not None else 10**9
    vx = float(result.get("vx") or 0.0)
    vy = float(result.get("vy") or 0.0)
    return (0 if plaza_id is not None else 1, plaza_sort, vx, vy)


def build_csv_rows(
    img_path: Path,
    results:  list[dict],
    vehicles: list[dict],
) -> list[dict[str, object]]:
    """
    Builds the CSV rows for one image.

    The centroid -> bbox lookup rounds to _CEN_ROUND decimals on both sides
    to avoid silent failures caused by float differences.
    If the bbox is not found for some result, None is recorded and a
    warning is emitted to ease diagnosis.
    """
    fecha_hora = extract_fecha_hora(img_path)

    # Lookup: (rounded_cx, rounded_cy) -> (x1, y1, x2, y2)
    veh_bbox: dict[tuple[float, float], tuple[float, float, float, float]] = {
        (
            round(float(v["cx"]), _CEN_ROUND),
            round(float(v["cy"]), _CEN_ROUND),
        ): (
            float(v["x1"]), float(v["y1"]),
            float(v["x2"]), float(v["y2"]),
        )
        for v in vehicles
    }

    rows: list[dict[str, object]] = []
    bbox_miss = 0

    for result in sorted(results, key=sort_result_key):
        plaza_id = result.get("plaza_id")

        # Key with the same rounding as the lookup
        vx = result.get("vx")
        vy = result.get("vy")
        key  = (
            round(float(vx), _CEN_ROUND) if vx is not None else None,
            round(float(vy), _CEN_ROUND) if vy is not None else None,
        )
        bbox = veh_bbox.get(key) if key[0] is not None else None

        if bbox is None and vx is not None:
            bbox_miss += 1

        rows.append({
            "nombre_imagen": img_path.name,
            "fecha_hora":    fecha_hora,
            "plaza_id":      int(plaza_id) if plaza_id is not None else -1,
            "estado":        normalize_estado(result.get("cat")),
            "veh_x1":        round(bbox[0]) if bbox else None,
            "veh_y1":        round(bbox[1]) if bbox else None,
            "veh_x2":        round(bbox[2]) if bbox else None,
            "veh_y2":        round(bbox[3]) if bbox else None,
        })

    if bbox_miss > 0:
        logger.warning(
            "%s — %d result(s) without bbox (failed lookup). "
            "Check whether cx/cy of vehicles and vx/vy of results match.",
            img_path.name, bbox_miss,
        )

    return rows


def resolve_output_csv(paths: WorkspacePaths, output_csv: Optional[Path]) -> Path:
    if output_csv is not None:
        return output_csv.resolve()
    return (paths.mad_dir / DEFAULT_OUTPUT_NAME).resolve()


def main() -> None:
    args      = parse_args()
    log_every = max(args.log_every, 1)

    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    paths       = WorkspacePaths.from_dataset_dir(dataset_dir)
    paths.ensure_workspace_dirs()

    images_dir = paths.dataset_dir
    output_csv = resolve_output_csv(paths, args.output_csv)

    hulls_pkl = first_existing_path(paths.hulls_pkl_candidates, "PKL de hulls")
    mad_csv   = paths.mad_csv
    roi_json  = next(
        (c for c in paths.roi_candidates if c.exists()),
        paths.roi_file,
    )

    thr_by_plaza      = load_mad(mad_csv)
    hull_polys, v_by_plaza, _, centroid_by_plaza = load_hulls(hulls_pkl)
    plaza_index       = PlazaIndex(hull_polys)
    plate_plaza_model = load_plate_plaza_model(
        paths.car_clusters_with_plaza_csv,
        paths.plate_plaza_csv,
    )
    veh_model, plate_model = load_models(VEH_MODEL_PATH, PLATE_MODEL_PATH)

    image_paths = list_image_paths(images_dir, recursive=args.recursive)
    if args.limit is not None:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise FileNotFoundError(f"No images to process in {images_dir}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Dataset   : %s", images_dir)
    logger.info("Images    : %d", len(image_paths))
    logger.info("CSV salida : %s", output_csv)

    roi_poly:  Optional[Polygon]           = None
    roi_shape: Optional[tuple[int, int]]   = None
    estado_counter: Counter[str]           = Counter()
    rows_written = 0
    images_read  = 0
    total_bbox_miss = 0

    fieldnames = [
        "nombre_imagen", "fecha_hora", "plaza_id", "estado",
        "veh_x1", "veh_y1", "veh_x2", "veh_y2",
    ]

    with output_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        total_images = len(image_paths)
        for idx, img_path in enumerate(image_paths, start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                logger.warning("Could not read %s", img_path)
                continue

            images_read += 1
            img_h, img_w = img.shape[:2]

            if roi_shape != (img_w, img_h):
                roi_poly  = load_roi(roi_json, img_w, img_h)
                roi_shape = (img_w, img_h)

            vehicles = detect_vehicles(
                img, veh_model,
                conf=args.veh_conf, iou=args.veh_iou,
                device=args.device,
                plaza_index=plaza_index,
                roi_poly=roi_poly,
            )
            plates = detect_plates(
                img, plate_model,
                imgsz=args.plate_imgsz, conf=args.plate_conf,
                device=args.device,
                plaza_index=plaza_index,
                plate_plaza_model=plate_plaza_model,
            )
            results = associate_and_classify(
                plates, vehicles, plaza_index, thr_by_plaza, v_by_plaza, centroid_by_plaza,
            )

            image_rows = build_csv_rows(img_path, results, vehicles)
            writer.writerows(image_rows)

            for row in image_rows:
                estado_counter[str(row["estado"])] += 1
                if row["veh_x1"] is None:
                    total_bbox_miss += 1

            rows_written += len(image_rows)

            if idx == 1 or idx % log_every == 0 or idx == total_images:
                logger.info(
                    "[%d/%d] %s | vehicles=%d | plates=%d | rows=%d",
                    idx, total_images, img_path.name,
                    len(vehicles), len(plates), len(image_rows),
                )

    logger.info(
        "Finished. Images: %d/%d | Rows: %d | Missing bboxes: %d",
        images_read, len(image_paths), rows_written, total_bbox_miss,
    )
    for estado in sorted(estado_counter):
        logger.info("  %s: %d", estado, estado_counter[estado])

    if total_bbox_miss > 0:
        logger.warning(
            "%d rows without bbox coordinates. "
            "If the number is high, check that vx/vy in results "
            "correspond to cx/cy in vehicles.",
            total_bbox_miss,
        )


if __name__ == "__main__":
    main()
