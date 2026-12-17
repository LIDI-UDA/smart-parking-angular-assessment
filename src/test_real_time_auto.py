from __future__ import annotations

import argparse
import csv
import importlib
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Optional

import cv2
from shapely.geometry import Polygon

from path_resolver import WorkspacePaths, first_existing_path, resolve_dataset_dir


logging.basicConfig(level=logging.INFO, format="%(levelname)-8s | %(message)s")
logger = logging.getLogger(__name__)

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
INFERENCE_DIR = SRC_ROOT / "8inference"
PACKAGE_NAME = "_inference8_auto"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _ensure_inference_package() -> None:
    if PACKAGE_NAME in sys.modules:
        return

    init_path = INFERENCE_DIR / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        init_path,
        submodule_search_locations=[str(INFERENCE_DIR)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the inference package from {init_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = module
    spec.loader.exec_module(module)


def _load_inference_module():
    _ensure_inference_package()
    return importlib.import_module(f"{PACKAGE_NAME}.inference")


INFERENCE = _load_inference_module()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Process the complete dataset without displaying images and generate the "
            "same CSV as estado_estacionamiento_test_real_time."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Optional flag to make the batch mode explicit.",
    )
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default="0")
    parser.add_argument("--veh-conf", type=float, default=0.25)
    parser.add_argument("--veh-iou", type=float, default=0.45)
    parser.add_argument("--plate-conf", type=float, default=0.30)
    parser.add_argument("--plate-imgsz", type=int, default=1088)
    return parser.parse_args()


def list_image_paths(images_dir: Path, recursive: bool) -> list[Path]:
    if recursive:
        image_paths = [
            path
            for path in images_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
    else:
        image_paths = [
            path
            for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        if not image_paths:
            logger.info(
                "No images found at the top level of %s. "
                "A recursive search will be used.",
                images_dir,
            )
            image_paths = [
                path
                for path in images_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ]

    return sorted(image_paths)


def resolve_output_csv(paths: WorkspacePaths, output_csv: Optional[Path]) -> Path:
    if output_csv is not None:
        return output_csv.resolve()
    return paths.test_real_time_states_csv


def main() -> None:
    args = parse_args()
    log_every = max(args.log_every, 1)

    dataset_dir = resolve_dataset_dir(args.dataset_dir)
    paths = WorkspacePaths.from_dataset_dir(dataset_dir)
    paths.ensure_workspace_dirs()

    images_dir = paths.dataset_dir
    output_csv = resolve_output_csv(paths, args.output_csv)
    hulls_pkl = first_existing_path(paths.hulls_pkl_candidates, "PKL de hulls")
    mad_csv = paths.mad_csv
    roi_json = next(
        (candidate for candidate in paths.roi_candidates if candidate.exists()),
        paths.roi_file,
    )

    thr_by_plaza = INFERENCE.load_mad(mad_csv)
    hull_polys, v_by_plaza, _, centroid_by_plaza = INFERENCE.load_hulls(hulls_pkl)
    plaza_index = INFERENCE.PlazaIndex(hull_polys)
    plate_plaza_model = INFERENCE.load_plate_plaza_model(
        paths.car_clusters_with_plaza_csv,
        paths.plate_plaza_csv,
    )
    veh_model, plate_model = INFERENCE.load_models(
        INFERENCE.VEH_MODEL_PATH,
        INFERENCE.PLATE_MODEL_PATH,
    )

    image_paths = list_image_paths(images_dir, recursive=args.recursive)
    if args.limit is not None:
        image_paths = image_paths[: args.limit]
    if not image_paths:
        raise FileNotFoundError(f"No images to process in {images_dir}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Dataset    : %s", images_dir)
    logger.info("Images     : %d", len(image_paths))
    logger.info("CSV salida : %s", output_csv)
    if args.auto:
        logger.info("Modo auto  : activado")

    roi_poly: Optional[Polygon] = None
    roi_shape: Optional[tuple[int, int]] = None
    rows_written = 0
    images_read = 0

    with output_csv.open("w", newline="", encoding="utf-8") as csv_handle:
        writer = csv.DictWriter(
            csv_handle,
            fieldnames=INFERENCE.STATE_CSV_FIELDNAMES,
        )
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
                roi_poly = INFERENCE.load_roi(roi_json, img_w, img_h)
                roi_shape = (img_w, img_h)

            vehicles = INFERENCE.detect_vehicles(
                img,
                veh_model,
                conf=args.veh_conf,
                iou=args.veh_iou,
                device=args.device,
                plaza_index=plaza_index,
                roi_poly=roi_poly,
            )
            plates = INFERENCE.detect_plates(
                img,
                plate_model,
                imgsz=args.plate_imgsz,
                conf=args.plate_conf,
                device=args.device,
                plaza_index=plaza_index,
                plate_plaza_model=plate_plaza_model,
            )
            results = INFERENCE.associate_and_classify(
                plates,
                vehicles,
                plaza_index,
                thr_by_plaza,
                v_by_plaza,
                centroid_by_plaza,
            )

            state_rows = INFERENCE.build_state_rows(img_path, results, vehicles)
            writer.writerows(state_rows)
            csv_handle.flush()
            rows_written += len(state_rows)

            if idx == 1 or idx % log_every == 0 or idx == total_images:
                logger.info(
                    "[%d/%d] %s | vehicles=%d | plates=%d | rows=%d",
                    idx,
                    total_images,
                    img_path.name,
                    len(vehicles),
                    len(plates),
                    len(state_rows),
                )

    logger.info(
        "CSV generated: %s | images processed=%d | rows=%d",
        output_csv,
        images_read,
        rows_written,
    )


if __name__ == "__main__":
    main()
