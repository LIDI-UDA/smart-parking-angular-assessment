from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_STATE = "normal"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reads estado_estacionamiento_dataset.csv and copies the images "
            "marked as 'Mal estacionado' (Improperly Parked) to data/mal_estacionados."
        )
    )
    parser.add_argument(
        "--csv",
        type=Path,
        required=True,
        help="Path to the estado_estacionamiento_dataset.csv file",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help=(
            "Folder of the original dataset. If omitted, it is detected "
            "automatically inside data/."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Destination folder. By default data/mal_estacionados "
            "in the same workspace as the CSV is used."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files in the destination folder.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be copied, without copying any file.",
    )
    return parser.parse_args()


def resolve_workspace_root(csv_path: Path) -> Path:
    resolved = csv_path.resolve()
    workspace_root = next(
        (parent for parent in [resolved.parent, *resolved.parents] if parent.parent.name == "workspaces"),
        None,
    )
    if workspace_root is None:
        raise ValueError(
            "Could not infer the workspace from the CSV. "
            "A path inside workspaces/<cam>/... was expected."
        )
    return workspace_root


def resolve_source_dir(data_dir: Path, workspace_name: str, source_dir: Path | None) -> Path:
    if source_dir is not None:
        source_path = source_dir.resolve()
        if not source_path.exists():
            raise FileNotFoundError(f"--source-dir does not exist: {source_path}")
        if not source_path.is_dir():
            raise NotADirectoryError(f"--source-dir is not a folder: {source_path}")
        return source_path

    expected_name = f"capturas_{workspace_name.upper()}"
    exact_candidate = data_dir / expected_name
    if exact_candidate.exists() and exact_candidate.is_dir():
        return exact_candidate

    prefixed_candidates = sorted(
        path
        for path in data_dir.iterdir()
        if path.is_dir() and path.name.upper().startswith(expected_name.upper())
    )
    if len(prefixed_candidates) == 1:
        return prefixed_candidates[0]
    if len(prefixed_candidates) > 1:
        candidates_text = "\n".join(f"  - {path}" for path in prefixed_candidates)
        raise ValueError(
            "Several candidate folders were found for the original dataset.\n"
            f"{candidates_text}\n"
            "Use --source-dir to indicate which one to use."
        )

    generic_candidates = sorted(
        path for path in data_dir.iterdir() if path.is_dir() and path.name.lower().startswith("capturas_")
    )
    if len(generic_candidates) == 1:
        return generic_candidates[0]

    candidates_text = "\n".join(f"  - {path}" for path in generic_candidates) or "  - Ninguna"
    raise FileNotFoundError(
        "Could not automatically detect the source folder inside data/.\n"
        f"First looked for '{expected_name}' and then for 'capturas_*' folders.\n"
        f"Candidates found:\n{candidates_text}"
    )


def read_target_images(csv_path: Path) -> tuple[list[str], int]:
    if not csv_path.exists():
        raise FileNotFoundError(f"The CSV does not exist: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required_columns = {"nombre_imagen", "estado"}
        missing_columns = required_columns.difference(reader.fieldnames or [])
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"The CSV is missing required columns: {missing}")

        matching_rows = 0
        unique_images: dict[str, None] = {}

        for row in reader:
            estado = (row.get("estado") or "").strip().casefold()
            if estado != TARGET_STATE:
                continue

            image_name = (row.get("nombre_imagen") or "").strip()
            if not image_name:
                continue

            matching_rows += 1
            unique_images.setdefault(image_name, None)

    return list(unique_images.keys()), matching_rows


def build_source_index(source_dir: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for path in source_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        index.setdefault(path.name, []).append(path)
    return index


def pick_source_path(image_name: str, source_dir: Path, source_index: dict[str, list[Path]]) -> Path | None:
    direct_path = source_dir / image_name
    if direct_path.exists() and direct_path.is_file():
        return direct_path

    matches = source_index.get(image_name, [])
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]

    ordered = sorted(matches)
    candidates_text = "\n".join(f"  - {path}" for path in ordered)
    raise ValueError(
        f"Several source images share the same name '{image_name}'.\n"
        f"{candidates_text}\n"
        "Use a source dataset without duplicate names or adjust the CSV to include relative paths."
    )


def copy_images(
    image_names: list[str],
    source_dir: Path,
    output_dir: Path,
    overwrite: bool,
    dry_run: bool,
) -> tuple[int, int, list[str]]:
    copied = 0
    skipped_existing = 0
    missing_images: list[str] = []

    source_index = build_source_index(source_dir)
    if not dry_run:
        output_dir.mkdir(parents=True, exist_ok=True)

    for image_name in image_names:
        source_path = pick_source_path(image_name, source_dir, source_index)
        if source_path is None:
            missing_images.append(image_name)
            continue

        target_path = output_dir / source_path.name
        if target_path.exists() and not overwrite:
            skipped_existing += 1
            continue

        if dry_run:
            copied += 1
            continue

        shutil.copy2(source_path, target_path)
        copied += 1

    return copied, skipped_existing, missing_images


def main() -> int:
    args = parse_args()

    csv_path = args.csv.resolve()
    workspace_root = resolve_workspace_root(csv_path)
    data_dir = workspace_root / "data"
    if not data_dir.exists():
        raise FileNotFoundError(f"The workspace data folder does not exist: {data_dir}")

    source_dir = resolve_source_dir(data_dir, workspace_root.name, args.source_dir)
    output_dir = (args.output_dir or (data_dir / "buenos")).resolve()

    image_names, matching_rows = read_target_images(csv_path)
    copied, skipped_existing, missing_images = copy_images(
        image_names=image_names,
        source_dir=source_dir,
        output_dir=output_dir,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )

    print(f"CSV analizado       : {csv_path}")
    print(f"Workspace detectado : {workspace_root}")
    print(f"Source dataset      : {source_dir}")
    print(f"Destination folder  : {output_dir}")
    print(f"Rows Mal estacionado: {matching_rows}")
    print(f"Unique images       : {len(image_names)}")
    print(f"Copiadas            : {copied}")
    print(f"Omitidas existentes : {skipped_existing}")
    print(f"Not found           : {len(missing_images)}")

    if missing_images:
        print("\nImages not found:")
        for image_name in missing_images[:20]:
            print(f"  - {image_name}")
        if len(missing_images) > 20:
            remaining = len(missing_images) - 20
            print(f"  ... y {remaining} mas")

    if args.dry_run:
        print("\nDry-run mode: no files were copied.")

    return 0 if not missing_images else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
