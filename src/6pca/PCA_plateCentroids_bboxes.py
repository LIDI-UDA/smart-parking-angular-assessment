import argparse
import csv
import pickle
import random
import struct
import sys
from collections import defaultdict
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, first_existing_path, resolve_dataset_dir

try:
    from shapely.geometry import Polygon as ShapelyPolygon

    _SHAPELY_AVAILABLE = True
except ImportError:
    _SHAPELY_AVAILABLE = False


class _WKBHolder:
    def __init__(self, data: bytes):
        self.wkb = data


# =============================================================================
# CONFIG
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute the PCA per slot from a workspace dataset")
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

CSV_PLATES_CANDIDATES = (
    PATHS.plate_plaza_csv,
    PATHS.plate_dbscan_csv,
)
CSV_VEH_CANDIDATES = (
    PATHS.car_clusters_with_plaza_csv,
    PATHS.car_clusters_filtered_csv,
)
IMAGE_BASE_CANDIDATES = (
    PATHS.car_clusters_filtered_png,
    *PATHS.empty_image_candidates,
)
PKL_CANDIDATES = PATHS.hulls_pkl_candidates

OUT_IMAGE = PATHS.pca_image
OUT_CSV = PATHS.pca_csv

MIN_CONF = 0.30
MIN_POINTS_PER_PLAZA = 20
ARROW_LEN = 170
MAX_PLATES_PER_PLAZA = 600
BALANCE_WITH_VEH = True
RANDOM_SEED = 7


# =============================================================================
# LOAD THE PKL
# =============================================================================
def _load_pkl_raw(pkl_path: Path) -> dict:
    if _SHAPELY_AVAILABLE:
        with pkl_path.open("rb") as f:
            return pickle.load(f)

    real_io = sys.modules.get("shapely.io")
    if real_io is not None:
        original_from_wkb = getattr(real_io, "from_wkb", None)
        real_io.from_wkb = _WKBHolder
        with pkl_path.open("rb") as f:
            obj = pickle.load(f)
        if original_from_wkb is not None:
            real_io.from_wkb = original_from_wkb
        else:
            del real_io.from_wkb
    else:
        stub = ModuleType("shapely.io")
        stub.from_wkb = _WKBHolder  # type: ignore[attr-defined]
        sys.modules["shapely.io"] = stub
        with pkl_path.open("rb") as f:
            obj = pickle.load(f)
        del sys.modules["shapely.io"]

    return obj


def _parse_wkb_coords(wkb_bytes: bytes) -> np.ndarray:
    b = wkb_bytes
    idx = 0
    endian = "<" if b[idx] == 1 else ">"
    idx += 1
    idx += 4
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


def _get_polygon_coords(poly_obj) -> np.ndarray:
    if _SHAPELY_AVAILABLE and isinstance(poly_obj, ShapelyPolygon):
        return np.array(poly_obj.exterior.coords[:-1], dtype=np.float64)

    wkb = poly_obj.wkb if hasattr(poly_obj, "wkb") else poly_obj
    return _parse_wkb_coords(wkb)


def _normalize_pca_vector(v: np.ndarray) -> np.ndarray:
    vec = np.array(v, dtype=np.float64)
    norm = np.linalg.norm(vec)
    if norm > 1e-8:
        vec = vec / norm
    return -vec if vec[1] < 0 else vec


def load_plaza_info(pkl_path: Path) -> dict[int, dict[str, np.ndarray]]:
    raw = _load_pkl_raw(pkl_path)
    info: dict[int, dict[str, np.ndarray]] = {}
    for pid, value in raw.items():
        centroid = np.array(value["centroid"], dtype=np.float64)
        if "v_pca_plates" in value:
            v_pca = _normalize_pca_vector(np.array(value["v_pca_plates"], dtype=np.float64))
            source = "v_pca_plates"
        else:
            raw_coords = _get_polygon_coords(value["raw_polygon"])
            centered = raw_coords - raw_coords.mean(axis=0)
            cov = np.cov(centered.T)
            _, vecs = np.linalg.eigh(cov)
            v_pca = _normalize_pca_vector(vecs[:, -1].astype(np.float64))
            source = "hull"

        info[int(pid)] = {"centroid": centroid, "v_pca": v_pca}
        print(
            f"  Slot {pid}: centroid=({centroid[0]:.1f},{centroid[1]:.1f}) "
            f"v_pca=({v_pca[0]:.4f},{v_pca[1]:.4f}) source={source}"
        )
    return info


# =============================================================================
# GEOMETRY
# =============================================================================
def pca_dir_and_mse(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, np.ndarray]:
    mean = points.mean(axis=0)
    centered = points - mean

    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)

    v_dir = eigvecs[:, np.argmax(eigvals)]
    v_dir = v_dir / (np.linalg.norm(v_dir) + 1e-8)

    t = centered @ v_dir
    t_min, t_max = t.min(), t.max()
    p_min = mean + t_min * v_dir
    p_max = mean + t_max * v_dir

    proj = mean + np.outer(t, v_dir)
    err2 = np.sum((points - proj) ** 2, axis=1)
    mse = float(err2.mean())

    return mean, v_dir, mse, p_min, p_max


def project_and_errors(points: np.ndarray, mean: np.ndarray, v_dir: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    if len(points) == 0:
        return np.empty((0, 2), dtype=float), np.empty((0,), dtype=float), float("nan")

    v = v_dir / (np.linalg.norm(v_dir) + 1e-8)
    centered = points - mean
    t = centered @ v
    proj = mean + np.outer(t, v)
    err = np.linalg.norm(points - proj, axis=1)
    mse = float(np.mean(err ** 2))
    return proj, err, mse


def calc_theta(reference_centroid: np.ndarray, point: np.ndarray, v_dir: np.ndarray) -> float | None:
    w = point - reference_centroid
    norm_w = np.linalg.norm(w)
    norm_v = np.linalg.norm(v_dir)
    if norm_w < 1e-6 or norm_v < 1e-6:
        return None

    cos_t = np.dot(w, v_dir) / (norm_w * norm_v)
    return float(np.degrees(np.arccos(np.clip(cos_t, -1.0, 1.0))))


def normalize_theta(theta: float) -> float:
    theta = abs(theta) % 180.0
    return float(min(theta, 180.0 - theta))


def rows_to_array(rows: list[dict]) -> np.ndarray:
    return np.array([[row["x"], row["y"]] for row in rows], dtype=float)


# =============================================================================
# LOAD DATA
# =============================================================================
def load_vehicle_rows(csv_path: Path, width: int, height: int) -> dict[int, list[dict]]:
    veh_by_plaza: dict[int, list[dict]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            plaza = int(float(row["plaza_id"]))
            if plaza == -1:
                continue

            x = float(row["x_cen"])
            y = float(row["y_cen"])
            if 0 <= x < width and 0 <= y < height:
                veh_by_plaza[plaza].append({"x": x, "y": y, "used_in_pca_fit": True})
    return veh_by_plaza


def load_plate_clusters(csv_path: Path, width: int, height: int) -> dict[int, list[dict]]:
    plates_by_cluster: dict[int, list[dict]] = defaultdict(list)
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if "cluster" not in fieldnames:
            raise RuntimeError(f"The plate CSV {csv_path} does not contain the 'cluster' column.")

        for row in reader:
            cluster = int(float(row["cluster"]))
            if cluster == -1:
                continue

            conf = float(row.get("conf", 1.0))
            if conf < MIN_CONF:
                continue

            x = float(row["x_platecen"])
            y = float(row["y_platecen"])
            source_plaza_id = -1
            if "plaza_id" in fieldnames:
                try:
                    source_plaza_id = int(float(row["plaza_id"]))
                except (TypeError, ValueError):
                    source_plaza_id = -1

            if 0 <= x < width and 0 <= y < height:
                plates_by_cluster[cluster].append(
                    {
                        "x": x,
                        "y": y,
                        "used_in_pca_fit": False,
                        "source_cluster_id": cluster,
                        "source_plaza_id": source_plaza_id,
                    }
                )
    return plates_by_cluster


def summarize_groups_by_mean_x(groups: dict[int, list[dict]]) -> list[dict]:
    summary = []
    for group_id, rows in groups.items():
        if not rows:
            continue

        xs = [float(row["x"]) for row in rows]
        ys = [float(row["y"]) for row in rows]
        source_plazas = sorted(
            {
                int(row["source_plaza_id"])
                for row in rows
                if "source_plaza_id" in row and int(row["source_plaza_id"]) != -1
            }
        )
        summary.append(
            {
                "group_id": int(group_id),
                "x_mean": float(np.mean(xs)),
                "y_mean": float(np.mean(ys)),
                "count": len(rows),
                "source_plazas": source_plazas,
            }
        )

    return sorted(summary, key=lambda item: item["x_mean"])


def select_plate_fit_indices(num_rows: int, veh_count: int, rng: np.random.Generator) -> np.ndarray:
    if num_rows == 0:
        return np.empty((0,), dtype=int)

    indices = np.arange(num_rows)
    if num_rows > MAX_PLATES_PER_PLAZA:
        indices = rng.choice(indices, size=MAX_PLATES_PER_PLAZA, replace=False)

    if BALANCE_WITH_VEH:
        k = min(veh_count, len(indices))
        if k >= 5:
            indices = rng.choice(indices, size=k, replace=False)

    return np.sort(indices.astype(int))


def append_output_rows(
    out_rows: list[dict],
    plaza: int,
    tipo: str,
    rows: list[dict],
    projections: np.ndarray,
    errors: np.ndarray,
    mse_total: float,
    mse_veh: float,
    mse_plate: float,
    axis_angle_deg: float,
    plaza_ref: dict[str, np.ndarray] | None,
) -> None:
    for idx, row in enumerate(rows):
        point = np.array([row["x"], row["y"]], dtype=float)
        theta_raw = None
        theta = np.nan
        if plaza_ref is not None:
            theta_raw = calc_theta(plaza_ref["centroid"], point, plaza_ref["v_pca"])
            if theta_raw is not None:
                theta = normalize_theta(theta_raw)

        out_rows.append(
            {
                "plaza_id": int(plaza),
                "tipo": tipo,
                "x": float(row["x"]),
                "y": float(row["y"]),
                "x_proj": float(projections[idx, 0]),
                "y_proj": float(projections[idx, 1]),
                "error": float(errors[idx]),
                "error2": float(errors[idx] ** 2),
                "mse_plaza_total": float(mse_total),
                "mse_plaza_veh": float(mse_veh),
                "mse_plaza_plate": float(mse_plate),
                "axis_angle_deg": float(axis_angle_deg),
                "angle": float(axis_angle_deg),
                "theta_raw": float(theta_raw) if theta_raw is not None else np.nan,
                "theta": float(theta) if not np.isnan(theta) else np.nan,
                "used_in_pca_fit": bool(row["used_in_pca_fit"]),
                "source_cluster_id": (
                    int(row["source_cluster_id"]) if "source_cluster_id" in row else np.nan
                ),
                "source_plaza_id": (
                    int(row["source_plaza_id"]) if "source_plaza_id" in row else np.nan
                ),
                "assigned_plaza_id": (
                    int(row["assigned_plaza_id"]) if "assigned_plaza_id" in row else int(plaza)
                ),
            }
        )


# =============================================================================
# CLUSTER CONSISTENCY VALIDATION
# =============================================================================
def align_plate_clusters_to_vehicle_plazas(
    veh_by_plaza: dict[int, list[dict]],
    plates_by_cluster: dict[int, list[dict]],
) -> dict[int, list[dict]]:
    veh_summary = summarize_groups_by_mean_x(veh_by_plaza)
    plate_summary = summarize_groups_by_mean_x(plates_by_cluster)

    n_veh = len(veh_summary)
    n_plate = len(plate_summary)

    print("\n=== Validation and alignment of clusters/slots ===")
    print(f"Vehicle slots: {n_veh}")
    print(f"Plate clusters:  {n_plate}")

    if n_veh == 0:
        raise RuntimeError("There are no valid vehicle slots to align the PCA.")

    if n_plate == 0:
        raise RuntimeError("There are no valid plate clusters to align the PCA.")

    if n_veh != n_plate:
        veh_ids = [int(item["group_id"]) for item in veh_summary]
        plate_ids = [int(item["group_id"]) for item in plate_summary]
        msg = (
            "\n[ERROR] The ROI must be redefined.\n"
            "The number of vehicle slots does not match the number of plate clusters.\n"
            f"Vehicle slots: {veh_ids}\n"
            f"Plate clusters: {plate_ids}\n"
        )
        raise RuntimeError(msg)

    print("\nVehicles ordered by X:")
    for item in veh_summary:
        print(
            f"  slot {int(item['group_id'])}: x_mean={item['x_mean']:.1f} "
            f"y_mean={item['y_mean']:.1f} n={int(item['count'])}"
        )

    print("\nPlate clusters ordered by X:")
    for item in plate_summary:
        source_txt = item["source_plazas"] if item["source_plazas"] else "no valid plaza_id"
        print(
            f"  cluster {int(item['group_id'])}: x_mean={item['x_mean']:.1f} "
            f"y_mean={item['y_mean']:.1f} n={int(item['count'])} source={source_txt}"
        )

    plates_by_plaza: dict[int, list[dict]] = defaultdict(list)
    print("\nFinal mapping plate cluster -> vehicle slot:")
    for veh_item, plate_item in zip(veh_summary, plate_summary):
        plaza_id = int(veh_item["group_id"])
        cluster_id = int(plate_item["group_id"])
        dx = float(plate_item["x_mean"] - veh_item["x_mean"])
        print(
            f"  cluster {cluster_id} -> slot {plaza_id} "
            f"(x_plate={plate_item['x_mean']:.1f}, x_veh={veh_item['x_mean']:.1f}, dx={dx:.1f})"
        )

        if plate_item["source_plazas"] and plate_item["source_plazas"] != [plaza_id]:
            print(
                f"  [WARN] The plate CSV had plaza_id={plate_item['source_plazas']} "
                f"for cluster {cluster_id}, but it was realigned to slot {plaza_id}."
            )

        for row in plates_by_cluster[cluster_id]:
            row["assigned_plaza_id"] = plaza_id
            plates_by_plaza[plaza_id].append(row)

    print("[OK] Plate clusters aligned with vehicle slots for the PCA.")
    return plates_by_plaza


def persist_pca_vectors_to_pkl(
    pkl_path: Path,
    v_dir_by_plaza: dict[int, np.ndarray],
) -> None:
    if not v_dir_by_plaza:
        print("\n[WARN] There are no PCA vectors to persist in the PKL.")
        return

    print("\n=== Updating PKL with the actual PCA vectors ===")
    zonas = _load_pkl_raw(pkl_path)

    for plaza_id, v_dir in sorted(v_dir_by_plaza.items()):
        if plaza_id not in zonas:
            print(f"  [WARN] Slot {plaza_id}: not present in the PKL, skipped.")
            continue
        vec = _normalize_pca_vector(v_dir)
        zonas[plaza_id]["v_pca_plates"] = vec
        print(f"  Slot {plaza_id}: v_pca_plates=({vec[0]:.4f}, {vec[1]:.4f})")

    with pkl_path.open("wb") as f:
        pickle.dump(zonas, f)

    print(f"[OK] PKL actualizado: {pkl_path}")


def main() -> None:
    csv_plates = first_existing_path(CSV_PLATES_CANDIDATES, "Plate CSV")
    csv_veh = first_existing_path(CSV_VEH_CANDIDATES, "Vehicle CSV")
    image_base = first_existing_path(IMAGE_BASE_CANDIDATES, "base image")
    pkl_in = first_existing_path(PKL_CANDIDATES, "Slot PKL")

    print("=== Loading slot references from the pkl ===")
    plaza_info = load_plaza_info(pkl_in)

    print(f"\n=== Loading base image: {image_base} ===")
    img = cv2.imread(str(image_base))
    if img is None:
        raise FileNotFoundError(f"Could not load the image: {image_base}")
    height, width = img.shape[:2]

    print(f"\n=== Loading vehicles: {csv_veh} ===")
    veh_by_plaza = load_vehicle_rows(csv_veh, width, height)

    print(f"\n=== Loading plates: {csv_plates} ===")
    plates_by_cluster = load_plate_clusters(csv_plates, width, height)
    if not plates_by_cluster:
        raise RuntimeError("There are no valid plates.")

    plates_by_plaza = align_plate_clusters_to_vehicle_plazas(
        veh_by_plaza, plates_by_cluster
    )

    rng = np.random.default_rng(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    colors = {
        plaza: (
            random.randint(50, 255),
            random.randint(50, 255),
            random.randint(50, 255),
        )
        for plaza in plates_by_plaza
    }

    print("\n=== PCA per slot (vehicles + plates) ===")
    out_rows: list[dict] = []
    v_dir_by_plaza: dict[int, np.ndarray] = {}

    for plaza in sorted(plates_by_plaza):
        if plaza not in veh_by_plaza:
            print(f"Slot {plaza}: not present in the vehicle CSV.")
            continue

        veh_rows = veh_by_plaza[plaza]
        plate_rows = plates_by_plaza[plaza]
        if not veh_rows or not plate_rows:
            print(
                f"Slot {plaza}: missing points (veh={len(veh_rows)}, plates={len(plate_rows)})."
            )
            continue

        plate_fit_indices = select_plate_fit_indices(len(plate_rows), len(veh_rows), rng)
        if len(plate_fit_indices) == 0:
            print(f"Slot {plaza}: no plates to fit the PCA.")
            continue

        plate_fit_index_set = set(int(idx) for idx in plate_fit_indices.tolist())
        for idx, row in enumerate(plate_rows):
            row["used_in_pca_fit"] = idx in plate_fit_index_set

        plate_fit_rows = [plate_rows[idx] for idx in plate_fit_indices]
        total_fit_points = len(veh_rows) + len(plate_fit_rows)
        if total_fit_points < MIN_POINTS_PER_PLAZA:
            print(f"Slot {plaza}: too few points for the PCA (N={total_fit_points}).")
            continue

        veh_arr = rows_to_array(veh_rows)
        plate_arr = rows_to_array(plate_rows)
        plate_fit_arr = rows_to_array(plate_fit_rows)
        fit_points = np.vstack([veh_arr, plate_fit_arr])

        mean, v_dir, mse_total, p_min, p_max = pca_dir_and_mse(fit_points)
        if v_dir[1] < 0:
            v_dir = -v_dir
            p_min, p_max = p_max, p_min
        v_dir = _normalize_pca_vector(v_dir)
        v_dir_by_plaza[int(plaza)] = v_dir.copy()

        proj_veh, err_veh, mse_veh = project_and_errors(veh_arr, mean, v_dir)
        proj_plate, err_plate, mse_plate = project_and_errors(plate_arr, mean, v_dir)
        axis_angle_deg = float(np.degrees(np.arctan2(v_dir[1], v_dir[0])))
        veh_mean = veh_arr.mean(axis=0)

        if plaza_info.get(plaza) is None:
            print(
                f"Slot {plaza}: no previous reference in the pkl; "
                "theta will be computed with the current vehicle centroid."
            )
        plaza_ref = {
            "centroid": veh_mean,
            "v_pca": v_dir,
        }

        append_output_rows(
            out_rows=out_rows,
            plaza=plaza,
            tipo="vehiculo",
            rows=veh_rows,
            projections=proj_veh,
            errors=err_veh,
            mse_total=mse_total,
            mse_veh=mse_veh,
            mse_plate=mse_plate,
            axis_angle_deg=axis_angle_deg,
            plaza_ref=plaza_ref,
        )
        append_output_rows(
            out_rows=out_rows,
            plaza=plaza,
            tipo="placa",
            rows=plate_rows,
            projections=proj_plate,
            errors=err_plate,
            mse_total=mse_total,
            mse_veh=mse_veh,
            mse_plate=mse_plate,
            axis_angle_deg=axis_angle_deg,
            plaza_ref=plaza_ref,
        )

        color = colors[plaza]
        for row in plate_fit_rows:
            cv2.circle(img, (int(round(row["x"])), int(round(row["y"]))), 3, color, -1)

        for row in veh_rows:
            cv2.circle(img, (int(round(row["x"])), int(round(row["y"]))), 3, (255, 255, 255), -1)

        cv2.line(
            img,
            (int(round(p_min[0])), int(round(p_min[1]))),
            (int(round(p_max[0])), int(round(p_max[1]))),
            color,
            3,
        )

        p0 = (int(round(mean[0])), int(round(mean[1])))
        p1 = (
            int(round(mean[0] + ARROW_LEN * v_dir[0])),
            int(round(mean[1] + ARROW_LEN * v_dir[1])),
        )
        cv2.arrowedLine(img, p0, p1, color, 3, tipLength=0.25)

        txt = f"P{plaza} MSE={mse_total:.1f} Axis={axis_angle_deg:.1f}"
        cv2.putText(img, txt, (p0[0] + 8, p0[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, txt, (p0[0] + 8, p0[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        print(
            f"Slot {plaza}: veh={len(veh_rows)} plates_total={len(plate_rows)} "
            f"plates_fit={len(plate_fit_rows)} total_fit={total_fit_points} "
            f"| MSE_total={mse_total:.2f} | MSE_veh={mse_veh:.2f} "
            f"| MSE_plate={mse_plate:.2f} | Axis={axis_angle_deg:.2f}"
        )

    OUT_IMAGE.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT_IMAGE), img)
    print(f"\n[OK] Image saved: {OUT_IMAGE}")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    if out_rows:
        fieldnames = list(out_rows[0].keys())
        with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(out_rows)
        print(f"[OK] CSV saved: {OUT_CSV}")
    else:
        print("[WARN] No rows were generated for the CSV.")

    persist_pca_vectors_to_pkl(pkl_in, v_dir_by_plaza)


if __name__ == "__main__":
    main()
