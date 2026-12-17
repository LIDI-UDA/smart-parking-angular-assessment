"""
mad.py
======
Computes the MAD thresholds (T1, T2) of the plate orientation per slot.

SOURCE OF THE ANGLES:
  - If the column `theta` exists, this normalized angular deviation with
    respect to the PCA axis of each slot is used.
  - The column `axis_angle_deg` (or legacy `angle`) is the absolute
    orientation of the PCA axis in the image and is NOT used for
    classification when `theta` is available.
  - It is no longer necessary to load the .pkl or to recompute v_pca/centroid.

THRESHOLDS (3 classes):
  T1 = median + 1.35 * sigma_r  -> limit Properly Parked / Irregularly Parked
  T2 = median + 3.0 * sigma_r   -> limit Irregularly Parked / Improperly Parked

  sigma_r = 1.4826 * MAD
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SRC_ROOT = next(p for p in Path(__file__).resolve().parents if p.name == "src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from path_resolver import WorkspacePaths, resolve_dataset_dir

# =============================================================================
# CONFIG
# =============================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute the MAD thresholds per slot from the workspace PCA"
    )
    p.add_argument("--dataset-dir", type=Path, default=None)
    return p.parse_args()


ARGS = parse_args()
DATASET_DIR = resolve_dataset_dir(ARGS.dataset_dir)
PATHS = WorkspacePaths.from_dataset_dir(DATASET_DIR)
PATHS.ensure_workspace_dirs()

CSV_PCA = PATHS.pca_csv
OUT_CSV = PATHS.mad_csv
OUT_FIG = PATHS.mad_plot
PREFERRED_PLOT_TIPO = "placa"
T1_SIGMA_FACTOR = 1.35
T2_SIGMA_FACTOR = 3.0
CAT_BIEN = "Bien estacionado (normal)"
CAT_MAL_POS = "Mal posicionado (estacionamiento irregular)"
CAT_MAL_EST = "Mal estacionado"


# =============================================================================
# ANGLE NORMALIZATION (0..90 degrees)
# =============================================================================
def normalize_angle(a: float) -> float:
    """
    Collapses any angle into the range [0, 90 degrees] to remove the sign
    ambiguity of the PCA vector.
      1. Bring to [0, 180) with the modulo operation
      2. Fold [90, 180) -> [90, 0] with min(a, 180-a)
    """
    a = abs(a) % 180.0
    return min(a, 180.0 - a)


# =============================================================================
# UMBRALES MAD
# =============================================================================
def calcular_mad_umbrales(angulos: np.ndarray) -> dict:
    m       = float(np.median(angulos))
    mad     = float(np.median(np.abs(angulos - m)))
    sigma_r = 1.4826 * mad
    return {
        "mediana": m,
        "mad":     mad,
        "sigma_r": sigma_r,
        "T1": m + T1_SIGMA_FACTOR * sigma_r,
        "T2": m + T2_SIGMA_FACTOR * sigma_r,
    }


def clasificar(t: float, u: dict) -> str:
    if   t <= u["T1"]: return CAT_BIEN
    elif t <= u["T2"]: return CAT_MAL_POS
    else:              return CAT_MAL_EST


def select_plot_threshold_row(
    rows_plaza: list[dict],
    df: pd.DataFrame,
    plaza_id: int,
    preferred_tipo: str = PREFERRED_PLOT_TIPO,
) -> dict:
    """
    Selects which threshold to draw in the plot.

    Inference uses the `placa` (plate) thresholds, so the plot should give
    priority to that type to remain consistent with real-time operation.
    If `placa` does not exist, it falls back to the type with the most rows.
    """
    preferred_tipo = preferred_tipo.strip().lower()
    preferred_rows = [
        row
        for row in rows_plaza
        if str(row.get("tipo", "")).strip().lower() == preferred_tipo
    ]
    if preferred_rows:
        return preferred_rows[0]

    return max(
        rows_plaza,
        key=lambda r: df[
            (df["plaza_id"] == plaza_id) & (df["tipo"] == r["tipo"])
        ].shape[0],
    )


# =============================================================================
# MAIN
# =============================================================================
def main():
    # -- Load the PCA CSV -------------------------------------------------------
    print(f"=== Loading PCA CSV: {CSV_PCA} ===")
    if not CSV_PCA.exists():
        raise FileNotFoundError(
            "The expected PCA CSV does not exist in the workspace: "
            f"{CSV_PCA}. Run the PCA step first."
        )
    df = pd.read_csv(CSV_PCA)
    print(f"  Rows: {len(df)}  |  Columns: {list(df.columns)}")
    plazas_csv = sorted(int(pid) for pid in df["plaza_id"].unique())
    print(f"  Slots in CSV: {plazas_csv}")

    angle_col = None
    angle_desc = ""
    if "theta" in df.columns:
        angle_col = "theta"
        angle_desc = "normalized angular deviation with respect to the PCA axis"
    elif "axis_angle_deg" in df.columns:
        angle_col = "axis_angle_deg"
        angle_desc = "absolute orientation of the PCA axis"
    elif "angle" in df.columns:
        angle_col = "angle"
        angle_desc = "absolute orientation of the PCA axis (legacy)"

    if angle_col is None:
        raise ValueError(
            "The CSV has no 'theta', 'axis_angle_deg' or 'angle' columns. "
            "Check the input file."
        )
    print(f"  Columna angular usada: {angle_col} ({angle_desc})")
    if angle_col == "theta" and ("axis_angle_deg" in df.columns or "angle" in df.columns):
        axis_col = "axis_angle_deg" if "axis_angle_deg" in df.columns else "angle"
        axis_min = float(df[axis_col].min())
        axis_max = float(df[axis_col].max())
        print(
            "  Note: the PCA image shows the absolute orientation of the axis "
            f"({axis_col}, range [{axis_min:.2f}, {axis_max:.2f}] deg), "
            "whereas MAD uses theta to measure the deviation from that axis."
        )

    # -- Normalize angles to [0, 90 degrees] ------------------------------------
    df["angle_norm"] = df[angle_col].apply(normalize_angle)
    df = df.dropna(subset=["angle_norm"])
    print(f"  Rows with a valid angle: {len(df)}")
    print(f"  Rango angle_norm global: [{df['angle_norm'].min():.2f} deg, "
          f"{df['angle_norm'].max():.2f} deg]")

    # -- MAD thresholds per slot (and per type if the column exists) ------------
    print("\n=== MAD thresholds per slot ===")
    tiene_tipo = "tipo" in df.columns
    header_tipo = f"{'tipo':>8} | " if tiene_tipo else ""
    t1_header = f"T1({T1_SIGMA_FACTOR:g}sig)"
    t2_header = f"T2({T2_SIGMA_FACTOR:g}sig)"
    print(f"{'Slot':>6} | {header_tipo}{'n':>5} | {'Median':>8} | "
          f"{'sigma_r':>8} | {t1_header:>11} | {t2_header:>10}")
    print("-" * 76)

    umbral_rows = []

    for pid in sorted(df["plaza_id"].unique()):
        mask  = df["plaza_id"] == pid
        tipos = df.loc[mask, "tipo"].unique() if tiene_tipo else ["_all"]

        for tipo in sorted(tipos):
            sub_mask = mask & (df["tipo"] == tipo) if tipo != "_all" else mask
            angulos  = df.loc[sub_mask, "angle_norm"].values

            if len(angulos) < 5:
                print(f"  Slot {int(pid)} type={tipo}: {len(angulos)} rows - skipped.")
                continue

            u = calcular_mad_umbrales(angulos)
            df.loc[sub_mask, "categoria"] = [clasificar(t, u) for t in angulos]

            col_tipo = f"{str(tipo):>8} | " if tiene_tipo else ""
            print(f"  {int(pid):>4}  | {col_tipo}{len(angulos):>5} | "
                  f"{u['mediana']:>7.2f} deg | {u['sigma_r']:>7.2f} deg | "
                  f"{u['T1']:>8.2f} deg | {u['T2']:>8.2f} deg")

            umbral_rows.append({"plaza_id": int(pid), "tipo": tipo, **u})

    # -- Category distribution --------------------------------------------------
    print("\n=== Category distribution ===")
    gcols = ["plaza_id", "tipo", "categoria"] if tiene_tipo else ["plaza_id", "categoria"]
    print(df.groupby(gcols).size().unstack(fill_value=0).to_string())

    # -- Save the thresholds CSV ------------------------------------------------
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(umbral_rows).to_csv(OUT_CSV, index=False)
    print(f"\n[OK] Thresholds CSV saved at: {OUT_CSV}")

    # -- Plot: one subplot per slot ---------------------------------------------
    plazas = sorted(df["plaza_id"].unique())
    fig, axes = plt.subplots(len(plazas), 1,
                             figsize=(10, 3.5 * len(plazas)),
                             tight_layout=True)
    if len(plazas) == 1:
        axes = [axes]

    colores_umbral = {
        "T1": (
            "#2ecc71",
            f"{CAT_BIEN} / {CAT_MAL_POS}  ({T1_SIGMA_FACTOR:g}sig)",
        ),
        "T2": (
            "#e74c3c",
            f"{CAT_MAL_POS} / {CAT_MAL_EST}  ({T2_SIGMA_FACTOR:g}sig)",
        ),
    }
    tab10 = plt.cm.tab10.colors

    for ax, pid in zip(axes, plazas):
        rows_plaza = [r for r in umbral_rows if r["plaza_id"] == pid]
        if not rows_plaza:
            continue

        if len(rows_plaza) == 1 or not tiene_tipo:
            u   = rows_plaza[0]
            sub = df[df["plaza_id"] == pid]["angle_norm"].values
            ax.hist(sub, bins=40, color="#95a5a6", edgecolor="white",
                    alpha=0.85, label=f"n={len(sub)}")
            for key, (color, lbl) in colores_umbral.items():
                ax.axvline(u[key], color=color, linewidth=2, linestyle="--",
                           label=f"{key}={u[key]:.1f} deg  ({lbl})")
            ax.set_title(f"Slot {pid}  -  median={u['mediana']:.1f} deg  "
                         f"sigma_r={u['sigma_r']:.1f} deg", fontsize=11)
        else:
            for i, row_u in enumerate(rows_plaza):
                t     = row_u["tipo"]
                sub_t = df[(df["plaza_id"] == pid) &
                           (df["tipo"] == t)]["angle_norm"].values
                ax.hist(sub_t, bins=40, alpha=0.6,
                        color=tab10[i % len(tab10)],
                        edgecolor="white", label=f"{t} (n={len(sub_t)})")
            row_u = select_plot_threshold_row(rows_plaza, df, int(pid))
            threshold_tipo = str(row_u.get("tipo", "_all"))
            for key, (color, lbl) in colores_umbral.items():
                ax.axvline(row_u[key], color=color, linewidth=2, linestyle="--",
                           label=f"{key}={row_u[key]:.1f} deg  ({lbl}, tipo={threshold_tipo})")
            ax.set_title(
                f"Slot {pid}  -  thresholds shown: {threshold_tipo}",
                fontsize=11,
            )

        ax.set_xlabel("Normalized angle (degrees)")
        ax.set_ylabel("Frecuencia")
        ax.legend(fontsize=8)
        ax.set_xlim(0, 90)

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, dpi=120)
    backend = plt.get_backend().lower()
    if "agg" in backend:
        plt.close(fig)
    else:
        plt.show()
    print(f"[OK] Plot saved at: {OUT_FIG}")


if __name__ == "__main__":
    main()
