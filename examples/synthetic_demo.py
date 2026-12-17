"""Synthetic demonstration of the angular-grading stage (no real data required).

It reproduces, on simulated centroids, the last three steps of the pipeline described in the manuscript:
  (1) PCA reference axis of a slot, fitted on vehicle centroids and a sample of plate centroids;
  (2) angular deviation theta_n between w = c_plate - c_slot (historical slot centroid) and the PCA axis,
      folded to [0, 90] degrees;
  (3) slot-specific MAD thresholds T1 = median + 1.35 sigma_r and T2 = median + 3 sigma_r,
      with sigma_r = 1.4826 * MAD, and the resulting three-class grading.

Usage:  python examples/synthetic_demo.py
Only numpy and pandas are required.
"""
import numpy as np
import pandas as pd

K1, K2 = 1.35, 3.0          # threshold multipliers (Section 3 of the manuscript)
MAX_PLATES_PER_SLOT = 600   # plate sample used to fit the PCA axis
CLASSES = ["Properly Parked", "Irregularly Parked", "Improperly Parked (angular)"]


def pca_axis(points: np.ndarray) -> np.ndarray:
    """First principal direction (unit vector, y component >= 0 to remove the sign ambiguity)."""
    _, _, vt = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    v = vt[0]
    return -v if v[1] < 0 else v


def fold_angle(deg: np.ndarray) -> np.ndarray:
    """Fold any angle to [0, 90] degrees."""
    a = np.abs(deg) % 180.0
    return np.minimum(a, 180.0 - a)


def theta(plates: np.ndarray, c_slot: np.ndarray, axis: np.ndarray) -> np.ndarray:
    w = plates - c_slot
    cos = (w @ axis) / (np.linalg.norm(w, axis=1) * np.linalg.norm(axis) + 1e-12)
    return fold_angle(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def simulate_slot(rng, centre, n=800, lateral_sd=6.0, depth_sd=40.0, outlier_frac=0.06):
    """Vehicles park along a mostly vertical axis; a few park visibly skewed."""
    pts = np.column_stack([rng.normal(0, lateral_sd, n), rng.normal(0, depth_sd, n)])
    skew = rng.random(n) < outlier_frac
    pts[skew, 0] += rng.normal(0, 45, skew.sum())
    return pts + centre


def main(seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    rows = []
    for slot, centre in enumerate([np.array([300.0, 500.0]), np.array([520.0, 480.0])], start=1):
        vehicles = simulate_slot(rng, centre)
        plates = vehicles + rng.normal(0, 2.0, vehicles.shape)           # plate near the vehicle centre
        c_slot = vehicles.mean(axis=0)                                    # historical slot centroid
        sample = plates[rng.choice(len(plates), min(MAX_PLATES_PER_SLOT, len(plates)), replace=False)]
        axis = pca_axis(np.vstack([vehicles, sample]))
        th = theta(plates, c_slot, axis)
        med = np.median(th)
        mad = np.median(np.abs(th - med))
        sigma_r = 1.4826 * mad
        t1, t2 = med + K1 * sigma_r, med + K2 * sigma_r
        cls = np.where(th <= t1, 0, np.where(th <= t2, 1, 2))
        share = np.bincount(cls, minlength=3) / len(cls) * 100
        rows.append(dict(slot=slot, median=med, MAD=mad, T1=t1, T2=t2, **{c: s for c, s in zip(CLASSES, share)}))
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print("\nThresholds are relative: they flag departures from the habitual pose of each slot.")


if __name__ == "__main__":
    main()
