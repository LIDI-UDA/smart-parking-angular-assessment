# Evaluation protocol and results

## Protocol

* **Sample.** 80 images (226 vehicles) selected from the two cameras; 222 vehicles have a majority label.
* **Raters.** Three raters: two members of the research laboratory (LIDI) and one final-year Computer Science student,
  all familiar with the parking regulations of the campus. They work through a web application that shows each image with
  the parking ROI and numbered vehicles. Raters are therefore not independent of the authors' institution.
* **Guidelines given to the raters.** Properly Parked: correctly inside the slot. Irregularly Parked: inside the slot with
  a noticeable angular deviation. Improperly Parked: outside the limits of any valid slot.
* **Ground truth.** Majority vote (at least two of three). Four vehicles without a majority are excluded (226 → 222).
* **Metrics.** Accuracy with Wilson interval, per-class precision/recall/F1, weighted Cohen's κ (prototype vs. majority),
  Fleiss' κ (among raters), and the binary screen *Improperly Parked vs. rest*.

## Results

Confusion matrix (rows: majority label; columns: prototype), `results/confusion_matrix.csv`:

| | Properly | Irregularly | Improperly |
|---|---|---|---|
| Properly (181) | 161 | 15 | 5 |
| Irregularly (29) | 13 | 12 | 4 |
| Improperly (12) | 1 | 0 | 11 |

Overall accuracy 184/222 = 82.88 % (Wilson 95 % CI 77.4–87.3). Per-class metrics are in `results/per_class_metrics.csv`;
slot-specific parameters in `results/slot_thresholds.csv`.

## Caveats

* The raters' *Improperly Parked* means "outside any valid slot", whereas the prototype's angular *Improperly Parked*
  means a large deviation from the habitual pose inside the slot. The high recall of this class therefore mostly reflects the
  spatial rule, and the angular class itself is not validated.
* Agreement among raters is only fair (Fleiss' κ = 0.31; 0.37 for Camera 1 and 0.23 for Camera 2).
* Calibration and evaluation use the same recording period (no temporal hold-out).
* Pairwise rater-rater and rater-prototype coefficients were not computed.
