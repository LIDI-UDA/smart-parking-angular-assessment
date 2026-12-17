# Reproducibility notes

* **Environment.** `requirements.txt` pins the versions used (PyTorch 2.9.1, Ultralytics 8.4.8, scikit-learn 1.7.2,
  Shapely 2.1.2). Hardware: server with three NVIDIA RTX A4000 GPUs (16 GB each).
* **Determinism.** The plate sample used for the PCA axis (at most 600 plate centroids per slot) is random. Fixing the seed
  makes the thresholds reproducible; with different seeds the class shares changed by up to about 1.3 percentage points,
  while the PCA axis of each slot varied by less than 0.3°.
* **Slot structure.** With the settings in `config/defaults.yaml` the DBSCAN stages recover six slots (Camera 1) and eight
  slots (Camera 2); the agreement with the exported labels is exact.
* **Sampling.** One frame per minute (1 of 1,500 frames at 25 FPS). Within a parking episode, consecutive frames are strongly
  dependent; confidence intervals for shares should therefore resample episodes, not frames.
* **Not measured.** Per-frame latency and throughput.
* **Sensitivity.** Class shares depend on the multipliers of the thresholds (1.35 and 3.0); they are a policy choice.
