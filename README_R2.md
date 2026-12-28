# R2 supplement for DCM-Clock

**Rebuild Tables 3–9 and Fig. 1 from archived predictions.** Download the [fixed base repository](https://github.com/wei-liansuo/dcm-clock-reproducibility/tree/ff2cb08f427781395a9c0d12a87b541ef6408675). Its full commit is `ff2cb08f427781395a9c0d12a87b541ef6408675`. Unpack this supplement into that directory so that `rebuild_tables.py`, `additions.py`, `sim_pair_reference.py`, `SHA256SUMS` and `R2_SHA256SUMS` sit together. Use Python 3.10+ with NumPy and Matplotlib. From that directory run

```sh
python rebuild_tables.py
```

The command verifies the source data it reads, creates `results/` and scores the R1 and R2 arrays. Use `--out another_directory` to change the output location. The copies in `reported/` are for comparison. Table 3 includes the adapted DiT and Table 9 covers both recording dates. The base archive contains the training protocol, original data and original checkpoints. This supplement adds no replacement to the base files. It also works with the unmodified local R1 archive named `07_Reproducibility_Materials.zip` after extraction.

## Paired clock benchmark

- Each of five held-out synthetic cohorts has 48 windows of 64 cycles per condition. The models are paired within each run. A run contributes a pooled offset RMSE in microseconds to the five-run mean. Table 3 gives the sample SD. Positive paired differences favor the method being subtracted.
- The 95% intervals use five paired differences and the Student quantile with four degrees of freedom. They are exploratory and unadjusted for multiplicity. The exact sign test counts nonzero signs. `Paired_stress70.csv` and `Paired_stress70_summary.csv` compare DCM-Clock with robust RTS. `Adaptive_stress50_exploratory.csv` reports matched call budgets on the three stress masks. The fixed comparator in this analysis uses the rounded average call count for each condition and run. It differs from the standard 20-step estimator of Table 8.
- The additional DiT is a small time-series implementation inspired by the [adaptive layer normalization design of Peebles and Xie (ICCV 2023)](https://doi.org/10.1109/ICCV51070.2023.00387). Its two attention blocks take one cycle per token, width 20, four attention heads, width 80 MLP and step-dependent modulation initialized to zero. The input stacks the two noised coordinates and the five shared conditioning channels. This is an adaptation to the clock task. It does not use image weights or claim to reproduce an image model's benchmark.
- `train_dit.py` verifies the simulated test arrays against the base archive and uses the base training loop with its model class set to the sequence DiT in each worker. The same random streams are used for data, diffusion training perturbations, validation perturbations and initial draws. Log files under `dit_evidence/` preserve seeds, the full validation histories and chosen epochs. Stored arrays contain the mean of eight draws per cycle. `DiT_paired.csv` includes all eight primary conditions and two test-only masks.
- For each of the four Gaussian loss rates, `Gaussian_excess.csv` reports the squared distance between the mean DCM-Clock estimate and the conditional mean from RTS. This measures the conditional excess for a fixed estimate. The empirical MSE gap in Table 4 uses the sampled trajectory as its target.
- `Analytic_checks.json` gives four equal-count mask calculations. The update in Eq. (11a) is checked against direct Gaussian conditioning for each of the 32 possible added observations per mask. The operation count covers linear maps, convolution taps and attention products, including padded convolution taps and all transposed-convolution contributions before cropping. It excludes pointwise activations, normalization, the diffusion schedule arithmetic, memory traffic, acquisition, data transfer and the adaptive pilot. Conditioning is computed once per window. The FP32 weight size excludes activations and buffers. Device power is unmeasured.

## Separate April logger test

Source of both dates: Ingeniarius, Lda, *PoC 3 – Synchronized USV Hydrophone Dataset for Ocean Noise Pollution Monitoring (Trials 1 & 2)*, v1, [Zenodo](https://doi.org/10.5281/zenodo.20379242), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We extracted only the two clock columns, logger identifiers and one-based data-row numbers from the named CSV files. The measured quantity is ROS elapsed time minus SmartMesh elapsed time after an affine correction. These logs contain no independent ground truth for absolute underwater clock error.

The March inputs are in the base archive. The supplement contains `april_timestamps.csv` and the member names and byte-range hashes in `april_timestamps.json`. Each of the three first April logger CSVs contributed its first 512 complete rows. A discontinuity after row 1 starts a new segment for every logger. Rows 2–129 calibrate each April logger. Rows 130–449 supply its five complete test windows. Segments with fewer than 64 remaining records are discarded. No April clock labels enter neural training. The original five simulation checkpoints were used with the same preprocessing and seed rule as for March. The five repeats share the same windows within each acquisition. Independent date-specific calibration is required. Table 9 reports hidden-row RMSE in milliseconds. The April figures describe the same platform family on a different date.

## Optional model replay and refitting

These commands use the CPU environment of the base simulation, Python 3.12.10, NumPy 2.1.1 and PyTorch 2.11.0+cpu. Minor numerical differences across software versions and devices are possible. From the combined directory run any of the following individual commands. Output folders for new fits or new scoring runs must be new paths.

```sh
python train_dit.py --out dit_evidence --replay --workers 3
python train_dit.py --out dit_refit --workers 4
python field_experiment.py --timestamps april_timestamps.csv --weights replacement_evidence --output april_replay
```

To verify the timestamp extraction from the separately downloaded full April archive, run

```sh
python extract_april.py --archive 2026_04_20_datasets.zip --output reextracted_april.csv
```

The R1 training workflow is in `REPRODUCE.md`. The new input manifest `R2_SHA256SUMS` covers the supplied April data, DiT evidence and supplementary scripts. Keep those files unchanged for the integrity check. The scoring command uses only numeric predictions and labels and does not load model weights.
