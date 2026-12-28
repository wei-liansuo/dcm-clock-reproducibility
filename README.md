# DCM-Clock reproducibility materials

## Reproduce the revised results

This checkout contains both the original benchmark archive and the R2 additions. It includes a compact sequence DiT comparison, a second OpenSwarm recording date, the paired RMSE contrasts and the Gaussian covariance checks. The [reported tables and figure](reported/) are ready to inspect.

Download the repository using **Code → Download ZIP** or clone it. Open the extracted folder containing `rebuild_tables.py`. With Python 3.10 or later and NumPy and Matplotlib installed, run

```sh
python rebuild_tables.py
```

The script checks the input files and writes Tables 3–9, Fig. 1 and the supplementary comparisons to `results/`. This calculation uses archived predictions and requires no model training. [Detailed instructions](README_R2.md) also explain how to replay the five fitted DiT checkpoints and reproduce the April experiment.

If you already have the [original fixed archive](https://github.com/wei-liansuo/dcm-clock-reproducibility/tree/ff2cb08f427781395a9c0d12a87b541ef6408675), you can instead download [04_R2_Supplement.zip](04_R2_Supplement.zip) and unpack it into that archive's root. The current checkout already includes those files.

The SHA-256 digest of the standalone supplement is `1077396a81a98318d897009c11d914f797c147d4762f22af03e089069e23b724`. The files listed in [SHA256SUMS](SHA256SUMS) and [R2_SHA256SUMS](R2_SHA256SUMS) cover the original and additional inputs, respectively.

## What the results measure

Synthetic offset errors are in microseconds. The OpenSwarm measurements are withheld logger residuals in milliseconds. March and April contributed 16 and 15 held-out windows, respectively. The five repeats within a date use the same windows. Absolute underwater clock accuracy would require an independent timing reference. The source data are from [Ingeniarius, Lda, OpenSwarm PoC 3, v1](https://doi.org/10.5281/zenodo.20379242), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only timestamp columns and associated identifiers were extracted.

## Original benchmark

The archive records five independent fits and held-out cohorts for the synthetic Gaussian and stress cases. Every estimator uses the same held-out inputs within a run and scenario. The two test-only mask conditions share the stress 50% trajectories and candidate observations with the Markov condition.

The run used Windows, Python 3.12.10, NumPy 2.1.1 and PyTorch 2.11.0+cpu on an AMD Ryzen 7 5800H, with one PyTorch thread per worker. Run these commands from the extracted directory with new output directories.

    python experiment.py --output replay_simulation --workers 5
    python summarize.py replay_simulation
    python extra_diagnostics.py --evidence replay_simulation --output replay_diagnostics
    python verify_proxy.py replay_simulation replay_diagnostics/proxy_error.json

The same scoring can be recomputed from the archived arrays with python summarize.py replacement_evidence. The protocol gives the scenario settings and software versions. The score records include fit wall times, validation losses, parameter totals, chosen epochs and seeds. Fitted parameters are state dictionaries that can be loaded with weights_only=True. Each NPZ contains the clock state in offset μs and skew ppm, retained timestamp readings in μs, mask, side channels, group indices, estimates, predictive spreads and policy inputs. Missing timestamps are stored as zero along with their mask. Intervention arrays are scored at stress 30% and 70%.

The simulation summary uses means and sample standard deviations of pooled per-run metrics. Paired effects are computed from within-run differences. The exploratory t intervals use four degrees of freedom. Exact two-sided sign tests use non-tied pairs. The diagnostics record five checkpoint replays, threshold perturbations, the mask-conditioned variance sweep, and the labeled pilot-error comparison.

### March logger assay

The timestamp-only input is extracted from the March archive in the OpenSwarm PoC 3 deposit, Ingeniarius, Lda, version v1, DOI 10.5281/zenodo.20379242, CC BY 4.0. The timestamp metadata records the original member names, source byte ranges and their SHA-256 values. The primary source and full archive metadata are at https://doi.org/10.5281/zenodo.20379242.

The extract uses the first 512 complete CSV rows from each of usv1, usv2 and usv3 and retains the source row index, ROS timestamp and mesh timestamp. Consumers with the full March ZIP can re-extract the timestamp table.

    python extract_field.py --archive 2026_03_04_datasets.zip --output reextracted_timestamps.csv
    python field_experiment.py --timestamps field_timestamps.csv --weights replacement_evidence --output replay_field

The field assay scores recorded elapsed-time residuals at artificially withheld rows, in milliseconds. The first two complete 64-record blocks per logger set the background, scaling and smoother parameters. Sixteen disjoint windows are held out. Five mask/checkpoint repeats give variation on these same windows. Absolute clock accuracy requires a paired independent time reference.

SHA256SUMS lists hashes for the archived source and evidence files.
