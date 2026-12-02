"""Independent Sim-Pair Gaussian reference based on the settings printed in the manuscript.

Run with Python 3 and NumPy:
    python sim_pair_reference.py --trials 256 --seed 20261129 --output results.json

The finite-window results use newly generated trajectories and explicit initial conditions.
The scalar steady-state calculation checks the printed theoretical column of Table 7.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


LOSS_RATES = (0.10, 0.30, 0.50, 0.70)
PRINTED_SQRT_BOUND_US = (35.48, 39.00, 44.27, 53.66)
NORMAL_95 = 1.959963984540054


@dataclass(frozen=True)
class Settings:
    cycles: int = 64
    cycle_seconds: float = 1.0
    clock_noise_s_inverse: float = 7.5e-15
    sound_speed_m_s: float = 1500.0
    radial_speed_std_m_s: float = 0.3
    other_delay_std_us: float = 10.0
    timestamp_noise_std_us: float = 5.0
    reception_phi: float = 0.7
    initial_offset_std_us: float = 100.0
    initial_fractional_skew_std_ppm: float = 1.0


def reference_model(settings: Settings):
    dt = settings.cycle_seconds
    transition = np.array([[1.0, dt], [0.0, 1.0]])
    # In μs and ppm coordinates, both original state components are scaled by 10^6.
    process_cov = 1e12 * settings.clock_noise_s_inverse * np.array(
        [[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]
    )
    prior_cov = np.diag(
        [settings.initial_offset_std_us**2, settings.initial_fractional_skew_std_ppm**2]
    )
    motion_delay_std_us = 1e6 * dt * settings.radial_speed_std_m_s / settings.sound_speed_m_s
    meas_var = (
        motion_delay_std_us**2 + settings.other_delay_std_us**2 + settings.timestamp_noise_std_us**2
    )
    return transition, process_cov, prior_cov, meas_var


def receive_probabilities(p: float, phi: float) -> tuple[float, float, float]:
    """Find logistic intercept and transition probabilities with stationary reception p."""
    lo, hi = -32.0, 32.0
    for _ in range(80):
        mu = (lo + hi) / 2
        p01 = 1 / (1 + math.exp(-(mu - phi)))
        p11 = 1 / (1 + math.exp(-(mu + phi)))
        stationary = p01 / (1 - p11 + p01)
        if stationary < p:
            lo = mu
        else:
            hi = mu
    return mu, p01, p11


def make_mask(uniforms: np.ndarray, p: float, p01: float, p11: float) -> np.ndarray:
    received = np.empty(len(uniforms), dtype=bool)
    received[0] = uniforms[0] < p
    for t in range(1, len(received)):
        threshold = p11 if received[t - 1] else p01
        received[t] = uniforms[t] < threshold
    return received


def simulate_states(rng, cycles, transition, process_cov, prior_cov, meas_var):
    x = np.empty((cycles, 2))
    x[0] = rng.multivariate_normal(np.zeros(2), prior_cov)
    disturbances = rng.multivariate_normal(np.zeros(2), process_cov, size=cycles - 1)
    for t, noise in enumerate(disturbances, start=1):
        x[t] = transition @ x[t - 1] + noise
    values = x[:, 0] + rng.normal(0.0, math.sqrt(meas_var), cycles)
    return x, values


def filter_and_smooth(values, received, transition, process_cov, prior_cov, meas_var):
    count = len(values)
    filtered = np.empty((count, 2))
    predicted = np.empty_like(filtered)
    filt_cov = np.empty((count, 2, 2))
    pred_cov = np.empty_like(filt_cov)
    predicted[0] = 0.0
    pred_cov[0] = prior_cov
    for t in range(count):
        if t:
            predicted[t] = transition @ filtered[t - 1]
            pred_cov[t] = transition @ filt_cov[t - 1] @ transition.T + process_cov
        filtered[t] = predicted[t]
        filt_cov[t] = pred_cov[t]
        if received[t]:
            column = pred_cov[t, :, 0]
            total_variance = pred_cov[t, 0, 0] + meas_var
            filtered[t] += column * (values[t] - predicted[t, 0]) / total_variance
            filt_cov[t] -= np.outer(column, column) / total_variance
    smoothed, smooth_cov = filtered.copy(), filt_cov.copy()
    for t in range(count - 2, -1, -1):
        gain = np.linalg.solve(pred_cov[t + 1], transition @ filt_cov[t]).T
        smoothed[t] += gain @ (smoothed[t + 1] - predicted[t + 1])
        smooth_cov[t] += gain @ (smooth_cov[t + 1] - pred_cov[t + 1]) @ gain.T
    return filtered, filt_cov, smoothed, smooth_cov


def batch_reference(values, received, transition, process_cov, prior_cov, meas_var):
    """Condition a stacked Gaussian trajectory directly on observed offset rows."""
    count = len(values)
    covariance = np.zeros((2 * count, 2 * count))
    covariance[:2, :2] = prior_cov
    for k in range(2, 2 * count, 2):
        covariance[k:k+2, :k] = transition @ covariance[k-2:k, :k]
        covariance[:k, k:k+2] = covariance[k:k+2, :k].T
        covariance[k:k+2, k:k+2] = (
            transition @ covariance[k-2:k, k-2:k] @ transition.T + process_cov
        )
    observed_indices = 2 * np.flatnonzero(received)
    mean = np.zeros(2 * count)
    if len(observed_indices):
        cross = covariance[:, observed_indices]
        observed_cov = covariance[np.ix_(observed_indices, observed_indices)]
        observed_cov += meas_var * np.eye(len(observed_indices))
        mean = cross @ np.linalg.solve(observed_cov, values[received])
        covariance -= cross @ np.linalg.solve(observed_cov, cross.T)
    marginals = np.stack([covariance[k:k+2, k:k+2] for k in range(0, 2 * count, 2)])
    return mean.reshape(count, 2), marginals


def steady_state_lower_bound(p, transition, process_cov, prior_cov, meas_var):
    """Use Eq. (12) in covariance form for the scalar expected-information benchmark."""
    covariance = prior_cov.copy()
    for _ in range(5000):
        pred_cov = transition @ covariance @ transition.T + process_cov
        column = pred_cov[:, 0]
        covariance = pred_cov - np.outer(column, column) / (pred_cov[0, 0] + meas_var / p)
    return math.sqrt(covariance[0, 0])


def audit(settings, model):
    rng = np.random.default_rng(76)
    _, values = simulate_states(rng, settings.cycles, *model)
    masks = [
        np.zeros(settings.cycles, dtype=bool),
        np.ones(settings.cycles, dtype=bool),
        rng.uniform(size=settings.cycles) < 0.35,
    ]
    max_mean_diff = max_cov_diff = 0.0
    for received in masks:
        _, filt_cov, means, covs = filter_and_smooth(values, received, *model)
        batch_means, batch_covs = batch_reference(values, received, *model)
        np.testing.assert_allclose(means, batch_means, rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(covs, batch_covs, rtol=1e-10, atol=1e-8)
        assert np.linalg.eigvalsh(filt_cov - covs).min() >= -1e-8
        max_mean_diff = max(max_mean_diff, float(np.max(np.abs(means - batch_means))))
        max_cov_diff = max(max_cov_diff, float(np.max(np.abs(covs - batch_covs))))
    bounds = [steady_state_lower_bound(1 - loss, *model) for loss in LOSS_RATES]
    if tuple(round(x, 2) for x in bounds) != PRINTED_SQRT_BOUND_US:
        raise ArithmeticError(f"Unexpected square-root bounds: {bounds}")
    return {
        "rts_batch_tested_masks": ["no reception", "full reception", "random reception"],
        "max_rts_batch_mean_difference": max_mean_diff,
        "max_rts_batch_covariance_difference": max_cov_diff,
        "computed_scalar_filtering_bound_us": dict(zip(map(str, LOSS_RATES), bounds)),
        "printed_scalar_filtering_bound_us": dict(zip(map(str, LOSS_RATES), PRINTED_SQRT_BOUND_US)),
    }


def trial_metrics(x, means, covariances):
    errors = means[:, 0] - x[:, 0]
    variances = covariances[:, 0, 0]
    return {
        "rmse_us": float(np.sqrt(np.mean(errors**2))),
        "average_offset_variance_us2": float(np.mean(variances)),
        "coverage_95": float(np.mean(np.abs(errors) <= NORMAL_95 * np.sqrt(variances))),
    }



def summarize(trials, bootstrap_rng):
    result = {}
    for method in ("kf", "rts"):
        rmses = np.array([trial[method]["rmse_us"] for trial in trials])
        variances = [trial[method]["average_offset_variance_us2"] for trial in trials]
        coverage = [trial[method]["coverage_95"] for trial in trials]
        result[method] = {
            "mean_trial_rmse_us": float(rmses.mean()),
            "sd_trial_rmse_us": float(rmses.std(ddof=1)),
            "pooled_rmse_us": float(np.sqrt(np.mean(rmses**2))),
            "sqrt_mean_posterior_variance_us": float(np.sqrt(np.mean(variances))),
            "mean_coverage_95": float(np.mean(coverage)),
        }
    paired_gain = np.array([t["kf"]["rmse_us"] - t["rts"]["rmse_us"] for t in trials])
    indices = bootstrap_rng.integers(0, len(trials), size=(2000, len(trials)))
    interval = np.quantile(paired_gain[indices].mean(axis=1), [0.025, 0.975])
    result["mean_actual_loss"] = float(np.mean([t["actual_loss"] for t in trials]))
    result["mean_paired_kf_minus_rts_rmse_us"] = float(paired_gain.mean())
    result["paired_bootstrap_95_interval_us"] = interval.tolist()
    return result


def run(count, seed):
    settings = Settings()
    model = reference_model(settings)
    checks = audit(settings, model)
    probabilities = {}
    for loss in LOSS_RATES:
        p = 1 - loss
        mu, p01, p11 = receive_probabilities(p, settings.reception_phi)
        probabilities[loss] = (p, mu, p01, p11)
    per_loss = {loss: [] for loss in LOSS_RATES}
    for index in range(count):
        trial_seed = seed + index
        rng = np.random.default_rng(trial_seed)
        x, values = simulate_states(rng, settings.cycles, *model)
        loss_uniforms = rng.uniform(size=settings.cycles)
        for loss, (p, _, p01, p11) in probabilities.items():
            received = make_mask(loss_uniforms, p, p01, p11)
            x_kf, cov_kf, x_rts, cov_rts = filter_and_smooth(values, received, *model)
            per_loss[loss].append(
                {
                    "seed": trial_seed,
                    "n_received": int(received.sum()),
                    "actual_loss": float(1 - received.mean()),
                    "kf": trial_metrics(x, x_kf, cov_kf),
                    "rts": trial_metrics(x, x_rts, cov_rts),
                }
            )
    bootstrap_rng = np.random.default_rng(np.random.SeedSequence([seed, 92833]))
    conditions = {}
    for loss in LOSS_RATES:
        p, mu, p01, p11 = probabilities[loss]
        trials = per_loss[loss]
        conditions[str(loss)] = {
            "target_reception": p,
            "reception_logit_intercept": mu,
            "p_receive_after_loss": p01,
            "p_receive_after_reception": p11,
            "summary": summarize(trials, bootstrap_rng),
            "trials": trials,
        }
    return {
        "experiment": "Independent Gaussian reconstruction of the Sim-Pair reference",
        "manuscript_id": "RINENG-D-26-24982",
        "scope": (
            "New synthetic trials using the scalar measurement row [1, 0] from Section 5.10 "
            "and Table 1 settings. The initial prior and zero logit perturbation are declared "
            "choices for this reconstruction. DCM-Clock and field data were outside this experiment."
        ),
        "time_information": {
            "kf": "Causal filter uses observations through each scored cycle.",
            "rts": "Fixed-interval smoother uses received observations throughout the same window.",
        },
        "paired_summary": (
            "RMSE means and standard deviations are calculated across independent synthetic "
            "trajectories. The interval resamples whole trajectories for the paired RMSE difference."
        ),
        "offset_target": "Offset in microseconds at every cycle of the window",
        "trials_per_condition": count,
        "seed_first": seed,
        "seed_last": seed + count - 1,
        "numpy_version": np.__version__,
        "settings": {**asdict(settings), "reception_logit_noise_std": 0.0},
        "received_measurement_variance_us2": model[-1],
        "audit": checks,
        "conditions": conditions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=256, help="Independent synthetic trajectories per condition")
    parser.add_argument("--seed", type=int, default=20261129, help="First synthetic trajectory seed")
    parser.add_argument("--output", type=Path, default=Path("results.json"), help="JSON result path")
    args = parser.parse_args()
    if args.trials < 2:
        parser.error("--trials must be at least 2")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    result = run(args.trials, args.seed)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for loss in LOSS_RATES:
        s = result["conditions"][str(loss)]["summary"]
        kf, rts = s["kf"], s["rts"]
        lo, hi = s["paired_bootstrap_95_interval_us"]
        print(
            f"{loss:.0%} loss: KF {kf['mean_trial_rmse_us']:.2f} +/- "
            f"{kf['sd_trial_rmse_us']:.2f} us, RTS {rts['mean_trial_rmse_us']:.2f} +/- "
            f"{rts['sd_trial_rmse_us']:.2f} us, paired gain 95% interval [{lo:.2f}, {hi:.2f}] us"
        )
    print("RTS matches direct Gaussian conditioning. The scalar Table 7 bound check passed.")
    print(args.output)


if __name__ == "__main__":
    main()


