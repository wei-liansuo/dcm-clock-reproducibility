"""Re-run a documented DCM-Clock-lite design on independent Sim-Pair data.

The reconstruction uses a two-resolution conditional 1D U-Net, a 200-step
cosine diffusion schedule, x0 prediction, and a mean of four 20-step DDIM draws.
The exact-model Gaussian controls reuse sim_pair_reference.py.

Example:
  python sim_pair_lite.py --output my_reconstruction --device cpu
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from sim_pair_reference import (
    LOSS_RATES,
    Settings,
    audit,
    filter_and_smooth,
    receive_probabilities,
    reference_model,
)


SCALE = np.array([100.0, 1.0], dtype=np.float64)
DIFFUSION_STEPS = 200
DDIM_STEPS = 20
DRAWS = 4
MODELS = ("kf", "rts", "transformer", "reconstructed_lite")


@dataclass(frozen=True)
class Cohort:
    target: np.ndarray
    observed: np.ndarray
    mask: np.ndarray
    loss_index: np.ndarray

    def model_arrays(self):
        batch, cycles, _ = self.target.shape
        offset_obs = np.where(self.mask, self.observed / SCALE[0], 0)
        time_index = np.broadcast_to(np.linspace(-1, 1, cycles), (batch, cycles))
        features = np.stack((offset_obs, self.mask, time_index), axis=1)
        targets = (self.target / SCALE).transpose(0, 2, 1)
        return features.astype(np.float32), targets.astype(np.float32)


def make_cohort(settings, model, count, seed):
    rng = np.random.default_rng(seed)
    a, q, p0, measurement_var = model
    loss_levels = np.repeat(np.arange(len(LOSS_RATES)), count)
    size = len(loss_levels)
    x = np.empty((size, settings.cycles, 2))
    x[:, 0, :] = rng.multivariate_normal([0.0, 0.0], p0, size)
    noise = rng.multivariate_normal([0.0, 0.0], q, (size, settings.cycles - 1))
    for t in range(1, settings.cycles):
        x[:, t, :] = x[:, t - 1, :] @ a.T + noise[:, t - 1, :]
    y = x[:, :, 0] + rng.normal(0, math.sqrt(measurement_var), (size, settings.cycles))
    uniforms = rng.uniform(size=y.shape)
    probabilities = [
        (1 - loss, *receive_probabilities(1 - loss, settings.reception_phi)[1:])
        for loss in LOSS_RATES
    ]
    p, p01, p11 = np.array(probabilities)[loss_levels].T
    mask = np.empty_like(uniforms, dtype=bool)
    mask[:, 0] = uniforms[:, 0] < p
    for t in range(1, settings.cycles):
        threshold = np.where(mask[:, t - 1], p11, p01)
        mask[:, t] = uniforms[:, t] < threshold
    return Cohort(x, y, mask, loss_levels)


class TimeBlock(nn.Module):
    def __init__(self, channels, embedding_size):
        super().__init__()
        self.norm1 = nn.GroupNorm(4, channels)
        self.norm2 = nn.GroupNorm(4, channels)
        self.conv1 = nn.Conv1d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.time_projection = nn.Linear(embedding_size, channels)
        self.activation = nn.SiLU()

    def forward(self, signal, embedding):
        h = self.conv1(self.activation(self.norm1(signal)))
        h = h + self.time_projection(embedding).unsqueeze(-1)
        h = self.conv2(self.activation(self.norm2(h)))
        return signal + h


class ConditionalUNet(nn.Module):
    def __init__(self):
        super().__init__()
        width, embed = 16, 32
        rate = torch.exp(-math.log(10000.0) * torch.arange(embed // 2) / (embed // 2))
        self.register_buffer("frequency", rate)
        self.time_mlp = nn.Sequential(nn.Linear(embed, embed), nn.SiLU(), nn.Linear(embed, embed))
        self.stem = nn.Conv1d(5, width, 3, padding=1)
        self.encoder = TimeBlock(width, embed)
        self.down = nn.Conv1d(width, width * 2, 4, stride=2, padding=1)
        self.middle = TimeBlock(width * 2, embed)
        self.up = nn.ConvTranspose1d(width * 2, width, 4, stride=2, padding=1)
        self.skip_mix = nn.Conv1d(width * 2, width, 1)
        self.decoder = TimeBlock(width, embed)
        self.head = nn.Conv1d(width, 2, 3, padding=1)

    def forward(self, noisy_state, step, condition):
        phase = step[:, None] * self.frequency[None, :]
        embedding = self.time_mlp(torch.cat((phase.sin(), phase.cos()), dim=1))
        initial = self.stem(torch.cat((noisy_state, condition), dim=1))
        skip = self.encoder(initial, embedding)
        lower = self.middle(self.down(skip), embedding)
        raised = self.up(lower)
        merged = self.skip_mix(torch.cat((skip, raised), dim=1))
        return self.head(self.decoder(merged, embedding))


class WindowTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        width = 24
        self.stem = nn.Linear(3, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=48, dropout=0.0,
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=3, enable_nested_tensor=False)
        self.head = nn.Linear(width, 2)

    def forward(self, condition):
        positions = condition.transpose(1, 2)
        return self.head(self.encoder(self.stem(positions))).transpose(1, 2)


def diffusion_schedule(device):
    grid = torch.linspace(0, 1, DIFFUSION_STEPS + 1, device=device, dtype=torch.float64)
    curve = torch.cos((grid + 0.008) / 1.008 * math.pi / 2).square()
    beta = 1 - curve[1:] / curve[:-1]
    return (1 - beta.clamp(max=0.999)).cumprod(0).float()


def forward_noise(target, choices, noise, schedule):
    alpha = schedule[choices].view(-1, 1, 1)
    return torch.sqrt(alpha) * target + torch.sqrt(1 - alpha) * noise



def fit(model_type, train, valid, schedule, epochs, batch_size, seed, device):
    torch.manual_seed(seed)
    network = model_type().to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.002, weight_decay=1e-4)
    rng = torch.Generator(device=device).manual_seed(seed + 1)
    validation_rng = torch.Generator(device=device).manual_seed(seed + 2)
    train_condition, train_target = [torch.from_numpy(a).to(device) for a in train.model_arrays()]
    valid_condition, valid_target = [torch.from_numpy(a).to(device) for a in valid.model_arrays()]
    diffusion = model_type is ConditionalUNet
    if diffusion:
        validation_steps = torch.randint(
            0, DIFFUSION_STEPS, (len(valid_target),), device=device, generator=validation_rng
        )
        validation_noise = torch.randn(valid_target.shape, device=device, generator=validation_rng)
        validation_state = forward_noise(valid_target, validation_steps, validation_noise, schedule)
    best = None
    best_loss = math.inf
    history = []
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        network.train()
        order = torch.randperm(len(train_target), device=device, generator=rng)
        for indices in order.split(batch_size):
            condition, target = train_condition[indices], train_target[indices]
            if diffusion:
                t = torch.randint(0, DIFFUSION_STEPS, (len(target),), device=device, generator=rng)
                noise = torch.randn(target.shape, device=device, generator=rng)
                prediction = network(forward_noise(target, t, noise, schedule), t, condition)
            else:
                prediction = network(condition)
            loss = (prediction - target).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), 1.0)
            optimizer.step()
        network.eval()
        with torch.inference_mode():
            if diffusion:
                prediction = network(validation_state, validation_steps, valid_condition)
            else:
                prediction = network(valid_condition)
            val_loss = float((prediction - valid_target).square().mean().item())
        if not math.isfinite(val_loss):
            raise ArithmeticError(f"Non-finite validation loss for {model_type.__name__} at epoch {epoch}")
        history.append(val_loss)
        if val_loss < best_loss:
            best_loss = val_loss
            best = {key: param.detach().cpu().clone() for key, param in network.state_dict().items()}
    network.load_state_dict(best)
    runtime = time.perf_counter() - start
    metadata = {
        "train_seed": seed,
        "validation_loss": history,
        "best_epoch": int(np.argmin(history) + 1),
        "best_validation_loss": best_loss,
        "training_seconds": runtime,
        "parameters": sum(p.numel() for p in network.parameters()),
    }
    return network, best, metadata


def sample_ddim(network, condition, schedule, rng):
    steps = np.linspace(DIFFUSION_STEPS - 1, 0, DDIM_STEPS).round().astype(int).tolist()
    n, _, cycles = condition.shape
    repeated = condition.repeat_interleave(DRAWS, dim=0)
    state = torch.randn((n * DRAWS, 2, cycles), device=condition.device, generator=rng)
    for i, step in enumerate(steps):
        t = torch.full((len(state),), step, dtype=torch.long, device=condition.device)
        estimate = network(state, t, repeated)
        if i + 1 == len(steps):
            return estimate.reshape(n, DRAWS, 2, cycles).mean(dim=1)
        alpha = schedule[step]
        next_alpha = schedule[steps[i + 1]]
        epsilon = (state - alpha.sqrt() * estimate) / (1 - alpha).sqrt()
        state = next_alpha.sqrt() * estimate + (1 - next_alpha).sqrt() * epsilon


@torch.inference_mode()
def evaluate(cohort, model, unet, transformer, schedule, device, seed):
    conditions = torch.from_numpy(cohort.model_arrays()[0]).to(device)
    rng = torch.Generator(device=device).manual_seed(seed)
    lite_values = []
    transformer_values = []
    for batch in conditions.split(48):
        lite_values.append(sample_ddim(unet, batch, schedule, rng).cpu().numpy()[:, 0, :])
        transformer_values.append(transformer(batch).cpu().numpy()[:, 0, :])
    lite_values = np.concatenate(lite_values) * SCALE[0]
    transformer_values = np.concatenate(transformer_values) * SCALE[0]
    kf = np.empty_like(cohort.observed)
    rts = np.empty_like(cohort.observed)
    exact_variance = np.empty_like(cohort.observed)
    for i, (values, mask) in enumerate(zip(cohort.observed, cohort.mask)):
        f, _, s, cov = filter_and_smooth(values, mask, *model)
        kf[i], rts[i] = f[:, 0], s[:, 0]
        exact_variance[i] = cov[:, 0, 0]
    return {"kf": kf, "rts": rts, "transformer": transformer_values, "reconstructed_lite": lite_values}, exact_variance


def scores(cohort, predictions, variance):
    outputs = {}
    for i, loss in enumerate(LOSS_RATES):
        ii = cohort.loss_index == i
        alpha = cohort.target[ii, :, 0]
        diff = {name: prediction[ii] - alpha for name, prediction in predictions.items()}
        entry = {
            name: {
                "rmse_us": float(np.sqrt(np.mean(errors**2))),
                "mae_us": float(np.mean(np.abs(errors))),
            }
            for name, errors in diff.items()
        }
        widths = 1.959963984540054 * np.sqrt(variance[ii])
        entry["exact_rts_variance_rmse_equivalent_us"] = float(np.sqrt(variance[ii].mean()))
        entry["rts_nominal_95_coverage"] = float(np.mean(np.abs(diff["rts"]) <= widths))
        entry["rts_nominal_95_mean_width_us"] = float(2 * widths.mean())
        entry["actual_loss"] = float(1 - np.mean(cohort.mask[ii]))
        outputs[str(loss)] = entry
    return outputs


def summarize(runs):
    summary = {}
    for loss in LOSS_RATES:
        conditions = [run["condition_scores"][str(loss)] for run in runs]
        values = {name: np.array([c[name]["rmse_us"] for c in conditions]) for name in MODELS}
        stats = {
            name: {
                "mean_rmse_us": float(v.mean()),
                "sd_rmse_us": float(v.std(ddof=1)) if len(v) > 1 else None,
            }
            for name, v in values.items()
        }
        target = values["reconstructed_lite"]
        for name in ("rts", "transformer"):
            delta = target - values[name]
            stats[f"lite_minus_{name}"] = {
                "individual_paired_differences_us": delta.tolist(),
                "mean_us": float(delta.mean()),
            }
        summary[str(loss)] = stats
    return summary



def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_trial(k, args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    settings = Settings()
    model = reference_model(settings)
    device = torch.device(args.device)
    schedule = diffusion_schedule(device)
    out = args.output
    seeds = [int(s) for s in np.random.SeedSequence([args.seed, k]).generate_state(6)]
    print(f"Trial {k + 1}/{args.runs} started", flush=True)
    train = make_cohort(settings, model, args.train_per_loss, seeds[0])
    validation = make_cohort(settings, model, args.val_per_loss, seeds[1])
    test = make_cohort(settings, model, args.test_per_loss, seeds[2])
    unet, unet_state, lite_fit = fit(
        ConditionalUNet, train, validation, schedule, args.epochs, args.batch_size, seeds[3], device,
    )
    print(f"Trial {k+1} U-Net fitted in {lite_fit['training_seconds']:.1f} s", flush=True)
    comparator, transformer_state, tf_fit = fit(
        WindowTransformer, train, validation, schedule, args.epochs, args.batch_size, seeds[4], device,
    )
    print(f"Trial {k+1} Transformer fitted in {tf_fit['training_seconds']:.1f} s", flush=True)
    predictions, variance = evaluate(test, model, unet, comparator, schedule, device, seeds[5])
    assert all(val.shape == test.observed.shape and np.isfinite(val).all() for val in predictions.values())
    run_scores = scores(test, predictions, variance)
    torch.save({"unet": unet_state, "transformer": transformer_state}, out / f"trial_{k+1}_weights.pt")
    np.savez_compressed(
        out / f"trial_{k+1}_predictions.npz",
        target=test.target,
        observed_us=np.where(test.mask, test.observed, 0),
        received=test.mask,
        loss_index=test.loss_index,
        rts_offset_variance_us2=variance,
        **predictions,
    )
    item = {
        "trial": k + 1, "seeds": dict(zip(("train", "val", "test", "lite_fit", "tf_fit", "ddim"), seeds)),
        "lite_fit": lite_fit, "transformer_fit": tf_fit,
        "condition_scores": run_scores,
    }
    save_json(out / f"trial_{k+1}_scores.json", item)
    s70 = run_scores["0.7"]
    print(f"Trial {k+1} 70% loss offset RMSE (us): " + ", ".join(f"{m} {s70[m]['rmse_us']:.2f}" for m in MODELS), flush=True)
    return item


def run(args):
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    if args.device == "cuda" and args.workers > 1:
        raise ValueError("Use one worker for a single CUDA device.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(args.device)
    settings = Settings()
    model = reference_model(settings)
    audit_result = audit(settings, model)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "scope": "New Sim-Pair Gaussian study using a reconstruction of the documented lite design.",
        "target": "Clock offset in microseconds over 64 cycles. Learned models also fit fractional skew in ppm.",
        "conditional_inputs": "Received offset measurements, reception mask, and cycle index. RTS and KF know the Gaussian generating parameters.",
        "configuration": {
            key: value for key, value in vars(args).items() if key != "output"
        },
        "settings": asdict(settings) | {"reception_logit_noise_std": 0.0},
        "measurement_variance_us2": model[-1],
        "diffusion": {
            "steps": DIFFUSION_STEPS, "ddim_steps": DDIM_STEPS, "draws_per_window": DRAWS,
            "schedule": "cosine with 0.008 offset and beta capped at 0.999",
            "x0_prediction": True, "condition_input_channels": 3,
            "two_resolution_unet_widths": [16, 32],
        },
        "transformer": {"layers": 3, "d_model": 24, "heads": 4, "ffn": 48},
        "training": {
            "optimizer": "AdamW", "learning_rate": 0.002, "weight_decay": 0.0001,
            "gradient_norm_limit": 1.0, "selection": "minimum held-out validation MSE per model",
            "target_normalization_offset_us_skew_ppm": SCALE.tolist(),
        },
        "loss_rates": LOSS_RATES,
        "independence": "Distinct generated training, validation, and test cohorts for each trial. Methods share the held-out conditions within each trial.",
        "runtime": {
            "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else platform.processor(),
        },
        "audit": audit_result,
    }
    save_json(out / "protocol.json", protocol)
    if args.workers == 1:
        runs = [run_trial(k, args) for k in range(args.runs)]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run_trial, k, args) for k in range(args.runs)]
            runs = [job.result() for job in jobs]
    summary = {"completed_trials": len(runs), "rmse_across_trials": summarize(runs)}
    save_json(out / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--train-per-loss", type=int, default=192)
    parser.add_argument("--val-per-loss", type=int, default=32)
    parser.add_argument("--test-per-loss", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()
    quantities = (args.runs, args.epochs, args.batch_size, args.threads, args.workers, args.train_per_loss, args.val_per_loss, args.test_per_loss)
    if min(quantities) < 1 or args.seed < 0:
        parser.error("Run settings must be positive, and the seed must be nonnegative.")
    run(args)


if __name__ == "__main__":
    main()


