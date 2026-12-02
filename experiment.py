
"""Reproduce the replacement single-link clock benchmarks and component comparisons.

The Gaussian and stress experiments have synthetic clock-state targets. Their
observations are paired across methods. See REPRODUCE.md for archive details.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import platform
import time

import numpy as np
import torch
from torch import nn

from sim_pair_reference import (
    LOSS_RATES, Settings, audit, filter_and_smooth, receive_probabilities,
    reference_model, steady_state_lower_bound,
)
from sim_pair_lite import TimeBlock, diffusion_schedule, forward_noise

SETTINGS = Settings()
SCALE = np.array([100.0, 1.0])
N_STEPS = 200
FIXED_STEPS = 20
DRAWS = 8
INTERVAL_Z = 1.959963984540054
SPEED_TO_US = 1e6 * SETTINGS.cycle_seconds / SETTINGS.sound_speed_m_s
JUMP_PROBABILITY, JUMP_SD = .60, 250.0
OUTLIER_PROBABILITY, OUTLIER_SD = .10, 350.0
ANCHORS = (16, 48)
THORP_25 = 0.11 * 625 / 626 + 44 * 625 / 4725 + 2.75e-4 * 625 + 0.003
PRIMARY = tuple((family, loss, "markov") for family in ("gaussian", "stress") for loss in LOSS_RATES)
GROUPS = PRIMARY + (("stress", .5, "independent"), ("stress", .5, "block32"))
FIT_MODES = ("full", "no_physics", "single_scale", "single_no_physics", "transformer")


@dataclass
class Cohort:
    states: np.ndarray
    readings: np.ndarray
    received: np.ndarray
    range_m: np.ndarray
    speed_m_s: np.ndarray
    group: np.ndarray
    jump: np.ndarray

    def corrected(self):
        return self.readings - SPEED_TO_US * self.speed_m_s

    def model_arrays(self):
        cycles = self.received.shape[1]
        position = np.broadcast_to(np.linspace(-1, 1, cycles), self.received.shape)
        features = np.stack(
            (np.where(self.received, self.corrected(), 0) / 100,
             self.received, position, self.range_m / 1000, self.speed_m_s / .3),
            axis=1,
        )
        normalized = self.states.transpose(0, 2, 1) / SCALE[None, :, None]
        return features.astype(np.float32), normalized.astype(np.float32)


def cohort(n, seeds, groups):
    rng = np.random.default_rng(seeds)
    steps = SETTINGS.cycles
    transition, process_cov, prior_cov, nominal_var = reference_model(SETTINGS)
    group_id = np.repeat(np.arange(len(groups)), n)
    size = len(group_id)
    stress = np.array([family == "stress" for family, _, _ in groups])[group_id]
    states = np.empty((size, steps, 2))
    states[:, 0] = rng.multivariate_normal([0, 0], prior_cov, size)
    innovations = rng.multivariate_normal([0, 0], process_cov, (size, steps - 1))
    speed = np.empty((size, steps))
    speed[:, 0] = rng.normal(0, .22, size)
    speed_innovations = rng.normal(0, .22 * np.sqrt(1-.9**2), (size, steps - 1))
    for cycle in range(1, steps):
        states[:, cycle] = states[:, cycle - 1] @ transition.T + innovations[:, cycle - 1]
        speed[:, cycle] = .9 * speed[:, cycle - 1] + speed_innovations[:, cycle - 1]
    ranges = rng.uniform(150, 750, (size, 1)) + np.cumsum(speed, axis=1) * SETTINGS.cycle_seconds
    jumped = stress & (rng.random(size) < JUMP_PROBABILITY)
    jumps = rng.integers(ANCHORS[0], ANCHORS[1] + 1, size)
    jump = np.where(jumped, jumps, -1)
    shift = rng.normal(0, JUMP_SD, size)
    states[:, :, 0] += (jumped[:, None] & (np.arange(steps)[None] >= jumps[:, None])) * shift[:, None]
    noise = rng.normal(0, nominal_var**.5, (size, steps))
    outlier = (rng.random((size, steps)) < OUTLIER_PROBABILITY) & stress[:, None]
    noise += outlier * rng.normal(0, OUTLIER_SD, (size, steps))
    readings = states[:, :, 0] + SPEED_TO_US * speed + noise
    if len(groups) > len(PRIMARY):
        paired = group_id == groups.index(("stress", .5, "markov"))
        for group_index in range(len(PRIMARY), len(groups)):
            replicate = group_id == group_index
            for values in (states, readings, ranges, speed, jump):
                values[replicate] = values[paired]
    received = np.empty_like(readings, dtype=bool)
    for i, (_, loss, pattern) in enumerate(groups):
        idx = np.flatnonzero(group_id == i)
        if pattern == "block32":
            starts = rng.integers(0, steps - 32 + 1, len(idx))
            cycle = np.arange(steps)[None]
            received[idx] = (cycle < starts[:, None]) | (cycle >= starts[:, None] + 32)
            continue
        p = 1 - loss
        _, p01, p11 = receive_probabilities(p, SETTINGS.reception_phi if pattern == "markov" else 0)
        u = rng.random((len(idx), steps))
        mask = np.empty_like(u, dtype=bool)
        mask[:, 0] = u[:, 0] < p
        for cycle in range(1, steps):
            mask[:, cycle] = u[:, cycle] < np.where(mask[:, cycle - 1], p11, p01)
        received[idx] = mask
    return Cohort(states, readings, received, ranges, speed, group_id, jump)


class Conditioner(nn.Module):
    def __init__(self, multi=True, physics=True):
        super().__init__()
        self.physics = physics
        widths = (3, 7, 15) if multi else (3, 3, 3)
        self.branches = nn.ModuleList([nn.Conv1d(5, 4, k, padding=k//2) for k in widths])
        self.attn = nn.MultiheadAttention(12, 3, batch_first=True)
        self.norm = nn.LayerNorm(12)
        if physics:
            self.radial = nn.Conv1d(1, 12, 3, padding=1)
            self.gate = nn.Conv1d(2, 1, 3, padding=1)
            self.radial_weight = nn.Parameter(torch.tensor(.2))

    def forward(self, source, intervention="none"):
        b = torch.cat([torch.nn.functional.silu(conv(source)) for conv in self.branches], dim=1)
        h = b.transpose(1, 2)
        x = self.norm(h)
        h = (h + self.attn(x, x, x, need_weights=False)[0]).transpose(1, 2)
        if self.physics:
            distance = source[:, 3:4]
            velocity = source[:, 4:5]
            g = torch.sigmoid(self.gate(source[:, 3:5]))
            gain = torch.exp((-math.log(10) * THORP_25 / 20) * distance)
            if intervention == "zero_attenuation":
                gain = torch.ones_like(gain)
            radial = self.radial_weight * self.radial(velocity)
            if intervention == "zero_radial":
                radial = torch.zeros_like(radial)
            h = h + g * (gain * h + radial - h)
        return torch.cat((source, h), dim=1)


class Diffusion(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.condition = Conditioner(mode not in ("single_scale","single_no_physics"), mode not in ("no_physics","single_no_physics"))
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(16) / 16))
        self.time_net = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 32))
        self.input = nn.Conv1d(19, 16, 3, padding=1)
        self.encoder = TimeBlock(16, 32)
        self.down = nn.Conv1d(16, 24, 4, stride=2, padding=1)
        self.mid_condition = nn.Conv1d(17, 24, 1)
        self.middle = TimeBlock(24, 32)
        self.up = nn.ConvTranspose1d(24, 16, 4, stride=2, padding=1)
        self.merge = nn.Conv1d(32, 16, 1)
        self.decoder = TimeBlock(16, 32)
        self.out = nn.Conv1d(16, 2, 3, padding=1)

    def forward(self, noisy, step, conditioned):
        phase = step[:, None] * self.frequencies[None]
        time_emb = self.time_net(torch.cat((phase.sin(), phase.cos()), dim=1))
        skip = self.encoder(self.input(torch.cat((noisy, conditioned), dim=1)), time_emb)
        lower = self.down(skip) + self.mid_condition(torch.nn.functional.avg_pool1d(conditioned, 2))
        lower = self.middle(lower, time_emb)
        merged = self.merge(torch.cat((skip, self.up(lower)), dim=1))
        return self.out(self.decoder(merged, time_emb))


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(5, 24)
        block = nn.TransformerEncoderLayer(24, 4, 48, dropout=0, batch_first=True, activation="gelu")
        self.layers = nn.TransformerEncoder(block, 2, enable_nested_tensor=False)
        self.output = nn.Linear(24, 2)

    def forward(self, x):
        return self.output(self.layers(self.input(x.transpose(1, 2)))).transpose(1, 2)


def fit(mode, train, valid, seed, epochs, schedule):
    torch.manual_seed(seed)
    is_diffusion = mode != "transformer"
    net = Diffusion(mode) if is_diffusion else Transformer()
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.0001)
    rng = torch.Generator().manual_seed(seed + 1)
    v_rng = torch.Generator().manual_seed(seed + 2)
    train_x, train_y = map(torch.from_numpy, train.model_arrays())
    val_x, val_y = map(torch.from_numpy, valid.model_arrays())

    def predict(x, y, rng):
        if not is_diffusion:
            return net(x)
        step = torch.randint(0, N_STEPS, (len(y),), generator=rng)
        noise = torch.randn(y.shape, generator=rng)
        return net(forward_noise(y, step, noise, schedule), step, net.condition(x))

    best_state = None
    history = []
    start = time.perf_counter()
    for epoch in range(epochs):
        net.train()
        order = torch.randperm(len(train_x), generator=rng)
        for idx in order.split(32):
            optimizer.zero_grad(set_to_none=True)
            y = train_y[idx]
            pred = predict(train_x[idx], y, rng)
            loss = (pred - y).square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        net.eval()
        with torch.inference_mode():
            v_rng.manual_seed(seed + 2)
            val_loss = (predict(val_x, val_y, v_rng) - val_y).square().mean().item()
        if not math.isfinite(val_loss):
            raise ArithmeticError(f"Non-finite validation loss for {mode}")
        if not history or val_loss < min(history):
            best_state = {k: x.detach().clone() for k, x in net.state_dict().items()}
        history.append(val_loss)
    net.load_state_dict(best_state)
    return net.eval(), dict(val_loss=history, selected_epoch=int(np.argmin(history)+1),
                             params=sum(t.numel() for t in net.parameters()), train_seconds=time.perf_counter()-start)



def gaussian_baselines(data, groups, nominal=False, variances=None):
    readings, mask = data.corrected(), data.received
    stress = np.array([fam == "stress" and not nominal for fam, _, _ in groups])[data.group]
    transition, q, prior, nominal_var = reference_model(SETTINGS)
    count, length = readings.shape
    if variances is None:
        variances = np.broadcast_to((nominal_var + stress * OUTLIER_PROBABILITY * OUTLIER_SD**2)[:, None],
                                    readings.shape)
    filt = np.empty((count, length, 2))
    filt_cov = np.empty((count, length, 2, 2))
    pred, pred_cov = np.zeros_like(filt), np.empty_like(filt_cov)
    pred_cov[:, 0] = prior
    for t in range(length):
        if t:
            pred[:, t] = filt[:, t-1] @ transition.T
            pred_cov[:, t] = transition @ filt_cov[:, t-1] @ transition.T + q
            if ANCHORS[0] <= t <= ANCHORS[1]:
                pred_cov[:, t, 0, 0] += stress * JUMP_PROBABILITY * JUMP_SD**2 / (ANCHORS[1]-ANCHORS[0]+1)
        col = pred_cov[:, t, :, 0]
        weight = mask[:, t] / (variances[:, t] + pred_cov[:, t, 0, 0])
        gain = col * weight[:, None]
        innovation = readings[:, t] - pred[:, t, 0]
        filt[:, t] = pred[:, t] + gain * innovation[:, None]
        filt_cov[:, t] = pred_cov[:, t] - gain[:, :, None] * col[:, None, :]
    smoothed, smoothed_cov = filt.copy(), filt_cov.copy()
    for t in range(length-2, -1, -1):
        gain = filt_cov[:, t] @ transition.T @ np.linalg.inv(pred_cov[:, t+1])
        smoothed[:, t] += np.einsum("nxy,ny->nx", gain, smoothed[:, t+1] - pred[:, t+1])
        smoothed_cov[:, t] += gain @ (smoothed_cov[:, t+1] - pred_cov[:, t+1]) @ gain.transpose(0, 2, 1)
    return filt[:, :, 0], smoothed[:, :, 0], smoothed_cov[:, :, 0, 0]


def robust_baseline(data, groups, start):
    var = reference_model(SETTINGS)[-1]
    contaminated_var = var + OUTLIER_SD**2
    stress = np.array([fam == "stress" for fam, _, _ in groups])[data.group, None]
    mean = start
    for _ in range(3):
        r2 = np.square(data.corrected() - mean)
        log_ratio = np.log(OUTLIER_PROBABILITY / (1 - OUTLIER_PROBABILITY)) + .5 * (
            np.log(var / contaminated_var) + r2 * (1 / var - 1 / contaminated_var))
        outlier_weight = 1 / (1 + np.exp(-np.clip(log_ratio, -60, 60)))
        effective_var = 1 / ((1-outlier_weight) / var + outlier_weight / contaminated_var)
        _, mean, _ = gaussian_baselines(data, groups, variances=np.where(stress, effective_var, var))
    return mean


def audit_batched():
    model = reference_model(SETTINGS)
    check = audit(SETTINGS, model)
    data = cohort(2, 2146, PRIMARY)
    f, s, v = gaussian_baselines(data, PRIMARY, nominal=True)
    for i in (0, 2, 7):
        baseline = filter_and_smooth(data.corrected()[i], data.received[i], *model)
        np.testing.assert_allclose(f[i], baseline[0][:, 0], atol=1e-9)
        np.testing.assert_allclose(s[i], baseline[2][:, 0], atol=1e-9)
        np.testing.assert_allclose(v[i], baseline[3][:, 0, 0], atol=1e-8)
    return check


def choose_budget(data, groups, midpoint, scale):
    _, pilot, _ = gaussian_baselines(data, groups, nominal=True)
    score = np.abs(np.diff(pilot, axis=-1)).max(axis=-1)
    if midpoint is None:
        q25, midpoint, q75 = np.quantile(score, [.25, .5, .75])
        scale = max(float(q75-q25), .1)
    argument = np.clip(4 * (score-midpoint) / scale, -50, 50)
    budget = 10 * np.clip(np.rint((10 + 40/(1+np.exp(-argument))) / 10), 1, 5)
    return budget.astype(int), score, float(midpoint), float(scale)


@torch.inference_mode()
def generated_offsets(net, feature, initial, schedule, budgets, intervention="none"):
    predictions = np.empty((len(initial), DRAWS, SETTINGS.cycles), dtype=np.float32)
    weights = {int(b): np.flatnonzero(budgets == b) for b in np.unique(budgets)}
    for budget, members in weights.items():
        steps = np.linspace(N_STEPS-1, 0, budget).round().astype(int)
        for idx in np.array_split(members, math.ceil(len(members)/16)):
            local = feature[idx]
            condition = net.condition(local, intervention).repeat_interleave(DRAWS, dim=0)
            state = initial[idx].flatten(0, 1)
            for j, step in enumerate(steps.tolist()):
                t = torch.full((len(state),), step, dtype=torch.long)
                estimate = net(state, t, condition)
                if j == len(steps)-1:
                    break
                a, b = schedule[step], schedule[steps[j+1]]
                eps = (state-a.sqrt()*estimate)/(1-a).sqrt()
                state = b.sqrt()*estimate + (1-b).sqrt()*eps
            predictions[idx] = estimate.reshape(len(idx), DRAWS, 2, SETTINGS.cycles)[:, :, 0].numpy() * SCALE[0]
    return predictions


@torch.inference_mode()
def transformer_offset(net, feature):
    return np.concatenate([net(f).numpy()[:,0] for f in feature.split(64)], axis=0) * SCALE[0]


def interval_scores(estimate, std, truth):
    radius = INTERVAL_Z * std
    error = np.abs(estimate-truth)
    return {
        "coverage_pct": float(100*np.mean(error <= radius)),
        "width_us": float(np.mean(2*radius)),
        "score_us": float(np.mean(2*radius + 40*np.maximum(error-radius, 0))),
    }


def point_scores(estimate, truth):
    error = estimate - truth
    return {"rmse_us": float(np.sqrt(np.mean(np.square(error)))), "mae_us": float(np.mean(np.abs(error)))}


def run_one(k, args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = list(map(int, np.random.SeedSequence([args.seed,k]).generate_state(5)))
    print(f"Trial {k+1} started", flush=True)
    tr = cohort(args.train, seeds[0], PRIMARY)
    val = cohort(args.validation, seeds[1], PRIMARY)
    test = cohort(args.test, seeds[2], GROUPS)
    feature = torch.from_numpy(test.model_arrays()[0])
    schedule = diffusion_schedule(torch.device("cpu"))
    initial = torch.randn((len(feature), DRAWS, 2, SETTINGS.cycles), generator=torch.Generator().manual_seed(seeds[4]))
    fixed_budget = np.full(len(feature), FIXED_STEPS)
    results = {}
    summaries = {}
    model_states = {}
    spreads = {}
    for mode in FIT_MODES:
        net, details = fit(mode, tr, val, seeds[3], args.epochs, schedule)
        summaries[mode] = details
        model_states[mode] = net.state_dict()
        if mode == "transformer":
            results[mode] = transformer_offset(net, feature)
        else:
            draws = generated_offsets(net, feature, initial, schedule, fixed_budget)
            results[mode] = draws.mean(axis=1, dtype=np.float64)
            if mode == "full":
                full_net = net
                spreads["full"] = draws.std(axis=1, ddof=1, dtype=np.float64)
        print(f"Trial {k+1} {mode} trained and scored", flush=True)
    mean_filter, mean_smooth, var_smooth = gaussian_baselines(test, GROUPS)
    results.update(kf=mean_filter, rts=mean_smooth, robust_rts=robust_baseline(test, GROUPS, mean_smooth))
    spreads["rts"] = var_smooth**.5
    _, _, midpoint, iqr = choose_budget(val, PRIMARY, None, None)
    budgets, pilot_score, _, _ = choose_budget(test, GROUPS, midpoint, iqr)
    matched = budgets.copy()
    for j in range(len(GROUPS)):
        m = test.group == j
        matched[m] = np.rint(np.mean(budgets[m])).astype(int)
    for method, steps in [("adaptive", budgets), ("matched_fixed", matched)]:
        results[method] = generated_offsets(full_net, feature, initial, schedule, steps).mean(axis=1, dtype=np.float64)
    intervention_idx = np.flatnonzero(np.isin(test.group, (5,7)))
    for condition_id in ("zero_attenuation", "zero_radial", "speed_bias", "range_bias"):
        if condition_id in ("speed_bias", "range_bias"):
            updated_input = feature[intervention_idx].clone()
            if condition_id == "speed_bias":
                updated_input[:,0] -= (.05*SPEED_TO_US/100) * updated_input[:,1]
                updated_input[:,4] += .05/.3
            else:
                updated_input[:,3] *= 1.2
            effect = generated_offsets(full_net, updated_input, initial[intervention_idx], schedule, fixed_budget[intervention_idx])
        else:
            effect = generated_offsets(full_net, feature[intervention_idx], initial[intervention_idx], schedule,
                                       fixed_budget[intervention_idx], condition_id)
        results[condition_id] = results["full"].copy()
        results[condition_id][intervention_idx] = effect.mean(axis=1, dtype=np.float64)
    report = {}
    for j, (family, loss, mask) in enumerate(GROUPS):
        idx = test.group == j
        target = test.states[idx, :, 0]
        entry = {
            "point": {mode: point_scores(y[idx], target) for mode,y in results.items()},
            "interval": {mode: interval_scores(results[mode][idx],sd[idx],target) for mode,sd in spreads.items()},
            "mean_loss_pct": float(100*(1-test.received[idx].mean())),
            "adaptive_calls_per_draw": float(budgets[idx].mean()),
            "matched_calls_per_draw": int(matched[idx][0]),
        }
        if family == "gaussian":
            entry["conditional_variance_us2"] = float(np.mean(var_smooth[idx]))
            entry["conditional_reference_us"] = float(np.sqrt(entry["conditional_variance_us2"]))
        if family == "stress" and loss in (.3,.7):
            delta = entry["point"]
            entry["rmse_interaction_us"] = (
                delta["full"]["rmse_us"]-delta["no_physics"]["rmse_us"]-delta["single_scale"]["rmse_us"]
                +delta["single_no_physics"]["rmse_us"]
            )
        report[f"{family}_{loss:.1f}_{mask}"] = entry
    np.savez_compressed(
        args.output / f"run_{k+1}_outputs.npz", clock_state=test.states, received=test.received,
        seen_readings_us=np.where(test.received,test.readings,0), range_m=test.range_m,
        radial_velocity_m_s=test.speed_m_s, jump_cycle=test.jump, group=test.group,
        spread_full=spreads["full"], spread_rts=spreads["rts"], adaptive_steps=budgets,
        matched_steps=matched, policy_score_us=pilot_score, **results,
    )
    torch.save(model_states,args.output/f"run_{k+1}_weights.pt")
    save(args.output/f"run_{k+1}_scores.json",{
        "run":k+1,"seeds":dict(zip(("train","validation","test","model","draws"),seeds)),
        "fit":summaries,"validation_pilot_midpoint_us":midpoint,"validation_pilot_iqr_us":iqr,"scores":report,
    })
    print(f"Trial {k+1} complete", flush=True)


def save(path, data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=22)
    p.add_argument("--train",type=int,default=80,help="Windows per primary cell and run")
    p.add_argument("--validation",type=int,default=24)
    p.add_argument("--test",type=int,default=48)
    p.add_argument("--seed",type=int,default=20261202)
    p.add_argument("--runs",type=int,default=5)
    p.add_argument("--workers",type=int,default=5)
    args = p.parse_args()
    if min(args.epochs,args.train,args.validation,args.test,args.runs,args.workers) < 1:
        p.error("Counts must be positive.")
    args.output.mkdir(parents=True,exist_ok=False)
    checks = audit_batched()
    save(args.output/"protocol.json",{
        "arguments":{k:v for k,v in vars(args).items() if k!="output"},
        "settings":vars(SETTINGS),"groups":GROUPS,"fixed_steps":FIXED_STEPS,"draws":DRAWS,"diffusion_steps":N_STEPS,
        "jump":{"probability_per_stress_window":JUMP_PROBABILITY,"eligible_zero_based_cycles":ANCHORS,"sd_us":JUMP_SD},
        "outlier":{"probability_per_stress_cycle":OUTLIER_PROBABILITY,"sd_us":OUTLIER_SD},
        "fit_modes":FIT_MODES,"thorp_db_km_at_25_khz":THORP_25,"gaussian_audit":checks,
        "runtime":{"python":platform.python_version(),"numpy":np.__version__,"torch":torch.__version__,
                   "torch_threads_per_worker":1,"device":"cpu","processor":platform.processor()},
    })
    if args.workers == 1:
        for i in range(args.runs):
            run_one(i, args)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(run_one,i,args) for i in range(args.runs)]
            for job in jobs:
                job.result()


if __name__=="__main__":
    main()

