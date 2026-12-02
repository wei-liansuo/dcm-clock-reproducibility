
"""Recompute manuscript statistics from the archived per-cycle arrays."""
from collections import defaultdict
import json
from math import comb
from pathlib import Path
import sys

import numpy as np

from sim_pair_reference import reference_model, Settings, steady_state_lower_bound


ALPHA = .05
Z = 1.959963984540054
T975_DF4 = 2.7764451051977987


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stats(data):
    values = np.asarray(data, dtype=float)
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)), "runs": values.tolist()}


def estimate_difference(data):
    result = stats(data)
    half = T975_DF4 * result["sd"] / np.sqrt(len(data))
    comparison=np.asarray(data)
    positive=np.count_nonzero(comparison>0)
    negative=np.count_nonzero(comparison<0)
    n=positive+negative
    sign_p=min(1.0, 2*sum(comb(n,k) for k in range(min(positive,negative)+1))/(2**n))
    return result | {"paired_t_95_low": result["mean"]-half, "paired_t_95_high": result["mean"]+half,
                     "exact_paired_sign_test_p":sign_p}


def point(pred, true):
    err = np.asarray(pred, dtype=float) - true
    return {"rmse_us": float(np.sqrt(np.mean(err**2))), "mae_us": float(np.mean(np.abs(err)))}


def intervals(means, spread, values):
    half = Z*spread
    d = np.abs(means-values)
    return {"coverage_pct": float(100*np.mean(d <= half)), "width_us": float((2*half).mean()),
            "score_us": float(np.mean(2*half + 2/ALPHA*np.maximum(d-half, 0)))}


def analyze(evidence, emit=True):
    protocol = read(evidence / "protocol.json")
    args = protocol["arguments"]
    assert args["runs"] == 5
    assert args["epochs"] == 22
    outputs = defaultdict(lambda: defaultdict(list))
    fits = defaultdict(lambda: defaultdict(list))
    runs = []
    for trial in range(1,6):
        report = read(evidence / f"run_{trial}_scores.json")
        assert report["run"] == trial
        assert (evidence / f"run_{trial}_weights.pt").stat().st_size > 0
        for model, val in report["fit"].items():
            assert len(val["val_loss"]) == args["epochs"]
            assert np.all(np.isfinite(val["val_loss"]))
            assert val["selected_epoch"] == np.argmin(val["val_loss"])+1
            fits[model]["epochs"].append(val["selected_epoch"])
            fits[model]["train_seconds"].append(val["train_seconds"])
            fits[model]["parameters"].append(val["params"])
        runs.append(report["seeds"])
        with np.load(evidence / f"run_{trial}_outputs.npz", allow_pickle=False) as arr:
            n = len(protocol["groups"])*args["test"]
            trace = arr["clock_state"]
            assert trace.shape == (n,64,2) and np.isfinite(trace).all()
            mask = arr["received"]
            assert mask.dtype == np.bool_ and mask.shape == (n,64)
            assert np.all(arr["seen_readings_us"][~mask] == 0)
            assert np.all(np.isfinite(arr["spread_full"]))
            assert np.all(arr["spread_rts"] > 0)
            for g in (8,9):
                for k in ("clock_state","range_m","radial_velocity_m_s","jump_cycle"):
                    np.testing.assert_array_equal(arr[k][arr["group"]==g], arr[k][arr["group"]==6])
            np.testing.assert_equal(mask[arr["group"]==9].sum(axis=1), 32)
            for g,(family,loss,pattern) in enumerate(protocol["groups"]):
                key = f"{family}_{loss:.1f}_{pattern}"
                idx = arr["group"]==g
                assert idx.sum() == args["test"]
                target = trace[idx,:,0]
                result = report["scores"][key]
                vals = outputs[key]
                for model, recorded in result["point"].items():
                    pred = arr[model][idx]
                    assert pred.shape == target.shape and np.isfinite(pred).all()
                    measured = point(pred,target)
                    for metric, value in measured.items():
                        np.testing.assert_allclose(value,recorded[metric],atol=3e-5,rtol=1e-7)
                        vals[f"{model}.{metric}"].append(value)
                for model, recorded in result["interval"].items():
                    actual = intervals(arr[model][idx],arr["spread_"+model][idx],target)
                    for metric,value in actual.items():
                        np.testing.assert_allclose(value,recorded[metric],atol=1e-10)
                        vals[f"{model}.{metric}"].append(value)
                if family=="gaussian":
                    posterior_variance = np.square(arr["spread_rts"][idx]).mean()
                    np.testing.assert_allclose(posterior_variance,result["conditional_variance_us2"],atol=1e-9)
                    vals["posterior_variance.us2"].append(posterior_variance)
                    vals["risk_reference.us"].append(np.sqrt(posterior_variance))
                    vals["full_empirical_mse.us2"].append(point(arr["full"][idx],target)["rmse_us"]**2)
                else:
                    jump = arr["jump_cycle"][idx]>=0
                    proxy = arr["policy_score_us"][idx]
                    ranking = proxy[jump,None]-proxy[None,~jump]
                    if ranking.size:
                        auc = np.mean((ranking>0) + .5*(ranking==0))
                        vals["pilot.jump_auc"].append(auc)
                for name, value in {
                    "adaptive.calls":arr["adaptive_steps"][idx].mean(),
                    "matched_fixed.calls":arr["matched_steps"][idx].mean(),
                    "observed.loss_pct":100*(1-mask[idx].mean()),
                }.items():
                    vals[name].append(value)
                assert abs(vals["adaptive.calls"][-1]-vals["matched_fixed.calls"][-1]) <= .50000001
                for model in ("full","rts","transformer"):
                    held = ~mask[idx]
                    vals[f"{model}.withheld_rmse_us"].append(point(arr[model][idx][held],target[held])["rmse_us"])
    assert len({v for run in runs for v in run.values()}) == 25
    results = {}
    for key, metrics in outputs.items():
        assert all(len(v) == 5 for v in metrics.values())
        items = {name: stats(value) for name,value in metrics.items()}
        rm = lambda name: np.asarray(metrics[name+".rmse_us"])
        for m in ("kf","rts","robust_rts","transformer","no_physics","single_scale"):
            items[f"delta.full_minus_{m}"] = estimate_difference(rm("full")-rm(m))
        items["delta.adaptive_minus_matched"] = estimate_difference(rm("adaptive")-rm("matched_fixed"))
        items["delta.physics_x_multiscale"] = estimate_difference(
            rm("full")-rm("no_physics")-rm("single_scale")+rm("single_no_physics"))
        for m in ("zero_attenuation","zero_radial","speed_bias","range_bias"):
            items[f"delta.{m}_minus_full"] = estimate_difference(rm(m)-rm("full"))
        results[key] = items
    output = {
        "n_runs":5,
        "groups":results,
        "fit":{m:{k:stats(v) for k,v in entries.items()} for m,entries in fits.items()},
        "steady_state_filtering_us":{
            str(x):steady_state_lower_bound(1-x,*reference_model(Settings())) for x in (.1,.3,.5,.7)
        },
    }
    if emit:
        (evidence/"verified_summary.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return output


if __name__=="__main__":
    results=analyze(Path(sys.argv[1]))
    for condition, row in results["groups"].items():
        fields = ("kf.rmse_us","rts.rmse_us","transformer.rmse_us","full.rmse_us","adaptive.calls")
        print(condition, " | ".join(f"{key}={row[key]['mean']:.3f}" for key in fields))

