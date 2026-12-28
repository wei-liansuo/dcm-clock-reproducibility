"""Recompute R2 Tables 3-9, paired comparisons and the loss plot from archived arrays.

Put the R2 supplement at the root of the DCM-Clock archive and run
    python rebuild_tables.py
or specify a directory or ZIP with --source. Requires Python 3.10+, NumPy and
Matplotlib. Does not retrain or modify any source data. Table 9 uses milliseconds.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = range(1, 6)
POINT = ("kf", "rts", "robust_rts", "transformer", "full")
NAMES = ("KF", "RTS", "Robust RTS", "Transformer", "DCM-Clock")
LOSSES = (10, 30, 50, 70)
FS = ("gaussian", "stress")
Q = 2.7764451051977987  # 0.975 quantile of Student t with four degrees of freedom


class Source:
    def __init__(self, path):
        if path.is_file():
            self.z = zipfile.ZipFile(path)
            matches = [p for p in self.z.namelist() if p.endswith("replacement_evidence/protocol.json")]
            if len(matches) != 1:
                raise ValueError("Expected a single archive root.")
            prefix = matches[0].removesuffix("replacement_evidence/protocol.json")
            self.load = lambda name: self.z.read(prefix + name)
        else:
            self.load = lambda name: (path / name).read_bytes()
        self.digests = {}
        for line in self.load("SHA256SUMS").decode("utf-8-sig").splitlines():
            if line.strip():
                digest, file = line.split(maxsplit=1)
                self.digests[file] = digest

    def read(self, name):
        data = self.load(name)
        if hashlib.sha256(data).hexdigest() != self.digests[name]:
            raise ValueError("Checksum mismatch for " + name)
        return data

    def arrays(self, filename):
        with np.load(io.BytesIO(self.read(filename)), allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


def rmse(a, b):
    return np.sqrt(np.mean(np.square(a.astype(float) - b)))


def measures(a, g):
    selection = a["group"] == g
    y = a["clock_state"][selection, :, 0]
    missing = ~a["received"][selection]
    if y.shape != (48, 64) or not missing.any():
        raise ValueError("Unexpected test cohort")
    values = {}
    for method in POINT + ("no_physics", "single_scale", "single_no_physics", "adaptive", "matched_fixed"):
        pred = a[method][selection]
        values[method] = rmse(pred, y)
        if method in ("full", "rts"):
            values[method + "_miss"] = rmse(pred[missing], y[missing])
            half = 1.959963984540054 * a["spread_" + method][selection]
            err = np.abs(pred - y)
            values[method + "_cov"] = 100 * np.mean(err <= half)
            values[method + "_width"] = np.mean(2 * half)
            values[method + "_score"] = np.mean(2 * half + 40 * np.maximum(err - half, 0))
    values["variance"] = np.mean(a["spread_rts"][selection] ** 2)
    for k in ("adaptive_steps", "matched_steps"):
        values[k] = np.mean(a[k][selection])
    if not np.isfinite(list(values.values())).all():
        raise ValueError("Non-finite score")
    return values


def summarize(src):
    groups = json.loads(src.read("replacement_evidence/protocol.json"))["groups"]
    out = {}
    field = {loss: [] for loss in (30, 70)}
    for run in RUNS:
        a = src.arrays(f"replacement_evidence/run_{run}_outputs.npz")
        for g, (family, loss, mask) in enumerate(groups):
            key = family, round(100 * loss), mask
            out.setdefault(key, []).append(measures(a, g))
        for loss in field:
            f = src.arrays(f"field_evidence/trial_{run}_loss_{loss}.npz")
            hold = ~f["retained"]
            if hold.shape != (16, 64) or not hold.any():
                raise ValueError("Unexpected log windows")
            field[loss].append([rmse(f[m][hold], f["target_proxy_us"][hold])/1000
                                for m in ("linear", "rw_rts", "transformer", "dcm")])
    scores = {k: {m: np.array([row[m] for row in rows]) for m in rows[0]} for k, rows in out.items()}
    return scores, field


def describe(x, digits=2):
    return f"{x.mean():.{digits}f} ± {x.std(ddof=1):.{digits}f}"


def interval(x):
    if len(x) != 5:
        raise ValueError("Expected five paired runs")
    m = x.mean()
    h = Q * x.std(ddof=1)/np.sqrt(len(x))
    return m, m-h, m+h


def paired(x):
    m, lo, hi = interval(x)
    return f"{m:+.2f} [{lo:.2f}, {hi:.2f}]"


def sign_p(x):
    pos, neg = int(np.sum(x > 0)), int(np.sum(x < 0))
    n = pos + neg
    return min(1., 2 * sum(math.comb(n, j) for j in range(min(pos, neg)+1))/2**n)


def write(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def export(out, scores, field):
    t3, t4, t5, t7 = [], [], [], []
    for family in FS:
        for loss in LOSSES:
            a = scores[family, loss, "markov"]
            key = [family.title(), f"{loss}%"]
            t3.append(key + [describe(a[m]) for m in POINT])
            if family == "gaussian":
                mse = np.mean(a["full"]**2)
                v = a["variance"].mean()
                t4.append([key[1], f"{mse:.2f}", f"{v:.2f}", f"{mse-v:+.2f}",
                           f"{np.sqrt(a['variance']).mean():.2f}", f"{mse/v:.2f}"])
            if loss in (30, 70):
                t5.append(key + [f"{a[m+'_'+p].mean():.1f}" for m in ("full", "rts")
                                 for p in ("cov", "width", "score")])
                t7.append(key + [f"{a[m].mean():.1f}" for m in ("adaptive_steps", "matched_steps")] +
                          [f"{a[m].mean():.2f}" for m in ("adaptive", "matched_fixed")] +
                          [paired(a["adaptive"]-a["matched_fixed"])])
    write(out/"Table_3.csv", ["Case", "Loss", *NAMES], t3)
    write(out/"Table_4.csv", ["Loss", "DCM MSE (µs²)", "Mean Var (µs²)", "Gap (µs²)",
                              "Root risk (µs)", "MSE / Var"], t4)
    write(out/"Table_5.csv", ["Case", "Loss", "DCM Cov. (%)", "DCM Width (µs)", "DCM Score (µs)",
                              "RTS Cov. (%)", "RTS Width (µs)", "RTS Score (µs)"], t5)
    configs = ("Multi + physics", "Multi only", "Single + physics", "Single only", "Difference of differences")
    t6 = [[label] for label in configs]
    for loss in (30, 70):
        a = scores["stress", loss, "markov"]
        for j, m in enumerate(("full", "no_physics", "single_scale", "single_no_physics")):
            t6[j].append(describe(a[m]))
        t6[4].append(paired(a["full"] - a["no_physics"] - a["single_scale"] + a["single_no_physics"]))
    write(out/"Table_6.csv", ["Conditioner", "30% loss", "70% loss"], t6)
    write(out/"Table_7.csv", ["Case", "Loss", "Adaptive calls", "Fixed calls", "Adaptive RMSE (µs)",
                               "Fixed RMSE (µs)", "Adaptive minus fixed [exploratory 95% interval] (µs)"], t7)
    t8, gaps = [], []
    for mask, name in (("markov", "Markov"), ("independent", "Independent"), ("block32", "32-cycle outage")):
        a = scores["stress", 50, mask]
        t8.append([name] + [f"{a[m].mean():.2f}" for m in ("full", "transformer", "rts", "full_miss", "rts_miss")])
        d = a["adaptive"] - a["matched_fixed"]
        gaps.append([name, *[a[m].mean() for m in ("adaptive_steps", "matched_steps", "adaptive", "matched_fixed")],
                     *d, *interval(d), sign_p(d)])
    write(out/"Table_8.csv", ["Mask", "DCM all", "Transformer all", "RTS all", "DCM missing", "RTS missing"], t8)
    write(out/"Table_9.csv", ["Loss", "Linear interpolation", "Random-walk RTS", "Transformer", "DCM-Clock"],
          [[f"{loss}%"] + [describe(x, 3) for x in np.asarray(field[loss]).T] for loss in (30, 70)])
    write(out/"Adaptive_stress50_exploratory.csv",
          ["Mask","Adaptive calls","Fixed calls","Adaptive RMSE (us)","Fixed RMSE (us)",
           *[f"Run {i} delta (us)" for i in RUNS], "Mean delta (us)", "95% low (us)", "95% high (us)", "Sign p"],gaps)
    a = scores["stress", 70, "markov"]
    d = a["full"] - a["robust_rts"]
    write(out/"Paired_stress70.csv", ["Run", "DCM-Clock (us)", "Robust RTS (us)", "DCM-Clock minus robust RTS (us)"],
          zip(RUNS, a["full"], a["robust_rts"], d))
    write(out/"Paired_stress70_summary.csv", ["Pairs", "Mean delta (us)", "SD (us)", "95% low (us)", "95% high (us)",
                                            "Exact two-sided sign p"],
          [[len(d), d.mean(), d.std(ddof=1), *interval(d)[1:], sign_p(d)]])
    print("Stress 70%, DCM-Clock minus robust RTS (us):", paired(d), "two-sided sign p =", sign_p(d))


def make_figure(out, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42,
                         "axes.spines.right":False,"axes.spines.top":False, "axes.edgecolor":"#667483",
                         "axes.labelcolor":"#192936","xtick.color":"#334452","ytick.color":"#334452"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.35), sharey=True)
    fig.subplots_adjust(left=.095,right=.978,bottom=.285,top=.878,wspace=.12)
    style = [("#4F5963","s",(0,(4,2))),("#0072B2","o","-"),("#009E73","D",(0,(2,1.7))),
             ("#934C82","^",(0,(5,1.5,1.3,1.5))),("#D55E00","o","-"),("#94720D","v",(0,(1,1.4)))]
    for j, (ax, family) in enumerate(zip(axes, FS)):
        for m, label, (color, marker, ls) in zip(POINT+("dit",), NAMES+("DiT",), style):
            if family == "gaussian" and m == "robust_rts":
                for p in LOSSES:
                    a = scores[family,p,"markov"]
                    np.testing.assert_allclose(a["rts"], a[m], atol=1e-8)
                continue
            y = [scores[family,p,"markov"][m].mean() for p in LOSSES]
            ax.plot(LOSSES, y, color=color, ls=ls, marker=marker, lw=1.65 if m=="full" else 1.4,
                    markersize=4.6 if m in ("kf","rts") else 3.9, markeredgewidth=.95,
                    markerfacecolor=color if m=="full" else "white", label=label)
        ax.set_xlim(6,74)
        ax.set_xticks(LOSSES)
        ax.set_ylim(20,113)
        ax.set_yticks(range(20,111,15))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DDE3E8", lw=.55)
        ax.tick_params(length=2.5, labelsize=8)
        ax.set_title(["(a)  Gaussian", "(b)  Stress"][j], loc="left", color="#152B3C", fontsize=10, weight="bold", pad=8)
        ax.set_xlabel("Target packet loss (%)",labelpad=4)
    axes[0].set_ylabel("Offset RMSE (µs)",labelpad=6)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.51,.015),
               ncol=6, frameon=False, fontsize=8.0, columnspacing=1.1, handletextpad=.55)
    for suffix in ("pdf","png"):
        fig.savefig(out/("RMSE_vs_loss."+suffix), dpi=400,facecolor="white")
    plt.close(fig)


def main():
    default = HERE if (HERE/"SHA256SUMS").exists() else Path.cwd()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=default)
    parser.add_argument("--out", type=Path, default=HERE/"results")
    opts = parser.parse_args()
    src = Source(opts.source)
    scores, field = summarize(src)
    opts.out.mkdir(exist_ok=True, parents=True)
    export(opts.out, scores, field)
    from additions import report
    report(src, opts.out, scores, field)
    make_figure(opts.out, scores)
    print("Rebuilt Tables 3-9 and diagnostics in", opts.out)


if __name__ == "__main__":
    main()
