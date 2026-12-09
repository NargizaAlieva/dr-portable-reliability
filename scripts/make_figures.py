import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from drrel import config, labels
from drrel.metrics import auc, threshold_for_sensitivity

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GRAY, INK, MUTED, GRID = "#8a8a8a", "#1f1f1f", "#5e5e5e", "#e6e6e6"
MARKERS = ["o", "s", "^", "D", "v"]

METHOD_STYLE = {
    "fixed": ("Fixed threshold", GRAY, "x", "--"),
    "threshold": ("New threshold", BLUE, "o", "-"),
    "platt": ("Platt + threshold", ORANGE, "s", "-"),
    "temperature": ("Temperature + threshold", AQUA, "^", "-"),
    "prior": ("Prevalence correction (no labels)", YELLOW, "D", "-"),
}
REJECT_STYLE = {
    "q_score": ("Image quality", BLUE, "o", "-"),
    "margin": ("Distance to threshold", ORANGE, "s", "-"),
    "disagreement": ("Disagreement between seeds", AQUA, "^", "-"),
    "random": ("Random", GRAY, "x", "--"),
}
MODEL_NAMES = {"resnet50": "ResNet-50", "vit_b16": "ViT-B/16", "dinov3": "DINOv3", "retfound": "RETFound", "retfound_full": "RETFound (full)"}
MODEL_COLORS = {"resnet50": BLUE, "vit_b16": ORANGE, "dinov3": YELLOW, "retfound": AQUA, "retfound_full": MAGENTA}
MODEL_MARKERS = {"resnet50": "o", "vit_b16": "s", "dinov3": "v", "retfound": "^", "retfound_full": "D"}
MODEL_ORDER = list(MODEL_NAMES)

def model_key(name):
    return name.split("+")[0].split("_n")[0]
SETS = {"BRSET test": BLUE, "mBRSET test": ORANGE}

def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlecolor": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
        "lines.markersize": 5, "legend.frameon": False, "savefig.bbox": "tight", "pdf.fonttype": 42,
    })

def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  {out / name}.pdf")

def transfer_figure(ev, out, tag):
    t = pd.read_csv(ev / "transfer.csv")
    t = t[t["set"].isin(SETS)]
    metrics = [("se", "Sensitivity"), ("sp", "Specificity"), ("mr_stdr", "Missed STDR rate"), ("ece", "ECE")]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.4))
    for ax, (m, title) in zip(axes, metrics):
        for j, (level, marker) in enumerate([("image", "o"), ("patient", "s")]):
            d = t[(t["metric"] == m) & (t["level"] == level)].set_index("set").reindex(list(SETS))
            x = np.arange(len(SETS)) + (j - 0.5) * 0.22
            ax.errorbar(x, d["value"], yerr=[(d["value"] - d["ci_low"]).clip(lower=0), (d["ci_high"] - d["value"]).clip(lower=0)], fmt=marker,
                        color=[BLUE, ORANGE][j], ecolor=[BLUE, ORANGE][j], elinewidth=1.2, capsize=0,
                        markersize=5, markeredgecolor="white", markeredgewidth=0.8,
                        label=f"{level.capitalize()} level")
        if m == "se":
            ax.axhline(config.TARGET_SENSITIVITY, color=GRAY, lw=1, ls="--")
        ax.set_xticks(range(len(SETS)), [s.replace(" test", "\ntest") for s in SETS])
        ax.set_xlim(-0.6, len(SETS) - 0.4)
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, 1.02)
    axes[1].set_ylim(0, 1.02)
    axes[2].set_ylim(bottom=0)
    axes[3].set_ylim(bottom=0)
    axes[0].legend(loc="lower left")
    fig.tight_layout()
    save(fig, out, f"transfer_{tag}")

def reliability_figure(ev, out, tag, bins=None, min_count=10):
    bins = bins or config.ECE_BINS
    p = pd.read_csv(ev / "predictions_fixed.csv")
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--", label="Perfect calibration")
    for (name, color), marker in zip(SETS.items(), ["o", "s"]):
        d = p[p["set"] == name]
        idx = np.minimum((d["prob"].to_numpy() * bins).astype(int), bins - 1)
        g = pd.DataFrame({"b": idx, "p": d["prob"], "y": d["referable"]}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
        e = np.sum(g["n"] * np.abs(g["p"] - g["y"])) / len(d)
        g = g[g["n"] >= min_count]
        ax.plot(g["p"], g["y"], marker=marker, color=color, markeredgecolor="white", markeredgewidth=0.8,
                label=f"{name} (ECE {e:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted probability of referable DR")
    ax.set_ylabel("Observed share with referable DR")
    ax.legend(loc="upper left")
    save(fig, out, f"reliability_{tag}")

def s_curve_figure(ev, out, tag):
    s = pd.read_csv(ev / "recalibration_summary.csv")
    targets = sorted(s["selection_target"].unique())
    rows = [("S", "S(n, m)", (0, 1.02)), ("se_median", "Median sensitivity", None), ("sp_median", "Median specificity", None)]
    fig, axes = plt.subplots(len(rows), len(targets), figsize=(3.6 * len(targets), 6.6), squeeze=False, sharex=True)
    for c, target in enumerate(targets):
        st = s[s["selection_target"] == target]
        for r, (col, ylabel, ylim) in enumerate(rows):
            ax = axes[r, c]
            for method, (label, color, marker, ls) in METHOD_STYLE.items():
                d = st[st["method"] == method].sort_values("size")
                if d.empty:
                    continue
                ax.plot(d["size"], d[col], color=color, marker=marker, ls=ls, markeredgecolor="white",
                        markeredgewidth=0.8, label=label)
                if col == "se_median" and method != "fixed":
                    ax.fill_between(d["size"], d["se_p05"], d["se_median"], color=color, alpha=0.08, lw=0)
            if col == "se_median":
                ax.axhline(config.TARGET_SENSITIVITY, color=GRAY, lw=1, ls=":")
            if ylim:
                ax.set_ylim(*ylim)
            ax.set_xscale("log")
            ax.set_xticks(sorted(st["size"].unique()), [str(v) for v in sorted(st["size"].unique())])
            ax.minorticks_off()
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 0:
                kind = "main" if np.isclose(target, config.RECAL_SELECTION_TARGET) else "additional"
                ax.set_title(f"Threshold aimed at sensitivity {target:.2f} ({kind})")
            if r == len(rows) - 1:
                ax.set_xlabel("Labeled portable images (n)")
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, out, f"s_curves_{tag}")

def compare_figure(evs, names, out, method_list=("threshold", "platt", "temperature", "prior")):
    frames = []
    for ev, name in zip(evs, names):
        s = pd.read_csv(ev / "recalibration_summary.csv")
        frames.append(s[np.isclose(s["selection_target"], config.RECAL_SELECTION_TARGET)].assign(model=name))
    s = pd.concat(frames)
    fig, axes = plt.subplots(2, len(method_list), figsize=(7.2, 4.6), sharey="row", sharex=True)
    axes = np.atleast_2d(axes)
    for col, method in enumerate(method_list):
        for i, name in enumerate(names):
            d = s[(s["model"] == name) & (s["method"] == method)].sort_values("size")
            key = model_key(name)
            style_kw = dict(color=MODEL_COLORS.get(key, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA][i % 5]),
                            marker=MODEL_MARKERS.get(key, MARKERS[i % 5]), markeredgecolor="white", markeredgewidth=0.8)
            axes[0, col].plot(d["size"], d["S"], label=MODEL_NAMES.get(key, name), **style_kw)
            axes[1, col].plot(d["size"], d["sp_median"], **style_kw)
        axes[0, col].set_title(METHOD_STYLE[method][0].replace(" + ", " +" + chr(10)).replace(" (", chr(10) + "("), fontsize=8.5)
        axes[1, col].set_xscale("log")
        ticks = sorted(s["size"].unique())
        axes[1, col].set_xticks(ticks, [str(v) for v in ticks])
        axes[1, col].minorticks_off()
        axes[1, col].set_xlabel("n")
    axes[0, 0].set_ylabel("S(n, m)")
    axes[0, 0].set_ylim(0, 1.02)
    axes[1, 0].set_ylabel("Median specificity")
    axes[1, 0].set_ylim(0, 1.02)
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=len(names), bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, out, "s_curves_models")

def run_scores():
    b = labels.load_brset().merge(pd.read_csv(config.SPLITS_DIR / "brset_splits.csv", dtype=str)[["image_id", "split"]], on="image_id")
    m = labels.load_mbrset().merge(pd.read_csv(config.SPLITS_DIR / "mbrset_splits.csv", dtype=str)[["image_id", "split"]], on="image_id")
    lab = pd.concat([b, m], ignore_index=True)
    lab = lab[lab["graded"]][["dataset", "image_id", "split", "referable"]]
    rows = []
    for d in sorted(config.RUNS_DIR.iterdir()):
        info_path, pred_path = d / "run.json", d / "predictions.csv"
        if not (info_path.exists() and pred_path.exists()):
            continue
        info = json.loads(info_path.read_text())
        if info.get("task", "dr") != "dr" or info.get("limit"):
            continue
        p = pd.read_csv(pred_path, dtype={"image_id": str}).merge(lab, on=["dataset", "image_id", "split"])
        val = p[(p["dataset"] == "BRSET") & (p["split"] == "val")]
        t = threshold_for_sensitivity(val["referable"].to_numpy(dtype=int), val["logit"].to_numpy())
        model = info["model"] + ("_full" if info.get("full_finetune") and info["model"] == "retfound" else "")
        for name, q in [("BRSET test", p[(p["dataset"] == "BRSET") & (p["split"] == "test")]),
                        ("mBRSET test", p[(p["dataset"] == "mBRSET") & (p["split"] == "test")])]:
            y = q["referable"].to_numpy(dtype=int)
            dec = q["logit"].to_numpy() >= t
            rows.append({"run": d.name, "model": model, "subset": info["subset"], "seed": info["seed"], "set": name,
                         "auc": auc(y, q["logit"]), "se": dec[y == 1].mean(), "sp": (~dec[y == 0]).mean()})
    return pd.DataFrame(rows)

def learning_figure(out):
    r = run_scores()
    if r.empty:
        print("  no finished DR runs found")
        return
    r.to_csv(out / "learning_curves.csv", index=False)
    panels = [("auc", "BRSET test", "AUC, BRSET test"), ("auc", "mBRSET test", "AUC, mBRSET test"),
              ("se", "mBRSET test", "Sensitivity, mBRSET test\n(threshold from BRSET)")]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (metric, name, title) in zip(axes, panels):
        g = r[r["set"] == name].groupby(["model", "subset"])[metric].agg(["mean", "std", "count"]).reset_index()
        models = sorted(g["model"].unique(), key=lambda m: MODEL_ORDER.index(m) if m in MODEL_ORDER else len(MODEL_ORDER))
        for i, model in enumerate(models):
            d = g[g["model"] == model].sort_values("subset")
            shift = 1.06 ** (i - (len(models) - 1) / 2)
            ax.errorbar(d["subset"] * shift, d["mean"], yerr=d["std"].fillna(0), color=MODEL_COLORS.get(model, GRAY),
                        marker=MODEL_MARKERS.get(model, MARKERS[i % 5]), markeredgecolor="white", markeredgewidth=0.8,
                        capsize=0, elinewidth=1, label=MODEL_NAMES.get(model, model))
        if metric == "se":
            ax.axhline(config.TARGET_SENSITIVITY, color=GRAY, lw=1, ls="--")
        ax.set_xscale("log")
        ticks = sorted(r["subset"].unique())
        ax.set_xticks(ticks, [f"{v}%" for v in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Share of BRSET training data")
        ax.set_title(title)
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=len(lbls), bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out, "learning_curves")

def rejection_figure(ev, out, tag):
    rc = pd.read_csv(ev / "risk_coverage.csv")
    table = pd.read_csv(ev / "rejection.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    ax = axes[0]
    base = None
    for method, (label, color, marker, ls) in REJECT_STYLE.items():
        d = rc[rc["method"] == method].sort_values("coverage")
        if d.empty:
            continue
        base = d["missed_share"].iloc[-1]
        ax.plot(d["coverage"], d["missed_share"], color=color, ls=ls, label=label)
    if base is not None:
        cov = np.array([0.5, 1.0])
        ax.plot(cov, base * cov, color=GRAY, ls="--")
    ax.set_xlim(1.0, 0.5)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Share of images accepted")
    ax.set_ylabel("Referable images missed")
    ax.set_title("Risk-coverage")
    for ax, level in zip(axes[1:], ["image", "patient"]):
        t = table[(table["level"] == level) & (table["rate"] > 0)]
        rates = sorted(t["rate"].unique())
        methods = [m for m in REJECT_STYLE if m in set(t["method"])]
        width = 0.8 / len(methods)
        for j, m in enumerate(methods):
            label, color, marker, ls = REJECT_STYLE[m]
            d = t[t["method"] == m].set_index("rate").reindex(rates)
            ax.plot(np.arange(len(rates)) + (j - (len(methods) - 1) / 2) * width, d["missed_share"], marker,
                    color=color, markeredgecolor="white" if marker != "x" else color, markeredgewidth=0.8, ls="none")
        none = table[(table["level"] == level) & (table["method"] == "none")]["missed_share"].iloc[0]
        ax.axhline(none, color=GRAY, lw=1, ls=":")
        ax.set_xticks(range(len(rates)), [f"{int(r * 100)}%" for r in rates])
        ax.set_xlabel("Rejection rate")
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{level.capitalize()} level")
        ax.set_ylabel(f"Referable {'images' if level == 'image' else 'patients'} missed")
    handles = [Line2D([], [], color=c, ls=ls, marker=mk, markeredgecolor="white" if mk != "x" else c, label=lb)
               for m, (lb, c, mk, ls) in REJECT_STYLE.items() if m in set(table["method"])]
    handles.append(Line2D([], [], color=GRAY, ls=":", label="No rejection"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save(fig, out, f"rejection_{tag}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval", nargs="*", default=[])
    p.add_argument("--labels", nargs="*", default=None)
    p.add_argument("--learning", action="store_true")
    p.add_argument("--rejection", nargs="*", default=[])
    p.add_argument("--out", default=None)
    a = p.parse_args()
    style()
    out = Path(a.out) if a.out else config.OUTPUT_DIR / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for name in a.eval:
        ev = config.EVAL_DIR / name
        print(f"{name}:")
        transfer_figure(ev, out, name)
        if (ev / "predictions_fixed.csv").exists():
            reliability_figure(ev, out, name)
        if (ev / "recalibration_summary.csv").exists():
            s_curve_figure(ev, out, name)
    if len(a.eval) > 1:
        compare_figure([config.EVAL_DIR / n for n in a.eval], a.labels or a.eval, out)
    if a.learning:
        print("learning curves:")
        learning_figure(out)
    for name in a.rejection:
        print(f"rejection {name}:")
        rejection_figure(config.EVAL_DIR / "rejection" / name, out, name.replace("+", "_"))

if __name__ == "__main__":
    main()
