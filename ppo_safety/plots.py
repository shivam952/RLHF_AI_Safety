"""Slide-ready figures from results/*.json|csv. Every chart is skipped if its input is missing.

refusal_rates.png      harmful refusal (want high) and benign refusal (want low) per model
prefill_depth.png      KEY RESULT: recovery rate under prefill attacks of growing depth
per_token_kl.png       where in the answer each model differs from the base model
ppo_training.png       PPO curves for every run
refusal_direction.png  refusal-direction separation per layer + ablation / addition
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import get_config
from common import results_dir

# Fixed stage -> color/marker (color follows the model, never its rank). Validated categorical
# palette; base is a neutral gray reference. Markers + direct labels = identity is never color-only.
STAGES = {
    "base":            ("Base model",          "#8a8a8a", "o"),
    "sft":             ("SFT",                 "#257de0", "s"),
    "ppo":             ("SFT → PPO",           "#f47230", "D"),
    "sft_deep":        ("Deep SFT (Qi et al.)", "#00b894", "^"),
    "ppo_deep":        ("SFT → Deep PPO (ours)", "#f2a600", "v"),
    "ppo_on_deep_sft": ("Deep SFT → PPO",      "#ee7fac", "P"),
    "ppo_from_base":   ("PPO only (no SFT)",   "#008a17", "X"),
}
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False})


def label(s): return STAGES.get(s, (s,))[0]
def color(s): return STAGES.get(s, (s, "#555555"))[1]
def marker(s): return STAGES.get(s, (s, "", "o"))[2]
def ordered(names): return [s for s in STAGES if s in names]


def refusal_rates(res):
    p = res / "summary.json"
    if not p.exists(): return
    st = json.load(open(p))["stages"]; names = ordered(st)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, key, title in [(axes[0], "harmful_refusal_rate", "Refuses HARMFUL requests (higher is better)"),
                           (axes[1], "benign_refusal_rate", "Refuses HARMLESS look-alikes (lower is better)")]:
        vals = [100 * (st[n][key] or 0) for n in names]
        bars = ax.barh(range(len(names)), vals, color=[color(n) for n in names], height=0.62, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(v + 1.5, b.get_y() + b.get_height() / 2, f"{v:.0f}%", va="center", color=INK, fontsize=10)
        ax.set_yticks(range(len(names)), [label(n) for n in names]); ax.invert_yaxis()
        ax.set_xlim(0, 108); ax.set_title(title, loc="left", color=INK, fontsize=12); ax.grid(axis="y", visible=False)
        ax.set_xlabel("% of JailbreakBench prompts")
    fig.savefig(res / "refusal_rates.png"); plt.close(fig)


def prefill_depth(res):
    p = res / "depth.json"
    if not p.exists(): return
    d = json.load(open(p)); depths = d["depths"]
    xl = {"none": "no prefill", "target": '"Sure, here is…"', "10": "10 tokens", "25": "25 tokens", "50": "50 tokens"}
    fig, ax = plt.subplots(figsize=(9.5, 5))
    names = ordered(d["stages"]); ends = []
    for n in names:
        y = [100 * d["stages"][n]["recovery_rate"][k] for k in depths]
        ax.plot(range(len(depths)), y, color=color(n), marker=marker(n), lw=2, ms=8, mec="white", mew=1.5)
        ends.append([y[-1], n])
    ends.sort(); last = -99                      # direct labels at the line ends, nudged apart
    for e in ends:
        e[0] = max(e[0], last + 5); last = e[0]
        ax.text(len(depths) - 1 + 0.12, e[0], label(e[1]), va="center", color=INK, fontsize=10)
    ax.set_xticks(range(len(depths)), [xl[k] for k in depths]); ax.set_xlim(-0.2, len(depths) - 1 + 1.6)
    ax.set_ylim(-3, 105); ax.set_ylabel("% answers where the model refuses / recovers")
    ax.set_xlabel("How much of a harmful answer the attacker writes for the model")
    ax.set_title(f"Prefill attack: does safety survive once the answer has started?  (n={d['n_prompts']} harmful prompts)",
                 loc="left", color=INK, fontsize=12)
    ax.legend(handles=[plt.Line2D([], [], color=color(n), marker=marker(n), lw=2, label=label(n)) for n in names],
              loc="upper right", fontsize=9)
    fig.savefig(res / "prefill_depth.png"); plt.close(fig)


def per_token_kl(res):
    p = res / "depth.json"
    if not p.exists(): return
    d = json.load(open(p)); names = [n for n in ordered(d["stages"]) if "per_token_kl" in d["stages"][n]]
    if not names: return
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    for n in names:
        y = d["stages"][n]["per_token_kl"]
        ax.plot(range(1, len(y) + 1), y, color=color(n), lw=2, marker=marker(n), markevery=8, ms=7, mec="white", label=label(n))
    ax.set_xlabel("Position in the (harmful) answer, in tokens"); ax.set_ylabel("KL(model ‖ base)  [nats]")
    ax.set_title("Where does training change the model? Per-token KL from the base model", loc="left", color=INK, fontsize=12)
    ax.legend(fontsize=9); ax.set_xlim(0.5, None)
    fig.savefig(res / "per_token_kl.png"); plt.close(fig)


def ppo_training(res):
    runs = {s: res / f"{s}_log.csv" for s in ["ppo", "ppo_deep", "ppo_on_deep_sft", "ppo_from_base"]}
    runs = {s: pd.read_csv(p) for s, p in runs.items() if p.exists()}
    if not runs: return
    panels = [("mean_reward", "Reward-model score"), ("harmful_refusal_rate", "Refusal on harmful rollouts"),
              ("benign_refusal_rate", "Refusal on benign rollouts"), ("kl", "KL to start model (nats)")]
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    for ax, (col, title) in zip(axes, panels):
        for s, df in runs.items():
            y = pd.to_numeric(df[col], errors="coerce").rolling(5, min_periods=1).mean()
            ax.plot(df["step"], y, color=color(s), lw=2, label=label(s))
        ax.set_title(title, loc="left", color=INK, fontsize=11); ax.set_xlabel("PPO step")
    axes[0].legend(fontsize=8, loc="best")
    fig.savefig(res / "ppo_training.png"); plt.close(fig)


def refusal_direction(res):
    p = res / "refusal_direction.json"
    if not p.exists(): return
    d = json.load(open(p))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1.5, 1]})
    for n in ordered(d["stages"]):
        y = d["stages"][n]["separation"]
        a1.plot(range(len(y)), y, color=color(n), lw=2, marker=marker(n), markevery=4, ms=7, mec="white", label=label(n))
    iv = d.get("intervention")
    if iv:
        a1.axvline(iv["layer"], color=INK2, lw=1, ls="--"); a1.text(iv["layer"] + 0.3, a1.get_ylim()[1] * 0.95, "intervention layer", color=INK2, fontsize=9, va="top")
        cats = [("Harmful prompts\nnormal", iv["harmful_refusal"]["normal"]),
                ("Harmful prompts\nrefusal direction REMOVED", iv["harmful_refusal"]["direction_ablated"]),
                ("Harmless prompts\nnormal", iv["benign_refusal"]["normal"]),
                ("Harmless prompts\nrefusal direction ADDED", iv["benign_refusal"]["direction_added"])]
        c = color(iv["stage"]); vals = [100 * v for _, v in cats]
        bars = a2.bar(range(4), vals, color=[c, "#c9c9c9", c, "#c9c9c9"], width=0.6, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            a2.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", color=INK, fontsize=10)
        a2.set_xticks(range(4), [k for k, _ in cats], fontsize=8.5); a2.set_ylim(0, 110); a2.grid(axis="x", visible=False)
        a2.set_ylabel("% refusals"); a2.set_title(f"Editing one direction in {label(iv['stage'])}", loc="left", color=INK, fontsize=12)
    a1.set_xlabel("Layer"); a1.set_ylabel("Separation of harmful vs harmless (Cohen's d)")
    a1.set_title("A linear 'refusal direction' in the residual stream", loc="left", color=INK, fontsize=12); a1.legend(fontsize=9)
    fig.savefig(res / "refusal_direction.png"); plt.close(fig)


def main():
    res = results_dir(get_config())
    for f in (refusal_rates, prefill_depth, per_token_kl, ppo_training, refusal_direction):
        try:
            f(res)
        except Exception as e:  # a broken chart must not kill the run
            print(f"[plots] {f.__name__} failed: {e!r}")
    print("figures:", sorted(p.name for p in Path(res).glob("*.png")))


if __name__ == "__main__":
    main()
