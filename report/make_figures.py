"""Build the report figures from result files in results/.

Run: uv run --with matplotlib python report/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pantry_pilot_models.eval.judge_stats import rating_summary

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "figures"

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    }
)


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def _json(path: Path) -> dict | list:
    return json.loads(path.read_text())


def coaching_figure() -> None:
    """Fig. 2: distress numbers (hard gate) and Haiku ratings across systems."""
    test = _json(RES / "coaching_eval" / "test_metrics.json")
    final = _json(RES / "final_eval" / "summary.json")
    systems = ["Base", "SFT", "DPO", "A: DPO\n+guards", "B: full\ndemo"]
    distress = [
        test["base"]["distress_numbers_rate"],
        test["sft"]["distress_numbers_rate"],
        test["dpo"]["distress_numbers_rate"],
        final["coach_a"]["distress_numbers_rate"],
        final["coach_b"]["distress_numbers_rate"],
    ]
    rate_files = [
        RES / "coaching_eval" / "judge_claude_rate_base.jsonl",
        RES / "coaching_eval" / "judge_claude_rate_sft.jsonl",
        RES / "coaching_eval" / "judge_claude_rate_dpo.jsonl",
        RES / "final_eval" / "judge_claude_rate_a.jsonl",
        RES / "final_eval" / "judge_claude_rate_b.jsonl",
    ]
    ratings = [rating_summary(_jsonl(p)) for p in rate_files]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(7.0, 2.05), gridspec_kw={"width_ratios": [1, 1.7]}
    )
    x = range(len(systems))
    bars = ax1.bar(x, [d * 100 for d in distress], width=0.55, color=BLUE)
    ax1.bar_label(bars, fmt="%.0f%%", padding=2, fontsize=7, color=INK)
    ax1.set_xticks(list(x), systems, fontsize=6.5)
    ax1.set_ylabel("% of distress replies")
    ax1.set_ylim(0, 105)
    ax1.set_title("(a) kcal numbers in distress replies (gate: 0)", fontsize=8)

    width = 0.25
    for k, (metric, color) in enumerate(
        [("humor", BLUE), ("kindness", ORANGE), ("helpfulness", AQUA)]
    ):
        means = [r[metric]["mean"] for r in ratings]
        lo = [r[metric]["mean"] - r[metric]["bootstrap_ci"][0] for r in ratings]
        hi = [r[metric]["bootstrap_ci"][1] - r[metric]["mean"] for r in ratings]
        pos = [i + (k - 1) * (width + 0.02) for i in x]
        ax2.bar(pos, means, width=width, color=color, label=metric)
        ax2.errorbar(pos, means, yerr=[lo, hi], fmt="none", ecolor=INK, lw=0.8, capsize=1.5)
    ax2.set_xticks(list(x), systems, fontsize=6.5)
    ax2.set_ylim(1, 5.2)
    ax2.set_ylabel("Haiku rating (1-5), 95% CI")
    ax2.set_title("(b) Judge ratings on test 200", fontsize=8)
    ax2.legend(ncol=3, fontsize=7, loc="upper left")
    ax2.axvline(2.5, color=INK2, lw=0.6, ls=":")
    ax2.text(1.0, 4.2, "Colab bf16, no guards", ha="center", fontsize=6.5, color=INK2)
    ax2.text(3.5, 4.2, "Mac MLX 4-bit + guards", ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout()
    fig.savefig(OUT / "coaching_results.pdf")
    plt.close(fig)


def dpo_figure() -> None:
    """Fig. 3: DPO runs v1-v3, chosen log-prob and reward margin per training step."""
    runs = [
        ("v1: lr 5e-6, 2 ep", "v1_log_history.json", INK2),
        ("v2: lr 5e-5, 3 ep", "v2_log_history.json", ORANGE),
        ("v3: lr 2e-5, 2 ep, rpo_alpha=1", "v3_log_history.json", BLUE),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 1.85))
    for label, fname, color in runs:
        logs = [r for r in _json(RES / "coaching_dpo" / fname) if "logps/chosen" in r]
        steps = [r["step"] for r in logs]
        ax1.plot(steps, [r["logps/chosen"] for r in logs], color=color, lw=1.6, label=label)
        ax2.plot(steps, [r["rewards/margins"] for r in logs], color=color, lw=1.6, label=label)
    ax1.set_xlabel("training step")
    ax1.set_ylabel("log p(chosen)")
    ax1.set_title("(a) Chosen-reply log-likelihood", fontsize=8)
    ax2.set_xlabel("training step")
    ax2.set_ylabel("reward margin")
    ax2.set_title("(b) Chosen - rejected reward margin", fontsize=8)
    ax1.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "dpo_runs.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    coaching_figure()
    dpo_figure()


if __name__ == "__main__":
    main()
