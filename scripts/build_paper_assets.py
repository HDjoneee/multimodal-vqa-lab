"""Fill IEEE paper numbers from executed JSON results and make a comparison plot."""

from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PAPER = ROOT / "paper"


def read(name: str):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def main() -> None:
    vqa = read("scale4000_summary.json")
    gqa = read("gqa_summary.json")
    comparison = read("dataset_comparison.json")
    cost = read("cost_table.json")
    if vqa["train_images"] != gqa["train_images"] or \
       abs(vqa["train_questions"] - gqa["train_questions"]) > 100:
        raise ValueError("The paper requires matched-size 4,000-image subsets")
    if vqa["dev_images"] != 800 or gqa["dev_images"] != 800:
        raise ValueError("Unexpected development image count")
    assert all(name in gqa["by_question_type"]
               for name in ("query", "verify", "logical", "choose", "compare"))
    for name, summary in (("vqa_v2", vqa), ("gqa", gqa)):
        observed = comparison["datasets"][name]["filtered_dev"]
        for mode in ("text", "fusion"):
            if abs(summary["scores"][mode]["filtered_dev"]["exact_match"]
                   - observed[f"{mode}_accuracy"]) > 1e-12:
                raise ValueError(f"Summary and paired comparison disagree for {name}/{mode}")

    gqa_cmp = comparison["datasets"]["gqa"]["filtered_dev"]
    macros = {
        "GQATextFiltered": 100 * gqa["scores"]["text"]["filtered_dev"]["exact_match"],
        "GQAFusionFiltered": 100 * gqa["scores"]["fusion"]["filtered_dev"]["exact_match"],
        "GQATextAll": 100 * gqa["scores"]["text"]["unfiltered_dev"]["exact_match"],
        "GQAFusionAll": 100 * gqa["scores"]["fusion"]["unfiltered_dev"]["exact_match"],
        "GQAGain": 100 * gqa_cmp["fusion_minus_text"],
        "GQAGainLow": 100 * gqa_cmp["image_bootstrap_95pct_ci"][0],
        "GQAGainHigh": 100 * gqa_cmp["image_bootstrap_95pct_ci"][1],
        "GQASeenAnswers": gqa["train_observed_answers"],
        "GQAUnseenDev": gqa["dev_unseen_class_questions"],
        "GQASelectionEpoch": gqa["best_epoch"]["fusion"],
        "GQAMajority": 100 * gqa["majority_unfiltered_accuracy"],
    }
    for question_type in ("query", "verify", "logical", "choose", "compare"):
        macros[f"GQA{question_type.title()}Acc"] = (
            100 * gqa["by_question_type"][question_type]["fusion"]["exact_match"])
    lines = ["% Generated from results/gqa_summary.json and results/dataset_comparison.json."]
    for key, value in macros.items():
        formatted = (str(Decimal(str(value)).quantize(Decimal("0.01"),
                                                   rounding=ROUND_HALF_UP))
                     if isinstance(value, float) else str(value))
        lines.append(f"\\newcommand{{\\{key}}}{{{formatted}}}")
    (PAPER / "generated_results.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    labels = {"text": "Text only", "fusion": "Frozen image + text",
              "finetune": "Last visual block tuned"}
    rows = ["% Generated from results/cost_table.json."]
    for mode, label in labels.items():
        item = cost["groups"][mode]
        rows.append(
            f"{label} & {item['total_resident_params']/1e6:.3f} & "
            f"{item['trainable_params']/1e6:.3f} & "
            f"{item['trainable_percent_of_total']:.2f} & "
            f"{item['macs']/1e9:.3f} & "
            f"{item['latency_ms_median']:.2f} & "
            f"{item['peak_cuda_allocated_mib']:.1f}\\\\")
    (PAPER / "table4_rows.tex").write_text(
        "\n".join(rows) + "\n", encoding="utf-8", newline="\n")
    paper_path = PAPER / "main.tex"
    paper_text = paper_path.read_text(encoding="utf-8")
    start_marker = "% BEGIN GENERATED COST ROWS"
    end_marker = "% END GENERATED COST ROWS"
    if paper_text.count(start_marker) != 1 or paper_text.count(end_marker) != 1:
        raise ValueError("Paper cost-row markers missing or duplicated")
    before, remainder = paper_text.split(start_marker, 1)
    _, after = remainder.split(end_marker, 1)
    paper_path.write_text(before + start_marker + "\n" + "\n".join(rows[1:])
                          + "\n" + end_marker + after, encoding="utf-8", newline="\n")

    names = ["VQA v2", "GQA"]
    points = [comparison["datasets"][key]["filtered_dev"]
              for key in ("vqa_v2", "gqa")]
    gains = [100 * point["fusion_minus_text"] for point in points]
    lower = [gain - 100 * point["image_bootstrap_95pct_ci"][0]
             for gain, point in zip(gains, points)]
    upper = [100 * point["image_bootstrap_95pct_ci"][1] - gain
             for gain, point in zip(gains, points)]
    fig, axis = plt.subplots(figsize=(5.7, 2.8))
    axis.barh(names, gains, color=["#245b9a", "#147d77"], height=0.46)
    axis.errorbar(gains, names, xerr=[lower, upper], fmt="none", color="#172a3c",
                  capsize=5, linewidth=1.5)
    for y, gain in zip(names, gains):
        axis.text(gain + max(upper) + 0.45, y, f"+{gain:.2f} pp", va="center", fontsize=10)
    axis.axvline(0, color="#9ba9b5", linewidth=0.8)
    axis.set_xlabel("Frozen image + text minus text-only Exact Match (percentage points)")
    axis.set_xlim(min(0, min(gain - low for gain, low in zip(gains, lower)) - 1),
                  max(gain + high for gain, high in zip(gains, upper)) + 4)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", alpha=0.16)
    fig.tight_layout()
    target = PAPER / "figures" / "image_gains.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=200)
    plt.close(fig)
    print("Wrote", PAPER / "generated_results.tex", PAPER / "table4_rows.tex", target)


if __name__ == "__main__":
    main()
