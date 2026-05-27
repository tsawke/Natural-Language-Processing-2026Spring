import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "ink": "#20242a",
    "muted": "#69707a",
    "grid": "#d9ded6",
    "paper": "#f7f7f2",
    "blue": "#31688e",
    "green": "#35a86b",
    "orange": "#e08a34",
    "red": "#c55252",
    "purple": "#7d5ba6",
}


def parse_args():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Aggregate error-centric probing reports.")
    parser.add_argument("--results_dir", default=str(project_dir / "results"))
    parser.add_argument("--output_prefix", default=str(project_dir / "results" / "error_probe_aggregate_report"))
    parser.add_argument("--models", nargs="*", default=None)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def model_label(name, max_len=24):
    label = name.replace("-error", "").replace("-Instruct", "")
    if len(label) > max_len:
        return label[: max_len - 1] + "."
    return label


def load_summaries(args):
    summaries = []
    for path in sorted(Path(args.results_dir).glob("*_error_probe_results.json")):
        item = load_json(path)
        name = item.get("model_short_name", path.stem)
        if "smoke" in name.lower():
            continue
        if args.models and name not in args.models:
            continue
        if item.get("status") != "completed":
            continue
        item["_path"] = str(path)
        summaries.append(item)
    summaries.sort(key=lambda item: item.get("filter_accuracy", 0.0), reverse=True)
    if not summaries:
        raise FileNotFoundError(f"No completed *_error_probe_results.json files found in {args.results_dir}")
    return summaries


def metric_value(summary, key):
    item = summary["error_alignment"].get(key)
    if not item:
        return np.nan
    return float(item["value"])


def metric_layer(summary, key):
    item = summary["error_alignment"].get(key)
    if not item:
        return "-"
    return str(item["layer"])


def family_curve(summary, family_name, metric):
    family = summary["families"].get(family_name, {})
    rows = family.get("results", [])
    if not rows:
        return np.array([]), np.array([])
    layers = np.array([row["layer"] for row in rows], dtype=float)
    denom = max(1.0, float(layers.max()))
    x = layers / denom
    y = np.array([np.nan if row.get(metric) is None else row[metric] for row in rows], dtype=float)
    return x, y


def setup_axis(ax):
    ax.set_facecolor("#ffffff")
    for spine in ax.spines.values():
        spine.set_color("#cfd5cc")
        spine.set_linewidth(0.8)
    ax.tick_params(colors=PALETTE["ink"], labelsize=8)


def plot_title(ax, summaries):
    ax.axis("off")
    verdicts = {}
    for item in summaries:
        verdict = item["error_alignment"].get("verdict", "unknown")
        verdicts[verdict] = verdicts.get(verdict, 0) + 1
    verdict_text = ", ".join(f"{k}: {v}" for k, v in verdicts.items())
    ax.text(0.0, 0.70, "Error-centric Linear Probe Extension", fontsize=23, fontweight="bold", color=PALETTE["ink"])
    ax.text(
        0.0,
        0.31,
        f"{len(summaries)} completed models. Main verdict counts: {verdict_text}.",
        fontsize=10.5,
        color=PALETTE["muted"],
    )
    ax.text(
        0.0,
        0.02,
        "Gold-label probes test whether hidden states preserve human labels on wrong samples; model-pred probes test whether hidden states encode the model's own output decision.",
        fontsize=8.8,
        color=PALETTE["muted"],
    )


def plot_metric_table(ax, summaries):
    ax.axis("off")
    rows = []
    for item in summaries:
        rows.append(
            [
                model_label(item["model_short_name"], 21),
                f"{item['num_correct']}/{item['num_examples']}",
                f"{item['filter_accuracy']:.1%}",
                f"{metric_value(item, 'gold_all_best_wrong_gold_acc'):.1%}",
                f"{metric_value(item, 'model_pred_all_best_wrong_pred_acc'):.1%}",
                f"{metric_value(item, 'correct_gold_best_wrong_transfer_gold_acc'):.1%}",
                f"{metric_value(item, 'correct_gold_best_wrong_transfer_model_pred_agreement'):.1%}",
            ]
        )
    table = ax.table(
        cellText=rows,
        colLabels=["Model", "Correct", "Keep", "Wrong->Gold", "Wrong->Model", "Correct->Wrong Gold", "Correct->Wrong Model"],
        cellLoc="center",
        loc="center",
        colWidths=[0.20, 0.13, 0.09, 0.13, 0.13, 0.16, 0.16],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6.8)
    table.scale(1.0, 1.45)
    for (row, _col), cell in table.get_celld().items():
        cell.set_edgecolor("#d7ddd4")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#edf2ed")
            cell.set_text_props(weight="bold", color=PALETTE["ink"])
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#fbfbf6")
            cell.set_text_props(color=PALETTE["ink"])


def plot_error_bars(ax, summaries):
    setup_axis(ax)
    names = [model_label(item["model_short_name"], 16) for item in summaries]
    x = np.arange(len(summaries))
    width = 0.22
    gold_wrong = [metric_value(item, "gold_all_best_wrong_gold_acc") for item in summaries]
    pred_wrong = [metric_value(item, "model_pred_all_best_wrong_pred_acc") for item in summaries]
    transfer_gold = [metric_value(item, "correct_gold_best_wrong_transfer_gold_acc") for item in summaries]
    ax.bar(x - width, gold_wrong, width=width, color=PALETTE["blue"], label="wrong -> gold")
    ax.bar(x, pred_wrong, width=width, color=PALETTE["orange"], label="wrong -> model pred")
    ax.bar(x + width, transfer_gold, width=width, color=PALETTE["green"], label="correct-trained -> wrong gold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Best accuracy", color=PALETTE["ink"])
    ax.set_title("Which label is more linearly decodable on wrong samples?", fontsize=11.5, fontweight="bold", color=PALETTE["ink"])
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, alpha=0.75)
    ax.legend(frameon=False, fontsize=8, loc="upper right")


def plot_confidence(ax, summaries):
    setup_axis(ax)
    names = [model_label(item["model_short_name"], 16) for item in summaries]
    x = np.arange(len(summaries))
    width = 0.35
    correct = [item["mean_confidence_correct"] for item in summaries]
    wrong = [item["mean_confidence_wrong"] for item in summaries]
    ax.bar(x - width / 2, correct, width=width, color=PALETTE["green"], label="correct")
    ax.bar(x + width / 2, wrong, width=width, color=PALETTE["red"], label="wrong")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Mean max probability", color=PALETTE["ink"])
    ax.set_title("Model confidence", fontsize=11.5, fontweight="bold", color=PALETTE["ink"])
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, alpha=0.75)
    ax.legend(frameon=False, fontsize=8, loc="upper left")


def plot_wrong_curves(ax, summaries):
    setup_axis(ax)
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["purple"], PALETTE["orange"], PALETTE["red"]]
    for idx, item in enumerate(summaries):
        color = colors[idx % len(colors)]
        x, y = family_curve(item, "gold_all", "test_wrong_target_acc")
        if len(x):
            ax.plot(x, y, color=color, linewidth=2.0, label=f"{model_label(item['model_short_name'], 14)} gold")
        x, y = family_curve(item, "model_pred_all", "test_wrong_target_acc")
        if len(x):
            ax.plot(x, y, color=color, linewidth=2.0, linestyle="--", label=f"{model_label(item['model_short_name'], 14)} model")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Relative depth", color=PALETTE["ink"])
    ax.set_ylabel("Wrong-subset accuracy", color=PALETTE["ink"])
    ax.set_title("Wrong-sample decodability across depth", fontsize=11.5, fontweight="bold", color=PALETTE["ink"])
    ax.grid(color=PALETTE["grid"], linewidth=0.8, alpha=0.75)
    ax.legend(frameon=False, fontsize=6.8, ncol=2, loc="best")


def plot_transfer_curves(ax, summaries):
    setup_axis(ax)
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["purple"], PALETTE["orange"], PALETTE["red"]]
    for idx, item in enumerate(summaries):
        color = colors[idx % len(colors)]
        x, y = family_curve(item, "correct_gold", "wrong_transfer_target_acc")
        if len(x):
            ax.plot(x, y, color=color, linewidth=2.0, label=f"{model_label(item['model_short_name'], 14)} gold")
        x, y = family_curve(item, "correct_gold", "wrong_transfer_model_pred_agreement")
        if len(x):
            ax.plot(x, y, color=color, linewidth=2.0, linestyle="--", label=f"{model_label(item['model_short_name'], 14)} model")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Relative depth", color=PALETTE["ink"])
    ax.set_ylabel("Transfer accuracy/agreement", color=PALETTE["ink"])
    ax.set_title("Correct-trained probe transferred to wrong samples", fontsize=11.5, fontweight="bold", color=PALETTE["ink"])
    ax.grid(color=PALETTE["grid"], linewidth=0.8, alpha=0.75)
    ax.legend(frameon=False, fontsize=6.8, ncol=2, loc="best")


def create_report(args):
    summaries = load_summaries(args)
    fig = plt.figure(figsize=(17, 12.5), dpi=args.dpi, facecolor=PALETTE["paper"])
    grid = fig.add_gridspec(
        3,
        4,
        height_ratios=[0.65, 1.35, 1.65],
        hspace=0.44,
        wspace=0.34,
        left=0.05,
        right=0.985,
        top=0.94,
        bottom=0.08,
    )
    plot_title(fig.add_subplot(grid[0, :2]), summaries)
    plot_metric_table(fig.add_subplot(grid[0, 2:]), summaries)
    plot_error_bars(fig.add_subplot(grid[1, :2]), summaries)
    plot_confidence(fig.add_subplot(grid[1, 2:]), summaries)
    plot_wrong_curves(fig.add_subplot(grid[2, :2]), summaries)
    plot_transfer_curves(fig.add_subplot(grid[2, 2:]), summaries)

    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = output_prefix.with_suffix(".png")
    pdf_path = output_prefix.with_suffix(".pdf")
    fig.savefig(png_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return summaries, pdf_path, png_path


def save_md(summaries, output_path):
    rows = []
    for item in summaries:
        rows.append(
            {
                "model": item["model_short_name"],
                "correct": item["num_correct"],
                "total": item["num_examples"],
                "keep_rate": item["filter_accuracy"],
                "wrong_gold_acc": metric_value(item, "gold_all_best_wrong_gold_acc"),
                "wrong_gold_layer": metric_layer(item, "gold_all_best_wrong_gold_acc"),
                "wrong_model_acc": metric_value(item, "model_pred_all_best_wrong_pred_acc"),
                "wrong_model_layer": metric_layer(item, "model_pred_all_best_wrong_pred_acc"),
                "correct_transfer_gold": metric_value(item, "correct_gold_best_wrong_transfer_gold_acc"),
                "correct_transfer_model": metric_value(item, "correct_gold_best_wrong_transfer_model_pred_agreement"),
                "confidence_correct": item["mean_confidence_correct"],
                "confidence_wrong": item["mean_confidence_wrong"],
                "verdict": item["error_alignment"]["verdict"],
            }
        )
    df = pd.DataFrame(rows)
    lines = [
        "# Error-centric probing aggregate report",
        "",
        "## Summary",
        "",
        "The extension probes wrong samples directly using two targets: human gold labels and the model's own predicted labels.",
        "Across completed models, wrong-sample hidden states are more linearly decodable as the model's own predictions than as the human labels.",
        "This supports an interpretation that many errors are already reflected in the internal representation/readout direction, not only in a final accidental token choice.",
        "",
        "## Metrics",
        "",
        "| Model | Correct | Keep | Wrong->Gold | Wrong->Model | Correct-trained->Wrong Gold | Correct-trained->Wrong Model | Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['correct']}/{row['total']} | {row['keep_rate']:.1%} | "
            f"L{row['wrong_gold_layer']} {row['wrong_gold_acc']:.1%} | "
            f"L{row['wrong_model_layer']} {row['wrong_model_acc']:.1%} | "
            f"{row['correct_transfer_gold']:.1%} | {row['correct_transfer_model']:.1%} | "
            f"`{row['verdict']}` |"
        )
    lines.extend(
        [
            "",
            "## Interpretation for the project",
            "",
            "- The original reproduction showed that correct/in-domain samples have highly decodable emotion representations.",
            "- This extension shows that wrong samples are not simply random failures: their hidden states usually make the model's wrong label easier to decode than the human label.",
            "- A correct-trained gold probe transfers poorly to wrong samples, while its outputs often agree with the model's wrong prediction. This suggests a distribution shift between successful and failed internal emotion states.",
            "- For the final report, this can be framed as an error-source analysis: the model often forms an internally consistent but wrong emotion representation, especially around middle-to-late layers.",
            "",
            "## Output files",
            "",
            "- `Project/run_error_probe_hf.py`: per-model error-centric probing runner",
            "- `Project/plot_error_probe_report.py`: aggregate report generator",
            "- `Project/results/error_probe_aggregate_report.png`",
            "- `Project/results/error_probe_aggregate_report.pdf`",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    df.to_csv(output_path.with_suffix(".csv"), index=False)


def main():
    args = parse_args()
    summaries, pdf_path, png_path = create_report(args)
    md_path = Path(args.output_prefix).with_suffix(".md")
    save_md(summaries, md_path)
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")
    print(f"Saved {md_path}")
    print(f"Saved {md_path.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
