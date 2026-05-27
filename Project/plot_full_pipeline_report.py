import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap


EMOTIONS = [
    "anger",
    "boredom",
    "disgust",
    "fear",
    "guilt",
    "joy",
    "neutral",
    "pride",
    "relief",
    "sadness",
    "shame",
    "surprise",
    "trust",
]

APPRAISALS = [
    "predict_event",
    "pleasantness",
    "other_responsblt",
    "chance_control",
    "suddenness",
    "familiarity",
    "unpleasantness",
    "goal_relevance",
    "self_responsblt",
    "predict_conseq",
    "goal_support",
    "urgency",
    "self_control",
    "other_control",
    "accept_conseq",
    "standards",
    "social_norms",
    "attention",
    "not_consider",
    "effort",
]

PALETTE = {
    "ink": "#20242a",
    "muted": "#69707a",
    "grid": "#d9ded6",
    "paper": "#f7f7f2",
    "panel": "#ffffff",
    "blue": "#31688e",
    "green": "#35a86b",
    "orange": "#e08a34",
    "red": "#c55252",
    "purple": "#7d5ba6",
    "teal": "#236a62",
}


def parse_args():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Create a report for the generic HF full-pipeline reproduction.")
    parser.add_argument("--results_dir", default=str(project_dir / "results"))
    parser.add_argument("--outputs_dir", default=str(project_dir / "outputs_full_hf"))
    parser.add_argument("--output_prefix", default=str(project_dir / "results" / "full_pipeline_replication_report"))
    parser.add_argument("--models", nargs="*", default=None, help="Optional model_short_name list to include.")
    parser.add_argument("--include_smoke", action="store_true")
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def model_label(name, max_len=25):
    label = name.replace("-Instruct", "").replace("-Chat-v1.0", "")
    if len(label) > max_len:
        return label[: max_len - 1] + "."
    return label


def setup_axis(ax):
    ax.set_facecolor(PALETTE["panel"])
    for spine in ax.spines.values():
        spine.set_color("#cfd5cc")
        spine.set_linewidth(0.8)
    ax.tick_params(colors=PALETTE["ink"], labelsize=8)


def load_summaries(args):
    summaries = []
    for path in sorted(Path(args.results_dir).glob("*full_pipeline_summary.json")):
        with open(path, "r", encoding="utf-8") as f:
            item = json.load(f)
        name = item.get("model_short_name", path.stem)
        if args.models and name not in args.models:
            continue
        if not args.include_smoke and "smoke" in name.lower():
            continue
        if item.get("status") != "completed":
            continue
        item["_path"] = str(path)
        summaries.append(item)

    summaries.sort(key=lambda x: x["model_short_name"])
    if not summaries:
        raise FileNotFoundError(f"No completed full-pipeline summaries found in {args.results_dir}")
    return summaries


def model_output_dir(summary, args):
    return Path(args.outputs_dir) / summary["model_short_name"]


def load_pt(path):
    path = Path(path)
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def relative_x(layers, num_layers):
    denom = max(1, num_layers - 1)
    return np.asarray(layers, dtype=float) / denom


def plot_title(ax, summaries):
    ax.axis("off")
    best = max(summaries, key=lambda x: x.get("emotion_probe", {}).get("best_test_accuracy", 0.0))
    subtitle = (
        f"{len(summaries)} completed models, enVent data, generic HF block-output hooks. "
        f"Best linear probe: {best['model_short_name']} L{best['emotion_probe']['best_layer']} "
        f"({best['emotion_probe']['best_test_accuracy']:.1%})."
    )
    ax.text(0.0, 0.72, "Extended Emotion Pipeline Reproduction", fontsize=23, fontweight="bold", color=PALETTE["ink"])
    ax.text(0.0, 0.34, subtitle, fontsize=10.5, color=PALETTE["muted"])
    ax.text(
        0.0,
        0.04,
        "This report covers filtering, appraisal-to-emotion regression/classification, linear and nonlinear probes, zero/random interventions, activation patching, emotion promotion, and simplified appraisal surgery.",
        fontsize=8.6,
        color=PALETTE["muted"],
    )


def plot_metric_table(ax, summaries):
    ax.axis("off")
    rows = []
    for item in summaries:
        bbox = item.get("bbox_appraisal_to_emotion", {})
        lin = item.get("emotion_probe", {})
        nonlin = item.get("nonlinear_emotion_probe", {})
        app = item.get("appraisal_probe", {})
        zero = item.get("zero_intervention", {})
        patch = item.get("activation_patching", {})
        rows.append(
            [
                model_label(item["model_short_name"], 23),
                f"{item['num_filtered_examples']}/{item['num_input_examples']}",
                f"{item['filter_accuracy']:.1%}",
                f"{bbox.get('accuracy_test', float('nan')):.1%}",
                f"L{lin.get('best_layer', '-')}: {lin.get('best_test_accuracy', float('nan')):.1%}",
                f"L{nonlin.get('best_layer', '-')}: {nonlin.get('best_test_accuracy', float('nan')):.1%}",
                f"{app.get('mean_best_r2_test', float('nan')):.3f}",
                f"L{zero.get('strongest_center_layer', '-')}: {zero.get('mean_gold_prob_delta', float('nan')):+.3f}",
                f"L{patch.get('best_center_layer', '-')}: {patch.get('mean_source_prob_gain', float('nan')):+.3f}",
            ]
        )

    table = ax.table(
        cellText=rows,
        colLabels=["Model", "Kept", "Keep", "BBox", "Linear", "MLP", "App R2", "Zero pD", "Patch p+"],
        cellLoc="center",
        loc="center",
        colWidths=[0.19, 0.13, 0.09, 0.09, 0.12, 0.12, 0.08, 0.09, 0.09],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6.7)
    table.scale(1.0, 1.45)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d7ddd4")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#edf2ed")
            cell.set_text_props(weight="bold", color=PALETTE["ink"])
        else:
            cell.set_facecolor("#ffffff" if row % 2 else "#fbfbf6")
            cell.set_text_props(color=PALETTE["ink"])


def plot_emotion_curves(ax, summaries, args, colors):
    setup_axis(ax)
    for idx, item in enumerate(summaries):
        out_dir = model_output_dir(item, args)
        linear = load_pt(out_dir / "emotion_probe_block_last.pt")
        nonlinear = load_pt(out_dir / "nonlinear_emotion_probe_block_last.pt")
        color = colors[idx % len(colors)]
        if linear:
            rows = sorted(linear["results"], key=lambda row: row["layer"])
            layers = [row["layer"] for row in rows]
            test = [row["accuracy_test"] for row in rows]
            ax.plot(relative_x(layers, item["num_layers"]), test, color=color, linewidth=2.4, label=f"{model_label(item['model_short_name'], 18)} linear")
        if nonlinear:
            rows = sorted(nonlinear["results"], key=lambda row: row["layer"])
            layers = [row["layer"] for row in rows]
            test = [row["accuracy_test"] for row in rows]
            ax.plot(relative_x(layers, item["num_layers"]), test, color=color, linewidth=1.8, linestyle="--", label=f"{model_label(item['model_short_name'], 18)} MLP")
    ax.set_title("Emotion Probe Accuracy by Relative Depth", fontsize=11.5, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel("Relative layer depth", color=PALETTE["ink"])
    ax.set_ylabel("Test accuracy", color=PALETTE["ink"])
    ax.set_ylim(0, 1.03)
    ax.grid(color=PALETTE["grid"], linewidth=0.8, alpha=0.75)
    ax.legend(frameon=False, fontsize=7.4, ncol=2, loc="lower right")


def appraisal_mean_curve(bundle):
    if not bundle:
        return [], []
    per_layer = {}
    for rows in bundle["results"].values():
        for row in rows:
            per_layer.setdefault(int(row["layer"]), []).append(float(row["r2_test"]))
    layers = sorted(per_layer)
    means = [float(np.mean(per_layer[layer])) for layer in layers]
    return layers, means


def plot_appraisal_curve(ax, summaries, args, colors):
    setup_axis(ax)
    for idx, item in enumerate(summaries):
        bundle = load_pt(model_output_dir(item, args) / "appraisal_probe_block_last.pt")
        layers, means = appraisal_mean_curve(bundle)
        if not layers:
            continue
        ax.plot(
            relative_x(layers, item["num_layers"]),
            means,
            color=colors[idx % len(colors)],
            linewidth=2.3,
            marker="o",
            markersize=3,
            label=model_label(item["model_short_name"], 18),
        )
    ax.axhline(0, color="#b8beb6", linewidth=0.8)
    ax.set_title("Mean Appraisal Probe R2 by Relative Depth", fontsize=11.5, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel("Relative layer depth", color=PALETTE["ink"])
    ax.set_ylabel("Mean test R2", color=PALETTE["ink"])
    ax.grid(color=PALETTE["grid"], linewidth=0.8, alpha=0.75)
    ax.legend(frameon=False, fontsize=7.8, loc="best")


def plot_top_appraisals(ax, summaries, colors):
    setup_axis(ax)
    scores_by_model = []
    all_scores = {}
    for item in summaries:
        best = item.get("appraisal_probe", {}).get("best_by_appraisal", {})
        scores = {name: float(row["best_r2_test"]) for name, row in best.items()}
        scores_by_model.append(scores)
        for name, value in scores.items():
            all_scores[name] = max(all_scores.get(name, -1e9), value)
    selected = [name for name, _ in sorted(all_scores.items(), key=lambda kv: kv[1], reverse=True)[:8]]
    x = np.arange(len(selected))
    width = 0.78 / max(1, len(summaries))
    for idx, (item, scores) in enumerate(zip(summaries, scores_by_model)):
        offset = (idx - (len(summaries) - 1) / 2) * width
        values = [scores.get(name, 0.0) for name in selected]
        ax.bar(x + offset, values, width=width, color=colors[idx % len(colors)], alpha=0.88, label=model_label(item["model_short_name"], 17))
    ax.axhline(0, color="#b8beb6", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(selected, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("Best test R2", color=PALETTE["ink"])
    ax.set_title("Most Decodable Appraisals", fontsize=11.5, fontweight="bold", color=PALETTE["ink"])
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, alpha=0.75)
    ax.legend(frameon=False, fontsize=7.4, loc="upper right")


def load_effect_curve(path, metric_name):
    bundle = load_pt(path)
    if not bundle:
        return [], []
    centers = sorted(bundle)
    values = [float(bundle[c]["metrics"][metric_name] if "metrics" in bundle[c] else bundle[c][metric_name]) for c in centers]
    return centers, values


def plot_causal_effects(ax, summaries, args, colors):
    setup_axis(ax)
    for idx, item in enumerate(summaries):
        color = colors[idx % len(colors)]
        out_dir = model_output_dir(item, args)
        centers, zero = load_effect_curve(out_dir / "zero_intervention_block_last.pt", "mean_gold_prob_delta")
        if centers:
            ax.plot(relative_x(centers, item["num_layers"]), zero, color=color, linewidth=2.2, label=f"{model_label(item['model_short_name'], 15)} zero")
        centers, patch = load_effect_curve(out_dir / "activation_patching_block_last.pt", "mean_source_prob_gain")
        if centers:
            ax.plot(relative_x(centers, item["num_layers"]), patch, color=color, linewidth=2.0, linestyle="--", label=f"{model_label(item['model_short_name'], 15)} patch")
    ax.axhline(0, color="#b8beb6", linewidth=0.8)
    ax.set_title("Causal Tests by Relative Depth", fontsize=11.5, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel("Relative center layer", color=PALETTE["ink"])
    ax.set_ylabel("Probability delta", color=PALETTE["ink"])
    ax.grid(color=PALETTE["grid"], linewidth=0.8, alpha=0.75)
    ax.legend(frameon=False, fontsize=6.7, loc="best")


def plot_promotion(ax, summaries, colors):
    setup_axis(ax)
    x = np.arange(4)
    emotions = ["anger", "joy", "fear", "sadness"]
    width = 0.78 / max(1, len(summaries))
    for idx, item in enumerate(summaries):
        values = [
            item.get("emotion_promotion", {}).get(emotion, {}).get("mean_promoted_prob_delta", 0.0)
            for emotion in emotions
        ]
        offset = (idx - (len(summaries) - 1) / 2) * width
        ax.bar(x + offset, values, width=width, color=colors[idx % len(colors)], alpha=0.88, label=model_label(item["model_short_name"], 15))
    ax.axhline(0, color="#b8beb6", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(emotions, rotation=25, ha="right", fontsize=7.5)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Best p delta", color=PALETTE["ink"])
    ax.set_title("Emotion Promotion", fontsize=11.5, fontweight="bold", color=PALETTE["ink"])
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=0.8, alpha=0.75)
    ax.legend(frameon=False, fontsize=6.7, loc="upper left")


def confusion_counts(gold_ids, pred_ids):
    matrix = np.zeros((len(EMOTIONS), len(EMOTIONS)), dtype=np.int64)
    for gold, pred in zip(gold_ids, pred_ids):
        gold = int(gold)
        pred = int(pred)
        if 0 <= gold < len(EMOTIONS) and 0 <= pred < len(EMOTIONS):
            matrix[gold, pred] += 1
    return matrix


def normalize_rows(matrix):
    totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals != 0)


def plot_confusion(ax, summary, args):
    setup_axis(ax)
    bundle = load_pt(model_output_dir(summary, args) / "clean_emotion_logits.pt")
    if not bundle or "gold_ids_all" not in bundle or "pred_ids_all" not in bundle:
        ax.axis("off")
        ax.text(0.5, 0.5, "No clean logits bundle found", ha="center", va="center", color=PALETTE["muted"])
        return

    matrix = confusion_counts(bundle["gold_ids_all"], bundle["pred_ids_all"])
    normalized = normalize_rows(matrix)
    cmap = LinearSegmentedColormap.from_list("full_cm", ["#f7f7f2", "#dfeadf", "#79b88b", "#236a62"])
    im = ax.imshow(normalized, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_title(f"{summary['model_short_name']} In-domain Prediction Confusion", fontsize=11.5, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel("Predicted emotion", color=PALETTE["ink"])
    ax.set_ylabel("Gold emotion", color=PALETTE["ink"])
    ax.set_xticks(np.arange(len(EMOTIONS)))
    ax.set_yticks(np.arange(len(EMOTIONS)))
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right", fontsize=7)
    ax.set_yticklabels(EMOTIONS, fontsize=7)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = normalized[i, j]
            if value >= 0.20 or (i == j and value >= 0.05):
                ax.text(
                    j,
                    i,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    fontsize=6.2,
                    color="white" if value > 0.45 else PALETTE["ink"],
                    weight="bold" if i == j else "normal",
                )
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(labelsize=7, colors=PALETTE["muted"])
    cbar.outline.set_edgecolor("#cfd5cc")


def add_footer(fig):
    footer = (
        "Generated from outputs_full_hf/* and results/*full_pipeline_summary.json. "
        "Generic HF approximation uses final-token block-output hooks; exact official loc3/loc6 hooks, attention-weight analysis, and projection-constrained appraisal surgery are not included here."
    )
    fig.text(0.035, 0.018, footer, fontsize=7.5, color=PALETTE["muted"])


def create_report(args):
    summaries = load_summaries(args)
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"], PALETTE["purple"], PALETTE["red"]]

    fig = plt.figure(figsize=(18, 16.2), dpi=args.dpi, facecolor=PALETTE["paper"])
    grid = fig.add_gridspec(
        4,
        4,
        height_ratios=[0.72, 1.55, 1.45, 2.35],
        hspace=0.46,
        wspace=0.34,
        left=0.045,
        right=0.985,
        top=0.955,
        bottom=0.08,
    )

    plot_title(fig.add_subplot(grid[0, :2]), summaries)
    plot_metric_table(fig.add_subplot(grid[0, 2:]), summaries)
    plot_emotion_curves(fig.add_subplot(grid[1, :2]), summaries, args, colors)
    plot_appraisal_curve(fig.add_subplot(grid[1, 2:]), summaries, args, colors)
    plot_top_appraisals(fig.add_subplot(grid[2, :2]), summaries, colors)
    plot_causal_effects(fig.add_subplot(grid[2, 2]), summaries, args, colors)
    plot_promotion(fig.add_subplot(grid[2, 3]), summaries, colors)

    cm_summaries = sorted(summaries, key=lambda item: item.get("filter_accuracy", 0.0), reverse=True)[:2]
    cm_axes = [fig.add_subplot(grid[3, :2]), fig.add_subplot(grid[3, 2:])]
    for ax, summary in zip(cm_axes, cm_summaries):
        plot_confusion(ax, summary, args)
    for ax in cm_axes[len(cm_summaries) :]:
        ax.axis("off")

    add_footer(fig)
    output_prefix = Path(args.output_prefix)
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = output_prefix.with_suffix(".pdf")
    png_path = output_prefix.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)
    return pdf_path, png_path


def main():
    args = parse_args()
    pdf_path, png_path = create_report(args)
    print(f"Saved {pdf_path}")
    print(f"Saved {png_path}")


if __name__ == "__main__":
    main()
