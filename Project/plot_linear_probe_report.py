import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
}


def model_label(model_name, max_len=24):
    label = model_name.replace("-Instruct", "").replace("-Chat-v1.0", "")
    if len(label) > max_len:
        return label[: max_len - 1] + "."
    return label


def parse_args():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Create a polished one-page report for linear probe results."
    )
    parser.add_argument("--results_dir", default=str(project_dir / "results"))
    parser.add_argument("--outputs_hf_dir", default=str(project_dir / "emo-llm" / "outputs_hf"))
    parser.add_argument("--data_path", default=str(project_dir / "emo-llm" / "data" / "enVent_gen_Data.csv"))
    parser.add_argument("--output_prefix", default=str(project_dir / "results" / "all_models_linear_probe_report"))
    parser.add_argument("--models", nargs="*", default=None, help="Optional model_short_name list to include.")
    parser.add_argument("--max_confusions", type=int, default=2)
    parser.add_argument("--dpi", type=int, default=220)
    return parser.parse_args()


def slugify_model_name(model_name):
    return model_name.lower().replace("-", "_")


def load_summaries(results_dir, selected_models=None):
    summaries = []
    for path in sorted(Path(results_dir).glob("*linear_probe_results.json")):
        with open(path, "r", encoding="utf-8") as f:
            item = json.load(f)
        if "results" not in item:
            continue
        model_name = item.get("model_short_name", path.stem)
        if selected_models and model_name not in selected_models:
            continue
        item["_path"] = path
        item["_prefix"] = path.name.replace("_linear_probe_results.json", "")
        summaries.append(item)

    summaries.sort(key=lambda x: x["model_short_name"])
    if not summaries:
        raise FileNotFoundError(f"No linear probe result JSON files found in {results_dir}")
    return summaries


def load_gold_ids(data_path):
    path = Path(data_path)
    if not path.exists():
        return None
    emotion_to_id = {emotion: idx for idx, emotion in enumerate(EMOTIONS)}
    data = pd.read_csv(path, encoding="ISO-8859-1")
    data["emotion"] = data["emotion"].replace("no-emotion", "neutral")
    data = data[data["emotion"].isin(emotion_to_id)].copy()
    return data["emotion"].map(emotion_to_id).astype(int).to_numpy()


def find_pt_path(summary, results_dir, outputs_hf_dir):
    candidates = [
        Path(results_dir) / f"{summary['_prefix']}_linear_probe_results.pt",
        Path(outputs_hf_dir) / summary["model_short_name"] / "linear_probe_results.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_prediction_bundle(summary, results_dir, outputs_hf_dir, fallback_gold_ids):
    path = find_pt_path(summary, results_dir, outputs_hf_dir)
    if path is None:
        return None

    bundle = torch.load(path, map_location="cpu", weights_only=False)
    pred_ids = bundle.get("pred_ids")
    if pred_ids is None:
        return None
    pred_ids = pred_ids.detach().cpu().numpy()

    gold_ids = bundle.get("gold_ids_all")
    if gold_ids is not None:
        gold_ids = gold_ids.detach().cpu().numpy()
    else:
        gold_ids = fallback_gold_ids

    if gold_ids is None or len(gold_ids) != len(pred_ids):
        return None

    keep_mask = bundle.get("keep_mask")
    if keep_mask is not None:
        keep_mask = keep_mask.detach().cpu().numpy().astype(bool)

    return {"gold_ids": gold_ids, "pred_ids": pred_ids, "keep_mask": keep_mask, "path": path}


def confusion_counts(gold_ids, pred_ids, num_classes):
    matrix = np.zeros((num_classes, num_classes), dtype=np.int64)
    for gold, pred in zip(gold_ids, pred_ids):
        if 0 <= int(gold) < num_classes and 0 <= int(pred) < num_classes:
            matrix[int(gold), int(pred)] += 1
    return matrix


def normalize_rows(matrix):
    totals = matrix.sum(axis=1, keepdims=True)
    return np.divide(matrix, totals, out=np.zeros_like(matrix, dtype=float), where=totals != 0)


def setup_axis(ax):
    ax.set_facecolor(PALETTE["panel"])
    for spine in ax.spines.values():
        spine.set_color("#cfd5cc")
        spine.set_linewidth(0.8)
    ax.tick_params(colors=PALETTE["ink"], labelsize=8)


def plot_title(ax, summaries, prediction_bundles):
    ax.axis("off")
    broad_summaries = [
        item
        for item in summaries
        if len(item.get("retained_emotions") or [k for k, v in item["class_counts"].items() if v > 0]) >= 10
    ]
    best = max(broad_summaries or summaries, key=lambda x: x["best_test_accuracy"])
    num_with_cm = sum(bundle is not None for bundle in prediction_bundles.values())
    subtitle = (
        f"{len(summaries)} models, official enVent data, default prompt. "
        f"Best broad-class layer: {best['model_short_name']} L{best['best_test_layer']} "
        f"({best['best_test_accuracy']:.1%}). "
        f"In-domain confusion matrices available for {num_with_cm} models."
    )
    ax.text(
        0.0,
        0.72,
        "Linear Emotion Probe Reproduction",
        fontsize=24,
        fontweight="bold",
        color=PALETTE["ink"],
        va="center",
    )
    ax.text(0.0, 0.31, subtitle, fontsize=10.5, color=PALETTE["muted"], va="center")
    ax.text(
        0.0,
        0.02,
        "Solid lines show test accuracy; dotted lines show train accuracy. Confusion matrices are row-normalized model next-token emotion predictions before filtering.",
        fontsize=9,
        color=PALETTE["muted"],
        va="bottom",
    )


def plot_metric_table(ax, summaries):
    ax.axis("off")
    rows = []
    table_font = 6.2 if len(summaries) > 10 else 7.1 if len(summaries) > 6 else 8.2
    row_scale = 1.13 if len(summaries) > 10 else 1.3 if len(summaries) > 6 else 1.55
    for item in summaries:
        retained = item.get("retained_emotions")
        retained_count = len(retained) if retained else sum(1 for v in item["class_counts"].values() if v > 0)
        suffix = "*" if item.get("dropped_filtered_classes") else ""
        rows.append(
            [
                model_label(item["model_short_name"]) + suffix,
                f"{item['num_filtered_examples']}/{item['num_input_examples']}",
                f"{item['filter_accuracy']:.1%}",
                str(retained_count),
                f"{item['best_test_accuracy']:.1%}",
                f"{item['final_layer_test_accuracy']:.1%}",
            ]
        )

    table = ax.table(
        cellText=rows,
        colLabels=["Model", "Kept", "Keep", "Cls", "Best", "Final"],
        cellLoc="center",
        loc="center",
        colWidths=[0.30, 0.18, 0.14, 0.09, 0.15, 0.14],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(table_font)
    table.scale(1.0, row_scale)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d4d9d1")
        cell.set_linewidth(0.6)
        if row == 0:
            cell.set_facecolor("#e9eee8")
            cell.set_text_props(color=PALETTE["ink"], weight="bold")
        else:
            cell.set_facecolor(PALETTE["panel"])
            cell.set_text_props(color=PALETTE["ink"])


def plot_accuracy_lines(ax, summaries):
    setup_axis(ax)
    cmap = plt.get_cmap("tab20")
    for idx, item in enumerate(summaries):
        color = cmap(idx % 20)
        layers = [row["layer"] for row in item["results"]]
        train = [row["accuracy_train"] for row in item["results"]]
        test = [row["accuracy_test"] for row in item["results"]]
        ax.plot(layers, train, color=color, alpha=0.24, linestyle=":", linewidth=1.2)
        ax.plot(layers, test, color=color, marker="o", markersize=2.6, linewidth=1.75, label=model_label(item["model_short_name"], 20))

        best_idx = int(np.argmax(test))
        ax.scatter([layers[best_idx]], [test[best_idx]], s=32, color=color, edgecolor="white", linewidth=0.8, zorder=5)
        if len(summaries) <= 8:
            ax.annotate(
                f"{test[best_idx]:.1%}",
                (layers[best_idx], test[best_idx]),
                xytext=(6, 7),
                textcoords="offset points",
                fontsize=7.5,
                color=color,
                weight="bold",
            )

    ax.axhline(1 / len(EMOTIONS), color="#9aa39a", linewidth=1.0, linestyle="--", alpha=0.6)
    ax.text(0.2, 1 / len(EMOTIONS) + 0.015, "chance", color="#7c857d", fontsize=8)
    ax.set_title("Emotion Probe Accuracy by Layer", fontsize=13, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel("Layer", color=PALETTE["ink"])
    ax.set_ylabel("Accuracy", color=PALETTE["ink"])
    ax.set_ylim(0.0, 1.04)
    ax.grid(True, color=PALETTE["grid"], linewidth=0.8, alpha=0.7)
    legend_cols = 3 if len(summaries) > 8 else 2 if len(summaries) > 4 else 1
    ax.legend(frameon=False, fontsize=7.1, loc="lower center", ncol=legend_cols, bbox_to_anchor=(0.5, 0.02))


def plot_retention(ax, summaries, gold_ids):
    setup_axis(ax)
    if gold_ids is None:
        ax.axis("off")
        ax.text(0.5, 0.5, "Raw labels not found", ha="center", va="center", color=PALETTE["muted"])
        return

    gold_counts = np.bincount(gold_ids, minlength=len(EMOTIONS)).astype(float)
    if len(summaries) > 5:
        matrix = []
        for item in summaries:
            class_counts = np.array([item["class_counts"].get(emotion, 0) for emotion in EMOTIONS], dtype=float)
            matrix.append(np.divide(class_counts, gold_counts, out=np.zeros_like(class_counts), where=gold_counts != 0))
        matrix = np.array(matrix)
        cmap = LinearSegmentedColormap.from_list("filter_heat", ["#f7f7f2", "#dfeadf", "#8cc69a", "#236a62"])
        im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(np.arange(len(EMOTIONS)))
        ax.set_xticklabels(EMOTIONS, rotation=90, fontsize=6.5)
        ax.set_yticks(np.arange(len(summaries)))
        ax.set_yticklabels([model_label(item["model_short_name"], 18) for item in summaries], fontsize=6.2)
        ax.set_title("In-domain Filter Rate", fontsize=11, fontweight="bold", color=PALETTE["ink"])
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=6.5, colors=PALETTE["muted"])
        cbar.outline.set_edgecolor("#cfd5cc")
        return

    y = np.arange(len(EMOTIONS))
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"], PALETTE["purple"]]
    bar_height = 0.8 / max(1, len(summaries))

    for idx, item in enumerate(summaries):
        class_counts = np.array([item["class_counts"].get(emotion, 0) for emotion in EMOTIONS], dtype=float)
        rates = np.divide(class_counts, gold_counts, out=np.zeros_like(class_counts), where=gold_counts != 0)
        offset = (idx - (len(summaries) - 1) / 2) * bar_height
        ax.barh(y + offset, rates, height=bar_height, color=colors[idx % len(colors)], alpha=0.85, label=model_label(item["model_short_name"]))

    ax.set_yticks(y)
    ax.set_yticklabels(EMOTIONS, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Correct-label keep rate", color=PALETTE["ink"])
    ax.set_title("In-domain Filter by Emotion", fontsize=11, fontweight="bold", color=PALETTE["ink"])
    ax.grid(axis="x", color=PALETTE["grid"], linewidth=0.8, alpha=0.8)
    ax.legend(frameon=False, fontsize=7, loc="lower right")


def plot_confusion(ax, matrix, title):
    setup_axis(ax)
    cmap = LinearSegmentedColormap.from_list("probe_cm", ["#f7f7f2", "#dfeadf", "#79b88b", "#236a62"])
    normalized = normalize_rows(matrix)
    im = ax.imshow(normalized, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=PALETTE["ink"], pad=7)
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


def add_footer(fig, args):
    footer = (
        "Generated from results/*linear_probe_results.json and linear_probe_results.pt. "
        "Runner: emo-llm/run_linear_probe_hf.py. "
        "Only linear emotion probing is shown. * rare post-filter classes were dropped before stratified probing."
    )
    fig.text(0.035, 0.018, footer, fontsize=7.5, color=PALETTE["muted"])


def create_report(args):
    summaries = load_summaries(args.results_dir, args.models)
    gold_ids = load_gold_ids(args.data_path)
    bundles = {
        item["model_short_name"]: load_prediction_bundle(item, args.results_dir, args.outputs_hf_dir, gold_ids)
        for item in summaries
    }

    fig = plt.figure(figsize=(18, 12.8), dpi=args.dpi, facecolor=PALETTE["paper"])
    grid = fig.add_gridspec(
        3,
        4,
        height_ratios=[0.82, 2.1, 2.8],
        width_ratios=[1.0, 1.0, 1.0, 1.0],
        hspace=0.42,
        wspace=0.34,
        left=0.045,
        right=0.985,
        top=0.955,
        bottom=0.125,
    )

    ax_title = fig.add_subplot(grid[0, :3])
    ax_table = fig.add_subplot(grid[0, 3])
    ax_lines = fig.add_subplot(grid[1, :3])
    ax_retention = fig.add_subplot(grid[1, 3])
    ax_cm_left = fig.add_subplot(grid[2, :2])
    ax_cm_right = fig.add_subplot(grid[2, 2:])

    plot_title(ax_title, summaries, bundles)
    plot_metric_table(ax_table, summaries)
    plot_accuracy_lines(ax_lines, summaries)
    plot_retention(ax_retention, summaries, gold_ids)

    confusion_items = []
    for item in summaries:
        bundle = bundles[item["model_short_name"]]
        if bundle is None:
            continue
        matrix = confusion_counts(bundle["gold_ids"], bundle["pred_ids"], len(EMOTIONS))
        confusion_items.append((item, matrix))
    confusion_items.sort(key=lambda pair: pair[0].get("filter_accuracy", 0.0), reverse=True)

    cm_axes = [ax_cm_left, ax_cm_right]
    for ax, pair in zip(cm_axes, confusion_items[: args.max_confusions]):
        item, matrix = pair
        plot_confusion(ax, matrix, f"{item['model_short_name']} In-domain Prediction Confusion")

    for ax in cm_axes[len(confusion_items[: args.max_confusions]) :]:
        ax.axis("off")
        ax.text(0.5, 0.5, "No prediction tensor found", ha="center", va="center", color=PALETTE["muted"])

    add_footer(fig, args)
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
