import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.backends.backend_pdf import PdfPages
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
    "green": "#236a62",
}


def parse_args():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot confusion matrices for every available model result.")
    parser.add_argument("--results_dir", default=str(project_dir / "results"))
    parser.add_argument("--outputs_hf_dir", default=str(project_dir / "emo-llm" / "outputs_hf"))
    parser.add_argument("--outputs_full_dir", default=str(project_dir / "outputs_full_hf"))
    parser.add_argument("--data_path", default=str(project_dir / "emo-llm" / "data" / "enVent_gen_Data.csv"))
    parser.add_argument("--output_prefix", default=str(project_dir / "results" / "all_models_confusion_matrices"))
    parser.add_argument("--mode", choices=["linear", "full", "both"], default="both")
    parser.add_argument("--cols", type=int, default=3)
    parser.add_argument("--per_page", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=200)
    return parser.parse_args()


def model_label(name, max_len=32):
    label = name.replace("-Instruct", "").replace("-Chat-v1.0", "")
    if len(label) > max_len:
        return label[: max_len - 1] + "."
    return label


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_pt(path):
    path = Path(path)
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=False)


def load_gold_ids(data_path):
    path = Path(data_path)
    if not path.exists():
        return None
    emotion_to_id = {emotion: idx for idx, emotion in enumerate(EMOTIONS)}
    data = pd.read_csv(path, encoding="ISO-8859-1")
    data["emotion"] = data["emotion"].replace("no-emotion", "neutral")
    data = data[data["emotion"].isin(emotion_to_id)].copy()
    return data["emotion"].map(emotion_to_id).astype(int).to_numpy()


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


def find_linear_pt(summary, results_dir, outputs_hf_dir):
    prefix = summary["_prefix"]
    candidates = [
        Path(results_dir) / f"{prefix}_linear_probe_results.pt",
        Path(outputs_hf_dir) / summary["model_short_name"] / "linear_probe_results.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def load_linear_items(args):
    fallback_gold = load_gold_ids(args.data_path)
    items = []
    for path in sorted(Path(args.results_dir).glob("*linear_probe_results.json")):
        summary = load_json(path)
        if "results" not in summary:
            continue
        summary["_path"] = str(path)
        summary["_prefix"] = path.name.replace("_linear_probe_results.json", "")
        pt_path = find_linear_pt(summary, args.results_dir, args.outputs_hf_dir)
        bundle = load_pt(pt_path) if pt_path else None
        if not bundle or "pred_ids" not in bundle:
            continue
        pred_ids = bundle["pred_ids"].detach().cpu().numpy()
        gold_ids = bundle.get("gold_ids_all")
        if gold_ids is not None:
            gold_ids = gold_ids.detach().cpu().numpy()
        else:
            gold_ids = fallback_gold
        if gold_ids is None or len(gold_ids) != len(pred_ids):
            continue
        matrix = confusion_counts(gold_ids, pred_ids)
        items.append(
            {
                "kind": "linear",
                "name": summary["model_short_name"],
                "summary": summary,
                "matrix": matrix,
                "pt_path": str(pt_path),
            }
        )
    items.sort(key=lambda item: (-item["summary"].get("filter_accuracy", 0.0), item["name"]))
    return items


def load_full_items(args):
    items = []
    for path in sorted(Path(args.results_dir).glob("*full_pipeline_summary.json")):
        summary = load_json(path)
        if summary.get("status") != "completed":
            continue
        name = summary.get("model_short_name", path.stem)
        if "smoke" in name.lower():
            continue
        bundle = load_pt(Path(args.outputs_full_dir) / name / "clean_emotion_logits.pt")
        if not bundle or "gold_ids_all" not in bundle or "pred_ids_all" not in bundle:
            continue
        gold_ids = bundle["gold_ids_all"].detach().cpu().numpy()
        pred_ids = bundle["pred_ids_all"].detach().cpu().numpy()
        matrix = confusion_counts(gold_ids, pred_ids)
        items.append(
            {
                "kind": "full_pipeline",
                "name": name,
                "summary": summary,
                "matrix": matrix,
                "pt_path": str(Path(args.outputs_full_dir) / name / "clean_emotion_logits.pt"),
            }
        )
    items.sort(key=lambda item: (-item["summary"].get("filter_accuracy", 0.0), item["name"]))
    return items


def setup_axis(ax):
    ax.set_facecolor(PALETTE["panel"])
    for spine in ax.spines.values():
        spine.set_color("#cfd5cc")
        spine.set_linewidth(0.8)
    ax.tick_params(colors=PALETTE["ink"], labelsize=7)


def plot_matrix(ax, item, show_colorbar=False):
    setup_axis(ax)
    matrix = item["matrix"]
    normalized = normalize_rows(matrix)
    cmap = LinearSegmentedColormap.from_list("cm_all", ["#f7f7f2", "#dfeadf", "#79b88b", "#236a62"])
    im = ax.imshow(normalized, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    summary = item["summary"]
    keep = summary.get("filter_accuracy", float("nan"))
    filtered = summary.get("num_filtered_examples", 0)
    total = summary.get("num_input_examples", int(matrix.sum()))
    title = f"{model_label(item['name'])}\nkeep {filtered}/{total} ({keep:.1%})"
    if item["kind"] == "linear" and "best_test_accuracy" in summary:
        title += f", probe {summary['best_test_accuracy']:.1%}"
    if item["kind"] == "full_pipeline" and "emotion_probe" in summary:
        title += f", probe {summary['emotion_probe']['best_test_accuracy']:.1%}"
    ax.set_title(title, fontsize=9.2, fontweight="bold", color=PALETTE["ink"], pad=6)

    ax.set_xticks(np.arange(len(EMOTIONS)))
    ax.set_yticks(np.arange(len(EMOTIONS)))
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right", fontsize=6.2)
    ax.set_yticklabels(EMOTIONS, fontsize=6.2)
    ax.set_xlabel("Predicted", fontsize=7.4, color=PALETTE["ink"])
    ax.set_ylabel("Gold", fontsize=7.4, color=PALETTE["ink"])

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = normalized[i, j]
            if value >= 0.22 or (i == j and value >= 0.05):
                ax.text(
                    j,
                    i,
                    f"{value:.0%}",
                    ha="center",
                    va="center",
                    fontsize=5.4,
                    color="white" if value > 0.45 else PALETTE["ink"],
                    weight="bold" if i == j else "normal",
                )

    if show_colorbar:
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        cbar.ax.tick_params(labelsize=6.5, colors=PALETTE["muted"])
        cbar.outline.set_edgecolor("#cfd5cc")


def save_long_png(items, output_path, title, cols, dpi):
    if not items:
        return None
    cols = max(1, min(cols, len(items)))
    rows = math.ceil(len(items) / cols)
    fig = plt.figure(figsize=(6.3 * cols, 5.8 * rows + 0.8), dpi=dpi, facecolor=PALETTE["paper"])
    grid = fig.add_gridspec(rows + 1, cols, height_ratios=[0.22] + [1] * rows, hspace=0.55, wspace=0.30)
    ax_title = fig.add_subplot(grid[0, :])
    ax_title.axis("off")
    ax_title.text(0.0, 0.52, title, fontsize=22, fontweight="bold", color=PALETTE["ink"], va="center")
    ax_title.text(
        0.0,
        0.03,
        f"{len(items)} matrices, row-normalized next-token emotion predictions. Models are sorted by in-domain keep rate.",
        fontsize=9.5,
        color=PALETTE["muted"],
        va="bottom",
    )
    axes = []
    for idx in range(rows * cols):
        ax = fig.add_subplot(grid[1 + idx // cols, idx % cols])
        axes.append(ax)
        if idx < len(items):
            plot_matrix(ax, items[idx], show_colorbar=(idx % cols == cols - 1))
        else:
            ax.axis("off")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_pdf(items, output_path, title, per_page, dpi):
    if not items:
        return None
    per_page = max(1, per_page)
    cols = 2 if per_page > 1 else 1
    rows = math.ceil(per_page / cols)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(output_path) as pdf:
        for start in range(0, len(items), per_page):
            page_items = items[start : start + per_page]
            fig = plt.figure(figsize=(12.8, 11.2), dpi=dpi, facecolor=PALETTE["paper"])
            grid = fig.add_gridspec(rows + 1, cols, height_ratios=[0.18] + [1] * rows, hspace=0.50, wspace=0.26)
            ax_title = fig.add_subplot(grid[0, :])
            ax_title.axis("off")
            page_no = start // per_page + 1
            page_total = math.ceil(len(items) / per_page)
            ax_title.text(0.0, 0.55, f"{title} - page {page_no}/{page_total}", fontsize=17, fontweight="bold", color=PALETTE["ink"])
            ax_title.text(0.0, 0.05, "Rows are gold emotions and columns are predicted emotions.", fontsize=8.5, color=PALETTE["muted"])
            for idx in range(rows * cols):
                ax = fig.add_subplot(grid[1 + idx // cols, idx % cols])
                if idx < len(page_items):
                    plot_matrix(ax, page_items[idx], show_colorbar=(idx % cols == cols - 1))
                else:
                    ax.axis("off")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    return output_path


def top_confusions(matrix, limit=5):
    normalized = normalize_rows(matrix)
    pairs = []
    for i, gold in enumerate(EMOTIONS):
        for j, pred in enumerate(EMOTIONS):
            if i == j:
                continue
            count = int(matrix[i, j])
            if count == 0:
                continue
            pairs.append((float(normalized[i, j]), count, gold, pred))
    pairs.sort(reverse=True)
    return pairs[:limit]


def save_md(items, output_path, title):
    lines = [f"# {title}", ""]
    lines.append("Matrices are row-normalized next-token emotion predictions before post-filter probing.")
    lines.append("")
    lines.append("| Model | Kept | Keep rate | Diagonal mean | Top off-diagonal confusions |")
    lines.append("|---|---:|---:|---:|---|")
    for item in items:
        summary = item["summary"]
        matrix = item["matrix"]
        normalized = normalize_rows(matrix)
        diagonal_mean = float(np.mean(np.diag(normalized)))
        top = top_confusions(matrix)
        top_text = "; ".join(f"{gold}->{pred} {rate:.0%}" for rate, _, gold, pred in top[:3])
        lines.append(
            "| "
            + model_label(item["name"], 60)
            + f" | {summary.get('num_filtered_examples', 0)}/{summary.get('num_input_examples', int(matrix.sum()))}"
            + f" | {summary.get('filter_accuracy', float('nan')):.1%}"
            + f" | {diagonal_mean:.1%}"
            + f" | {top_text} |"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def save_group(items, prefix, title, args):
    png_path = prefix.with_suffix(".png")
    pdf_path = prefix.with_suffix(".pdf")
    md_path = prefix.with_suffix(".md")
    save_long_png(items, png_path, title, args.cols, args.dpi)
    save_pdf(items, pdf_path, title, args.per_page, args.dpi)
    save_md(items, md_path, title)
    return pdf_path, png_path, md_path


def main():
    args = parse_args()
    output_prefix = Path(args.output_prefix)
    outputs = []
    if args.mode in ["linear", "both"]:
        linear_items = load_linear_items(args)
        if linear_items:
            outputs.extend(save_group(linear_items, output_prefix.with_name(output_prefix.name + "_linear"), "All Linear-probe Confusion Matrices", args))
    if args.mode in ["full", "both"]:
        full_items = load_full_items(args)
        if full_items:
            outputs.extend(save_group(full_items, output_prefix.with_name(output_prefix.name + "_full_pipeline"), "All Full-pipeline Confusion Matrices", args))
    for path in outputs:
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
