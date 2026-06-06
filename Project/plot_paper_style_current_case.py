from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
MERGED_DIR = RESULTS_DIR / "merged"
FIGURES_DIR = PROJECT_ROOT / "deliverables" / "figures"


LINEAR_NAME_OVERRIDES = {
    "internlm2_5-1_8b-chat": "internlm2_5-1_8b-chat",
    "TinyLlama-1.1B-Chat-v1.0": "tinyllama-1.1b-chat-v1.0",
    "pythia-1b": "pythia-1b",
    "OLMo-2-0425-1B-Instruct": "olmo-2-0425-1b-instruct",
    "Qwen3-0.6B": "qwen3_0.6b",
    "Qwen3-4B-Instruct-2507": "qwen3-4b-instruct-2507",
    "Qwen2.5-0.5B-Instruct": "qwen2.5-0.5b-instruct",
    "Qwen2.5-1.5B-Instruct": "qwen2.5-1.5b-instruct",
    "SmolLM2-1.7B-Instruct": "smollm2-1.7b-instruct",
    "Qwen2.5-3B-Instruct": "qwen2.5-3b-instruct",
    "Qwen3-1.7B": "qwen3_1.7b",
    "DeepSeek-R1-Distill-Qwen-1.5B": "deepseek-r1-distill-qwen-1.5b",
}


ERROR_NAME_OVERRIDES = {
    "Qwen2.5-3B-error": "qwen2.5-3b-error",
    "Qwen3-4B-2507-error": "qwen3-4b-2507-error",
    "Qwen2.5-1.5B-error": "qwen2.5-1.5b-error",
    "SmolLM2-1.7B-error": "smollm2-1.7b-error",
    "OLMo-2-0425-1B-error": "olmo-2-0425-1b-error",
    "Qwen2.5-0.5B-error": "qwen2.5-0.5b-error",
    "DeepSeek-R1-Distill-Qwen-1.5B-error": "deepseek-r1-distill-qwen-1.5b-error",
    "TinyLlama-1.1B-Chat-v1.0-error": "tinyllama-1.1b-chat-v1.0-error",
    "pythia-1b-error": "pythia-1b-error",
    "MiniCPM4-0.5B-error": "minicpm4-0.5b-error",
}


DISPLAY_NAMES = {
    "internlm2_5-1_8b-chat": "InternLM2.5 1.8B",
    "TinyLlama-1.1B-Chat-v1.0": "TinyLlama 1.1B",
    "pythia-1b": "Pythia 1B",
    "OLMo-2-0425-1B-Instruct": "OLMo-2 1B",
    "Qwen3-0.6B": "Qwen3 0.6B",
    "Qwen3-4B-Instruct-2507": "Qwen3 4B",
    "Qwen2.5-0.5B-Instruct": "Qwen2.5 0.5B",
    "Qwen2.5-1.5B-Instruct": "Qwen2.5 1.5B",
    "SmolLM2-1.7B-Instruct": "SmolLM2 1.7B",
    "Qwen2.5-3B-Instruct": "Qwen2.5 3B",
    "Qwen3-1.7B": "Qwen3 1.7B",
    "OLMo-1B-hf": "OLMo 1B",
    "DeepSeek-R1-Distill-Qwen-1.5B": "DeepSeek-Qwen 1.5B",
}


def find_csv(stem: str) -> Path | None:
    candidates = [
        RESULTS_DIR / f"{stem}_linear_probe_results.csv",
        RESULTS_DIR / f"{stem}_error_probe_results.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def safe_float(value: object) -> float:
    if value is None:
        return np.nan
    if isinstance(value, float):
        return value
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return np.nan
    try:
        return float(text)
    except ValueError:
        return np.nan


def layer_count_from_csv(path: Path) -> int:
    df = pd.read_csv(path)
    return int(df["layer"].max()) + 1


def make_matrix(
    rows: list[str],
    series_by_row: dict[str, pd.Series],
    max_layers: int,
) -> np.ndarray:
    mat = np.full((len(rows), max_layers), np.nan, dtype=float)
    for r, name in enumerate(rows):
        series = series_by_row.get(name)
        if series is None:
            continue
        for layer, value in series.items():
            layer_idx = int(layer)
            if 0 <= layer_idx < max_layers:
                mat[r, layer_idx] = safe_float(value)
    return mat


def style_heatmap(ax: plt.Axes, data: np.ndarray, rows: list[str], title: str, cmap_name: str) -> None:
    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad("white")
    image = ax.imshow(np.ma.masked_invalid(data), aspect="auto", interpolation="nearest", vmin=0.0, vmax=1.0, cmap=cmap)
    ax.set_title(title, fontsize=11, pad=8)
    ax.set_xlabel("Layers", fontsize=9)
    ax.set_yticks(np.arange(len(rows)))
    ax.set_yticklabels(rows, fontsize=8)
    layer_labels = np.arange(0, data.shape[1], max(1, data.shape[1] // 14))
    ax.set_xticks(layer_labels)
    ax.set_xticklabels([str(x) for x in layer_labels], fontsize=7, rotation=90)
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def hide_y_labels(ax: plt.Axes) -> None:
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0)


def plot_probe_heatmap() -> None:
    summary = pd.read_csv(MERGED_DIR / "merged_linear_probe_summary.csv")
    linear_rows = list(summary["model"])

    linear_series: dict[str, pd.Series] = {}
    max_layers = 0
    for model in linear_rows:
        stem = LINEAR_NAME_OVERRIDES.get(model, str(model).lower())
        path = RESULTS_DIR / f"{stem}_linear_probe_results.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        linear_series[model] = df.set_index("layer")["accuracy_test"]
        max_layers = max(max_layers, int(df["layer"].max()) + 1)

    error_summary = pd.read_csv(MERGED_DIR / "merged_error_probe_summary.csv")
    error_models = list(error_summary["model"])
    wrong_gold: dict[str, pd.Series] = {}
    wrong_model: dict[str, pd.Series] = {}
    for model in error_models:
        stem = ERROR_NAME_OVERRIDES.get(model, str(model).lower())
        path = RESULTS_DIR / f"{stem}_error_probe_results.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        gold_df = df[df["family"] == "wrong_gold"]
        model_df = df[df["family"] == "wrong_model_pred"]
        if gold_df.empty or model_df.empty:
            continue
        base_model = re.sub("-error$", "", model)
        base_model = {
            "Qwen3-4B-2507": "Qwen3-4B-Instruct-2507",
            "Qwen2.5-3B": "Qwen2.5-3B-Instruct",
            "Qwen2.5-1.5B": "Qwen2.5-1.5B-Instruct",
            "Qwen2.5-0.5B": "Qwen2.5-0.5B-Instruct",
            "OLMo-2-0425-1B": "OLMo-2-0425-1B-Instruct",
            "DeepSeek-R1-Distill-Qwen-1.5B": "DeepSeek-R1-Distill-Qwen-1.5B",
            "TinyLlama-1.1B-Chat-v1.0": "TinyLlama-1.1B-Chat-v1.0",
            "SmolLM2-1.7B": "SmolLM2-1.7B-Instruct",
            "pythia-1b": "pythia-1b",
        }.get(base_model, base_model)
        wrong_gold[base_model] = gold_df.set_index("layer")["test_wrong_target_acc"]
        wrong_model[base_model] = model_df.set_index("layer")["test_wrong_target_acc"]
        max_layers = max(max_layers, int(df["layer"].max()) + 1)

    display_rows = [DISPLAY_NAMES.get(name, re.sub("-error$", "", name)) for name in linear_rows]
    linear_matrix = make_matrix(linear_rows, linear_series, max_layers)
    gold_matrix = make_matrix(linear_rows, wrong_gold, max_layers)
    model_matrix = make_matrix(linear_rows, wrong_model, max_layers)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"wspace": 0.08})
    im0 = style_heatmap(axes[0], linear_matrix, display_rows, "Filtered Probe: Hidden States", "magma")
    im1 = style_heatmap(axes[1], gold_matrix, display_rows, "Wrong Samples: Gold Label", "magma")
    im2 = style_heatmap(axes[2], model_matrix, display_rows, "Wrong Samples: Model Label", "magma")
    hide_y_labels(axes[1])
    hide_y_labels(axes[2])
    cbar = fig.colorbar(im2, ax=axes.ravel().tolist(), shrink=0.78, pad=0.01)
    cbar.set_label("Probe accuracy", fontsize=10)
    fig.suptitle("Current-Case Layer-wise Linear Probe Heatmaps", fontsize=16, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.02,
        "Equivalent to the paper's hidden-state probe view. MHSA/FFN panels are not shown because this reproduction stores hidden-state probes only.",
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES_DIR / "paper_style_current_case_probe_heatmaps.png"
    out_pdf = FIGURES_DIR / "paper_style_current_case_probe_heatmaps.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def plot_transfer_proxy_heatmap() -> None:
    error_summary = pd.read_csv(MERGED_DIR / "merged_error_probe_summary.csv")
    error_models = list(error_summary["model"])

    max_layers = 0
    correct_probe_correct: dict[str, pd.Series] = {}
    transfer_gold: dict[str, pd.Series] = {}
    transfer_model: dict[str, pd.Series] = {}
    rows: list[str] = []

    for model in error_models:
        stem = ERROR_NAME_OVERRIDES.get(model, str(model).lower())
        path = RESULTS_DIR / f"{stem}_error_probe_results.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        correct_df = df[df["family"] == "correct_gold"]
        if correct_df.empty:
            continue
        rows.append(model)
        correct_probe_correct[model] = correct_df.set_index("layer")["test_correct_target_acc"]
        transfer_gold[model] = correct_df.set_index("layer")["wrong_transfer_target_acc"]
        transfer_model[model] = correct_df.set_index("layer")["wrong_transfer_model_pred_agreement"]
        max_layers = max(max_layers, int(df["layer"].max()) + 1)

    display_rows = [DISPLAY_NAMES.get(re.sub("-error$", "", name), re.sub("-error$", "", name)) for name in rows]
    correct_matrix = make_matrix(rows, correct_probe_correct, max_layers)
    transfer_gold_matrix = make_matrix(rows, transfer_gold, max_layers)
    transfer_model_matrix = make_matrix(rows, transfer_model, max_layers)

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.9))
    im0 = style_heatmap(axes[0], correct_matrix, display_rows, "Correct-trained Probe on Correct Samples", "inferno")
    im1 = style_heatmap(axes[1], transfer_gold_matrix, display_rows, "Transfer to Wrong Samples: Gold", "inferno")
    im2 = style_heatmap(axes[2], transfer_model_matrix, display_rows, "Transfer to Wrong Samples: Model Label", "inferno")
    hide_y_labels(axes[1])
    hide_y_labels(axes[2])
    cbar = fig.colorbar(im2, ax=axes.ravel().tolist(), shrink=0.78, pad=0.01)
    cbar.set_label("Accuracy / agreement", fontsize=10)
    fig.suptitle("Current-Case Transfer-Probe Proxy Heatmaps", fontsize=16, fontweight="bold", y=0.98)
    fig.text(
        0.5,
        0.02,
        "This is not activation patching. It visualizes how a probe trained on correct examples transfers to wrong examples, as a probe-based diagnostic.",
        ha="center",
        fontsize=9,
        color="#4b5563",
    )
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    out_png = FIGURES_DIR / "paper_style_current_case_transfer_proxy_heatmaps.png"
    out_pdf = FIGURES_DIR / "paper_style_current_case_transfer_proxy_heatmaps.pdf"
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_probe_heatmap()
    plot_transfer_proxy_heatmap()
    print("Wrote paper-style current-case heatmaps to:")
    print(f"  {FIGURES_DIR / 'paper_style_current_case_probe_heatmaps.png'}")
    print(f"  {FIGURES_DIR / 'paper_style_current_case_probe_heatmaps.pdf'}")
    print(f"  {FIGURES_DIR / 'paper_style_current_case_transfer_proxy_heatmaps.png'}")
    print(f"  {FIGURES_DIR / 'paper_style_current_case_transfer_proxy_heatmaps.pdf'}")
