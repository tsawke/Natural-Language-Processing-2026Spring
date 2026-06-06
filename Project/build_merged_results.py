from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
COMPARISON_DIR = PROJECT_DIR / "results" / "reports" / "comparison"
MERGED_DIR = PROJECT_DIR / "results" / "merged"
DELIVERABLE_FIGURE_DIR = PROJECT_DIR / "deliverables" / "figures"


ERROR_MATCH = {
    "DeepSeek-R1-Distill-Qwen-1.5B": "DeepSeek-R1-Distill-Qwen-1.5B-error",
    "Qwen2.5-0.5B-Instruct": "Qwen2.5-0.5B-error",
    "Qwen2.5-1.5B-Instruct": "Qwen2.5-1.5B-error",
    "Qwen2.5-3B-Instruct": "Qwen2.5-3B-error",
    "Qwen3-4B-Instruct-2507": "Qwen3-4B-2507-error",
    "SmolLM2-1.7B-Instruct": "SmolLM2-1.7B-error",
    "TinyLlama-1.1B-Chat-v1.0": "TinyLlama-1.1B-Chat-v1.0-error",
    "pythia-1b": "pythia-1b-error",
    "OLMo-2-0425-1B-Instruct": "OLMo-2-0425-1B-error",
}


def pct(value):
    if value is None or pd.isna(value):
        return "-"
    return f"{100 * float(value):.1f}%"


def short_model(name):
    return (
        name.replace("-Instruct", "")
        .replace("-Chat-v1.0", "")
        .replace("DeepSeek-R1-Distill-", "DeepSeek-")
    )


def build_merged_linear(local, server, error):
    error_by_name = {row["model"]: row for _, row in error.iterrows()}
    rows = []

    for _, row in local.iterrows():
        model = row["model"]
        err_name = ERROR_MATCH.get(model)
        err = error_by_name.get(err_name)
        note = "Local"
        merge_note = ""
        if model == "Qwen2.5-0.5B-Instruct":
            note = "Local + Server Check"
            merge_note = "server qwen2.5 consistency check: filter 35.5%, best probe 95.1%"
        if model == "Qwen3-0.6B":
            merge_note = "server diagnostic subset only"
        rows.append(
            {
                "model": model,
                "environment": "local Windows",
                "source_role": note,
                "num_input_examples": row["num_input_examples"],
                "num_filtered_examples": row["num_filtered_examples"],
                "filter_accuracy": row["filter_accuracy"],
                "best_probe_accuracy": row["best_test_accuracy"],
                "best_layer": row["best_layer"],
                "best_loc": "",
                "final_layer_accuracy": row["final_layer_test_accuracy"],
                "error_probe_model": err_name or "",
                "wrong_gold_best_acc": None if err is None else err["wrong_gold_best_acc"],
                "wrong_model_pred_best_acc": None if err is None else err["wrong_model_pred_best_acc"],
                "error_probe_verdict": None if err is None else err["verdict"],
                "merge_note": merge_note,
            }
        )

    server_olmo = server[(server["source"] == "home_required") & (server["model"] == "OLMo-1B-hf")]
    if not server_olmo.empty:
        row = server_olmo.iloc[0]
        rows.append(
            {
                "model": "OLMo-1B-hf",
                "environment": "server cluster",
                "source_role": "Server",
                "num_input_examples": row["num_input_examples"],
                "num_filtered_examples": row["num_filtered_examples"],
                "filter_accuracy": row["filter_accuracy"],
                "best_probe_accuracy": row["best_test_accuracy"],
                "best_layer": row["best_layer"],
                "best_loc": row["best_loc"],
                "final_layer_accuracy": row["final_layer_test_accuracy"],
                "error_probe_model": "",
                "wrong_gold_best_acc": None,
                "wrong_model_pred_best_acc": None,
                "error_probe_verdict": "",
                "merge_note": "server full-data run; local full error-probe was unstable",
            }
        )

    merged = pd.DataFrame(rows)
    merged = merged.sort_values(["best_probe_accuracy", "filter_accuracy"], ascending=[False, False])
    return merged


def write_readme(merged, error, server):
    lines = []
    lines.append("# Merged Canonical Results")
    lines.append("")
    lines.append("This directory is the single merged result set for the project.")
    lines.append("It combines local Windows experiments with selected server-cluster experiments.")
    lines.append("")
    lines.append("Merge policy:")
    lines.append("")
    lines.append("- Local full-data linear-probe runs are primary when a local full result exists.")
    lines.append("- Server `qwen2.5` is used as an independent consistency check for local `Qwen2.5-0.5B-Instruct`, not duplicated.")
    lines.append("- Server `OLMo-1B-hf` is included as a primary server-cluster full-data run.")
    lines.append("- Server diagnostic subsets with 48 or 200 examples are retained in raw downloads but excluded from primary claims.")
    lines.append("- Error-probe results come from local completed full runs.")
    lines.append("")
    lines.append("## Primary Merged Linear-Probe Results")
    lines.append("")
    lines.append("| Model | Environment | Filtered N | Filter Acc. | Best Probe | Best Layer | Error Probe |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for _, row in merged.iterrows():
        error_probe = "yes" if isinstance(row["error_probe_model"], str) and row["error_probe_model"] else "no"
        best_layer = str(int(float(row["best_layer"]))) if pd.notna(row["best_layer"]) and row["best_layer"] != "" else "-"
        if pd.notna(row["best_loc"]) and str(row["best_loc"]) != "":
            best_layer += f" / loc {int(float(row['best_loc']))}"
        lines.append(
            f"| {row['model']} | {row['environment']} | {int(float(row['num_filtered_examples']))} | "
            f"{pct(row['filter_accuracy'])} | {pct(row['best_probe_accuracy'])} | {best_layer} | {error_probe} |"
        )
    lines.append("")
    lines.append("## Error-Probe Summary")
    lines.append("")
    lines.append("| Model | Keep Acc. | Wrong -> Gold | Wrong -> Model Prediction | Verdict |")
    lines.append("|---|---:|---:|---:|---|")
    for _, row in error.iterrows():
        lines.append(
            f"| {row['model']} | {pct(row['filter_accuracy'])} | {pct(row['wrong_gold_best_acc'])} | "
            f"{pct(row['wrong_model_pred_best_acc'])} | {row['verdict']} |"
        )
    lines.append("")
    lines.append("## Raw Server Bundles")
    lines.append("")
    lines.append("Raw server downloads remain under `Project/server_downloads/` for traceability.")
    lines.append("The final report and slides live under `Project/deliverables/` and use only the merged canonical files in this directory.")
    (MERGED_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def plot_merged_linear(merged):
    merged_plot = merged.sort_values("best_probe_accuracy", ascending=True).copy()
    colors = merged_plot["environment"].map({"local Windows": "#1f5fae", "server cluster": "#64748b"}).fillna("#1f5fae")
    y = np.arange(len(merged_plot))
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=220)
    ax.barh(y, merged_plot["best_probe_accuracy"], color=colors, label="Best probe accuracy")
    ax.scatter(merged_plot["filter_accuracy"], y, color="#d97706", s=30, zorder=3, label="Model emotion accuracy")
    ax.set_yticks(y)
    ax.set_yticklabels([short_model(x) for x in merged_plot["model"]], fontsize=7)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("Accuracy")
    ax.set_title("Linear-Probe Results Across Evaluated Models", pad=14)
    ax.grid(axis="x", color="#d7dde8", alpha=0.85)
    ax.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.11),
        ncol=2,
        borderaxespad=0.0,
        columnspacing=1.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(DELIVERABLE_FIGURE_DIR / "merged_linear_probe_summary.png", bbox_inches="tight")
    fig.savefig(MERGED_DIR / "merged_linear_probe_summary.png", bbox_inches="tight")
    plt.close(fig)


def plot_merged_error(error):
    err = error.sort_values("filter_accuracy", ascending=False).copy()
    labels = [short_model(x.replace("-error", "")) for x in err["model"]]
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=220)
    x = np.arange(len(err))
    width = 0.36
    ax.bar(x - width / 2, err["wrong_gold_best_acc"], width=width, color="#22a05a", label="Wrong samples -> gold label")
    ax.bar(x + width / 2, err["wrong_model_pred_best_acc"], width=width, color="#b91c1c", label="Wrong samples -> model prediction")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=7)
    ax.set_ylim(0, 1.04)
    ax.set_ylabel("Best probe accuracy")
    ax.set_title("Merged Error-Sample Probe: Gold Label vs Model Prediction")
    ax.grid(axis="y", color="#d7dde8", alpha=0.85)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(DELIVERABLE_FIGURE_DIR / "merged_error_probe_alignment.png")
    fig.savefig(MERGED_DIR / "merged_error_probe_alignment.png")
    plt.close(fig)


def main():
    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    DELIVERABLE_FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    local = pd.read_csv(COMPARISON_DIR / "local_linear_summary.csv")
    server = pd.read_csv(COMPARISON_DIR / "server_bundle_summary.csv")
    error = pd.read_csv(COMPARISON_DIR / "local_error_probe_summary.csv")

    merged = build_merged_linear(local, server, error)
    merged.to_csv(MERGED_DIR / "merged_linear_probe_summary.csv", index=False)
    error.to_csv(MERGED_DIR / "merged_error_probe_summary.csv", index=False)
    server.to_csv(MERGED_DIR / "server_download_record.csv", index=False)
    write_readme(merged, error, server)
    plot_merged_linear(merged)
    plot_merged_error(error)
    print(f"Wrote merged canonical results to {MERGED_DIR}")


if __name__ == "__main__":
    main()
