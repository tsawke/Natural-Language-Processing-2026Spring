import json
from pathlib import Path

import pandas as pd
import torch


PROJECT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_DIR / "results"
REPORT_DIR = RESULTS_DIR / "reports" / "comparison"
SERVER_DIR = PROJECT_DIR / "server_downloads"


def pct(value):
    if value is None or pd.isna(value):
        return "-"
    return f"{100 * float(value):.1f}%"


def text_value(value):
    if value is None or pd.isna(value):
        return "-"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def load_torch(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def summarize_server_probe(path):
    probe = load_torch(path)
    rows = []
    for layer, layer_item in probe.items():
        for loc, loc_item in layer_item.items():
            for token, item in loc_item.items():
                rows.append(
                    {
                        "layer": int(layer),
                        "loc": int(loc),
                        "token": int(token),
                        "accuracy_train": float(item["accuracy_train"]),
                        "accuracy_test": float(item["accuracy_test"]),
                    }
                )
    df = pd.DataFrame(rows)
    valid = df.dropna(subset=["accuracy_test"])
    if valid.empty:
        return df, {}, {}
    best = valid.loc[valid["accuracy_test"].idxmax()].to_dict()
    final_layer = int(df["layer"].max())
    final_valid = df[df["layer"] == final_layer].dropna(subset=["accuracy_test"])
    final = {}
    if not final_valid.empty:
        final = final_valid.sort_values("accuracy_test", ascending=False).iloc[0].to_dict()
    return df, best, final


def summarize_server_bundle(bundle_label, bundle_dir):
    rows = []
    outputs = bundle_dir / "outputs"
    if not outputs.exists():
        return pd.DataFrame()

    for model_dir in sorted([p for p in outputs.iterdir() if p.is_dir()]):
        model = model_dir.name
        filtered_path = model_dir / "filtered_train_data.csv"
        logits_path = model_dir / "unfiltered_emotion_logits.pt"
        probe_path = model_dir / "emotion_probing.pt"
        filtered_n = None
        class_counts = {}
        if filtered_path.exists():
            filtered = pd.read_csv(filtered_path)
            filtered_n = len(filtered)
            if "emotion" in filtered.columns:
                class_counts = filtered["emotion"].value_counts().sort_index().to_dict()

        input_n = None
        filter_accuracy = None
        if logits_path.exists():
            logits = load_torch(logits_path)
            if isinstance(logits, (list, tuple)) and len(logits) >= 2:
                gold, pred = logits[0], logits[1]
                input_n = int(len(gold))
                filter_accuracy = float((gold == pred).float().mean().item())

        best = {}
        final = {}
        if probe_path.exists():
            _, best, final = summarize_server_probe(probe_path)

        rows.append(
            {
                "source": bundle_label,
                "model": model,
                "num_input_examples": input_n,
                "num_filtered_examples": filtered_n,
                "filter_accuracy": filter_accuracy,
                "best_test_accuracy": best.get("accuracy_test"),
                "best_layer": best.get("layer"),
                "best_loc": best.get("loc"),
                "final_layer_test_accuracy": final.get("accuracy_test"),
                "final_layer": final.get("layer"),
                "final_loc": final.get("loc"),
                "num_classes_after_filter": len(class_counts),
                "class_counts_json": json.dumps(class_counts, ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows)


def summarize_local_linear():
    rows = []
    for path in sorted(RESULTS_DIR.glob("*_linear_probe_results.pt")):
        item = load_torch(path)
        summary = item.get("summary", {})
        rows.append(
            {
                "model": summary.get("model_short_name", path.name.replace("_linear_probe_results.pt", "")),
                "path": str(path.relative_to(PROJECT_DIR)),
                "num_input_examples": summary.get("num_input_examples"),
                "num_filtered_examples": summary.get("num_filtered_examples"),
                "filter_accuracy": summary.get("filter_accuracy"),
                "best_test_accuracy": summary.get("best_test_accuracy"),
                "best_layer": summary.get("best_test_layer"),
                "final_layer_test_accuracy": summary.get("final_layer_test_accuracy"),
                "num_classes_after_filter": len(summary.get("class_counts", {})),
                "class_counts_json": json.dumps(summary.get("class_counts", {}), ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows).sort_values("best_test_accuracy", ascending=False)


def summarize_local_error_probe():
    rows = []
    for path in sorted(RESULTS_DIR.glob("*_error_probe_results.json")):
        with open(path, "r", encoding="utf-8") as f:
            item = json.load(f)
        if item.get("status") != "completed":
            continue
        if "smoke" in item.get("model_short_name", "").lower():
            continue
        align = item.get("error_alignment", {})

        def metric(key):
            value = align.get(key) or {}
            return value.get("value"), value.get("layer")

        wrong_gold, wrong_gold_layer = metric("gold_all_best_wrong_gold_acc")
        wrong_pred, wrong_pred_layer = metric("model_pred_all_best_wrong_pred_acc")
        transfer_gold, transfer_gold_layer = metric("correct_gold_best_wrong_transfer_gold_acc")
        transfer_pred, transfer_pred_layer = metric("correct_gold_best_wrong_transfer_model_pred_agreement")
        rows.append(
            {
                "model": item.get("model_short_name"),
                "num_examples": item.get("num_examples"),
                "num_correct": item.get("num_correct"),
                "num_wrong": item.get("num_wrong"),
                "filter_accuracy": item.get("filter_accuracy"),
                "wrong_gold_best_acc": wrong_gold,
                "wrong_gold_best_layer": wrong_gold_layer,
                "wrong_model_pred_best_acc": wrong_pred,
                "wrong_model_pred_best_layer": wrong_pred_layer,
                "correct_probe_transfer_wrong_gold_acc": transfer_gold,
                "correct_probe_transfer_wrong_gold_layer": transfer_gold_layer,
                "correct_probe_transfer_wrong_model_agreement": transfer_pred,
                "correct_probe_transfer_wrong_model_layer": transfer_pred_layer,
                "verdict": align.get("verdict"),
            }
        )
    return pd.DataFrame(rows).sort_values("filter_accuracy", ascending=False)


def build_overlap_table(server_df, local_df):
    # These are the only direct or near-direct naming overlaps in the downloaded server bundle.
    mapping = {
        "qwen2.5": "Qwen2.5-0.5B-Instruct",
        "Qwen3-0.6B": "Qwen3-0.6B",
        "OLMo-1B-hf": None,
        "j1-nano-0.6B": None,
    }
    rows = []
    local_by_model = {row["model"]: row for _, row in local_df.iterrows()}
    for _, srow in server_df[server_df["source"] == "home_required"].iterrows():
        local_name = mapping.get(srow["model"])
        lrow = local_by_model.get(local_name) if local_name else None
        rows.append(
            {
                "server_model": srow["model"],
                "matched_local_model": local_name or "-",
                "server_filtered": srow["num_filtered_examples"],
                "local_filtered": None if lrow is None else lrow["num_filtered_examples"],
                "server_filter_accuracy": srow["filter_accuracy"],
                "local_filter_accuracy": None if lrow is None else lrow["filter_accuracy"],
                "server_best_probe_acc": srow["best_test_accuracy"],
                "local_best_probe_acc": None if lrow is None else lrow["best_test_accuracy"],
                "server_best_layer_loc": f"{srow['best_layer']}/{srow['best_loc']}",
                "local_best_layer": "-" if lrow is None else lrow["best_layer"],
                "note": "direct compare" if lrow is not None else "server-only in downloaded teammate run",
            }
        )
    return pd.DataFrame(rows)


def write_markdown(server_df, local_df, error_df, overlap_df, path):
    top_local = local_df.head(6)
    top_error = error_df.head(10)
    lines = []
    lines.append("# Server vs Local Result Comparison")
    lines.append("")
    lines.append("## Downloaded Server Bundles")
    lines.append("")
    for label in ["home_required", "a5copy_required"]:
        sub = server_df[server_df["source"] == label]
        lines.append(f"### `{label}`")
        lines.append("")
        lines.append("| Model | Input N | Filtered N | Filter acc | Best probe acc | Best layer/loc | Final-layer acc |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for _, row in sub.iterrows():
            lines.append(
                f"| {row['model']} | {int(row['num_input_examples']) if pd.notna(row['num_input_examples']) else '-'} "
                f"| {int(row['num_filtered_examples']) if pd.notna(row['num_filtered_examples']) else '-'} "
                f"| {pct(row['filter_accuracy'])} | {pct(row['best_test_accuracy'])} "
                f"| {text_value(row['best_layer'])}/{text_value(row['best_loc'])} | {pct(row['final_layer_test_accuracy'])} |"
            )
        lines.append("")

    lines.append("## Direct / Near-Direct Overlaps")
    lines.append("")
    lines.append("| Server model | Local match | Server filter | Local filter | Server best | Local best | Note |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for _, row in overlap_df.iterrows():
        lines.append(
            f"| {row['server_model']} | {row['matched_local_model']} | "
            f"{pct(row['server_filter_accuracy'])} | {pct(row['local_filter_accuracy'])} | "
            f"{pct(row['server_best_probe_acc'])} | {pct(row['local_best_probe_acc'])} | {row['note']} |"
        )
    lines.append("")

    lines.append("## Local Linear-Probe Summary")
    lines.append("")
    lines.append("| Model | Filtered N | Filter acc | Best probe acc | Best layer | Final-layer acc |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for _, row in top_local.iterrows():
        lines.append(
            f"| {row['model']} | {int(row['num_filtered_examples'])} | {pct(row['filter_accuracy'])} | "
            f"{pct(row['best_test_accuracy'])} | {row['best_layer']} | {pct(row['final_layer_test_accuracy'])} |"
        )
    lines.append("")

    lines.append("## Error-Sample Probe Extension")
    lines.append("")
    lines.append("| Model | Correct/Wrong | Keep acc | Wrong->Gold | Wrong->Model pred | Correct-probe transfer to wrong gold | Verdict |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for _, row in top_error.iterrows():
        lines.append(
            f"| {row['model']} | {int(row['num_correct'])}/{int(row['num_wrong'])} | {pct(row['filter_accuracy'])} | "
            f"{pct(row['wrong_gold_best_acc'])} | {pct(row['wrong_model_pred_best_acc'])} | "
            f"{pct(row['correct_probe_transfer_wrong_gold_acc'])} | {row['verdict']} |"
        )
    lines.append("")
    lines.append("Interpretation: the extension directly addresses the paper's filtering limitation by probing both correct and wrong predictions. On wrong samples, the probe can be trained against the human gold label or the model's mistaken predicted label; this separates whether errors come from missing gold-label information or from hidden states already aligning with the model's own wrong answer.")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    server_df = pd.concat(
        [
            summarize_server_bundle("home_required", SERVER_DIR / "home_required"),
            summarize_server_bundle("a5copy_required", SERVER_DIR / "a5copy_required"),
        ],
        ignore_index=True,
    )
    local_df = summarize_local_linear()
    error_df = summarize_local_error_probe()
    overlap_df = build_overlap_table(server_df, local_df)

    server_df.to_csv(REPORT_DIR / "server_bundle_summary.csv", index=False)
    local_df.to_csv(REPORT_DIR / "local_linear_summary.csv", index=False)
    error_df.to_csv(REPORT_DIR / "local_error_probe_summary.csv", index=False)
    overlap_df.to_csv(REPORT_DIR / "server_local_overlap.csv", index=False)
    write_markdown(server_df, local_df, error_df, overlap_df, REPORT_DIR / "server_local_comparison.md")
    print(f"Wrote comparison artifacts to {REPORT_DIR}")


if __name__ == "__main__":
    main()
