import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


PROJECT_DIR = Path(__file__).resolve().parent
EMO_DIR = PROJECT_DIR / "emo-llm"
sys.path.insert(0, str(EMO_DIR))
from prompt_manager import build_prompt  # noqa: E402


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
    "blue": "#31688e",
    "green": "#35a86b",
    "orange": "#e08a34",
    "red": "#c55252",
    "purple": "#7d5ba6",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Probe correct and wrong model predictions separately.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--model_short_name", default=None)
    parser.add_argument("--data_path", default=str(EMO_DIR / "data" / "enVent_gen_Data.csv"))
    parser.add_argument("--output_dir", default=str(PROJECT_DIR / "outputs_error_probe"))
    parser.add_argument("--results_dir", default=str(PROJECT_DIR / "results"))
    parser.add_argument("--prompt_type", default="joy_sadness_0")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--sample_limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test_size", type=float, default=0.25)
    parser.add_argument("--min_class_count", type=int, default=3)
    parser.add_argument("--classifier", choices=["ridge", "logistic"], default="ridge")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--save_hidden_states", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def dtype_from_arg(dtype):
    if dtype == "float16":
        return torch.float16
    if dtype == "bfloat16":
        return torch.bfloat16
    if dtype == "float32":
        return torch.float32
    return "auto"


def model_basename(model_path):
    path = Path(model_path)
    if path.exists():
        return path.name
    return model_path.rstrip("/").split("/")[-1]


def batch_iter(items, batch_size):
    for start in range(0, len(items), batch_size):
        yield start, items[start : start + batch_size]


def to_jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return to_jsonable(value.item())
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    return value


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(data), f, indent=2, ensure_ascii=True)


def load_data(args):
    data = pd.read_csv(args.data_path, encoding="ISO-8859-1")
    data["emotion"] = data["emotion"].replace("no-emotion", "neutral")
    emotion_to_id = {emotion: idx for idx, emotion in enumerate(EMOTIONS)}
    data = data[data["emotion"].isin(emotion_to_id)].copy()
    data["emotion_id"] = data["emotion"].map(emotion_to_id).astype(int)

    if "_" in args.prompt_type:
        shots = args.prompt_type.split("_")[:-1]
        prompt_index = int(args.prompt_type.split("_")[-1])
    else:
        shots = []
        prompt_index = int(args.prompt_type)

    prompt_func = build_prompt(shots=shots, prompt_index=prompt_index)
    data["input_text"] = data["hidden_emo_text"].apply(prompt_func)

    if args.sample_limit is not None:
        data = data.sample(n=min(args.sample_limit, len(data)), random_state=args.seed).reset_index(drop=True)
    else:
        data = data.reset_index(drop=True)
    return data


def emotion_to_token_ids(emotion_labels, tokenizer):
    probe_text = "Hello, I am a random text."
    batch = [f"{probe_text} {label}" for label in emotion_labels]
    inputs = tokenizer(batch, padding=True, truncation=False, return_tensors="pt")
    return inputs["input_ids"][:, -1]


def forward_model(model, inputs):
    kwargs = {"output_hidden_states": True, "use_cache": False, "return_dict": True}
    try:
        return model(**inputs, logits_to_keep=1, **kwargs)
    except TypeError:
        return model(**inputs, **kwargs)


def collect_hidden_logits(args, data, tokenizer, model, emotion_token_ids):
    all_hidden_states = []
    all_emotion_logits = []
    texts = data["input_text"].tolist()
    total = (len(texts) + args.batch_size - 1) // args.batch_size

    for _, batch_texts in tqdm(batch_iter(texts, args.batch_size), total=total, desc="extract"):
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        ).to(args.device)

        with torch.inference_mode():
            outputs = forward_model(model, inputs)

        last_logits = outputs.logits[:, -1, :]
        emotion_logits = last_logits[:, emotion_token_ids.to(last_logits.device)].float().cpu()
        layer_last_token_states = torch.stack(
            [hidden[:, -1, :].float().cpu() for hidden in outputs.hidden_states[1:]],
            dim=1,
        )

        all_emotion_logits.append(emotion_logits)
        all_hidden_states.append(layer_last_token_states)

        del outputs, last_logits, emotion_logits, layer_last_token_states
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return torch.cat(all_hidden_states, dim=0), torch.cat(all_emotion_logits, dim=0)


def make_split(labels, base_mask, seed, test_fraction, min_class_count):
    labels = np.asarray(labels)
    base_mask = np.asarray(base_mask, dtype=bool)
    idx = np.where(base_mask)[0]
    if len(idx) == 0:
        return None

    values, counts = np.unique(labels[idx], return_counts=True)
    allowed = values[counts >= min_class_count]
    idx = idx[np.isin(labels[idx], allowed)]
    if len(allowed) < 2 or len(idx) < 8:
        return None

    n_classes = len(allowed)
    test_count = max(int(round(len(idx) * test_fraction)), n_classes)
    test_count = min(test_count, len(idx) - n_classes)
    if test_count < n_classes or len(idx) - test_count < n_classes:
        return None

    train_idx, test_idx = train_test_split(
        idx,
        test_size=test_count,
        random_state=seed,
        stratify=labels[idx],
    )
    return {
        "train_idx": np.asarray(train_idx, dtype=np.int64),
        "test_idx": np.asarray(test_idx, dtype=np.int64),
        "allowed_labels": [int(v) for v in allowed],
        "num_examples": int(len(idx)),
        "num_train": int(len(train_idx)),
        "num_test": int(len(test_idx)),
        "num_classes": int(n_classes),
    }


def safe_accuracy(y_true, y_pred):
    if len(y_true) == 0:
        return None
    return float(accuracy_score(y_true, y_pred))


def eval_indices_for_target(indices, target_labels, allowed_labels):
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) == 0:
        return indices
    return indices[np.isin(target_labels[indices], allowed_labels)]


def run_probe_family(
    hidden_states,
    target_labels,
    other_labels,
    correct_mask,
    base_mask,
    family_name,
    target_name,
    other_name,
    args,
    extra_eval_masks=None,
):
    target_labels = np.asarray(target_labels)
    other_labels = np.asarray(other_labels)
    correct_mask = np.asarray(correct_mask, dtype=bool)
    split = make_split(target_labels, base_mask, args.seed, args.test_size, args.min_class_count)
    if split is None:
        return {"family": family_name, "target_name": target_name, "status": "not_trainable", "results": []}

    allowed = np.asarray(split["allowed_labels"], dtype=np.int64)
    train_idx = split["train_idx"]
    test_idx = split["test_idx"]
    test_correct_idx = eval_indices_for_target(test_idx[correct_mask[test_idx]], target_labels, allowed)
    test_wrong_idx = eval_indices_for_target(test_idx[~correct_mask[test_idx]], target_labels, allowed)
    eval_sets = {
        "test_all": eval_indices_for_target(test_idx, target_labels, allowed),
        "test_correct": test_correct_idx,
        "test_wrong": test_wrong_idx,
    }
    if extra_eval_masks:
        for name, mask in extra_eval_masks.items():
            eval_sets[name] = eval_indices_for_target(np.where(mask)[0], target_labels, allowed)

    results = []
    x_train_cache = None
    y_train = target_labels[train_idx]
    num_layers = int(hidden_states.shape[1])

    for layer in tqdm(range(num_layers), desc=family_name):
        x_train_cache = hidden_states[train_idx, layer, :].numpy()
        if args.classifier == "logistic":
            clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        else:
            clf = RidgeClassifier(alpha=1.0)
        clf.fit(x_train_cache, y_train)

        row = {"family": family_name, "target_name": target_name, "layer": int(layer)}
        for eval_name, eval_idx in eval_sets.items():
            eval_idx = np.asarray(eval_idx, dtype=np.int64)
            row[f"{eval_name}_n"] = int(len(eval_idx))
            if len(eval_idx) == 0:
                row[f"{eval_name}_target_acc"] = None
                row[f"{eval_name}_{other_name}_agreement"] = None
                continue
            pred = clf.predict(hidden_states[eval_idx, layer, :].numpy())
            row[f"{eval_name}_target_acc"] = safe_accuracy(target_labels[eval_idx], pred)
            row[f"{eval_name}_{other_name}_agreement"] = safe_accuracy(other_labels[eval_idx], pred)
        results.append(row)

    key = "test_wrong_target_acc" if any(row.get("test_wrong_target_acc") is not None for row in results) else "test_all_target_acc"
    scored = [row for row in results if row.get(key) is not None]
    best = max(scored, key=lambda row: row[key]) if scored else None
    return {
        "family": family_name,
        "target_name": target_name,
        "other_name": other_name,
        "status": "completed",
        "split": split,
        "best_layer_by_primary": int(best["layer"]) if best else None,
        "best_primary_metric": float(best[key]) if best else None,
        "primary_metric": key,
        "results": results,
    }


def best_metric(family, metric):
    rows = family.get("results", [])
    scored = [row for row in rows if row.get(metric) is not None]
    if not scored:
        return None
    row = max(scored, key=lambda item: item[metric])
    return {"layer": int(row["layer"]), "value": float(row[metric]), "row": row}


def class_counts(labels):
    labels = np.asarray(labels)
    return {emotion: int((labels == idx).sum()) for idx, emotion in enumerate(EMOTIONS)}


def summarize_error_alignment(families):
    gold_wrong = best_metric(families["gold_all"], "test_wrong_target_acc")
    pred_wrong = best_metric(families["model_pred_all"], "test_wrong_target_acc")
    correct_transfer = best_metric(families["correct_gold"], "wrong_transfer_target_acc")
    correct_transfer_model = best_metric(families["correct_gold"], "wrong_transfer_model_pred_agreement")
    wrong_gold = best_metric(families["wrong_gold"], "test_all_target_acc")
    wrong_pred = best_metric(families["wrong_model_pred"], "test_all_target_acc")

    verdict = "mixed_or_insufficient"
    if gold_wrong and pred_wrong:
        diff = pred_wrong["value"] - gold_wrong["value"]
        if diff >= 0.10:
            verdict = "wrong_hidden_states_align_more_with_model_predictions"
        elif diff <= -0.10:
            verdict = "wrong_hidden_states_preserve_human_labels_better"
        elif gold_wrong["value"] >= 0.60 and pred_wrong["value"] >= 0.60:
            verdict = "wrong_hidden_states_encode_both_gold_and_model_decision_signals"
        else:
            verdict = "wrong_hidden_states_are_weakly_decodable"

    return {
        "gold_all_best_wrong_gold_acc": gold_wrong,
        "model_pred_all_best_wrong_pred_acc": pred_wrong,
        "correct_gold_best_wrong_transfer_gold_acc": correct_transfer,
        "correct_gold_best_wrong_transfer_model_pred_agreement": correct_transfer_model,
        "wrong_only_gold_best_acc": wrong_gold,
        "wrong_only_model_pred_best_acc": wrong_pred,
        "verdict": verdict,
    }


def setup_axis(ax):
    ax.set_facecolor("#ffffff")
    for spine in ax.spines.values():
        spine.set_color("#cfd5cc")
        spine.set_linewidth(0.8)
    ax.tick_params(colors=PALETTE["ink"], labelsize=8)


def plot_family_metric(ax, family, metrics, title):
    setup_axis(ax)
    rows = family.get("results", [])
    if not rows:
        ax.axis("off")
        ax.text(0.5, 0.5, "not trainable", ha="center", va="center", color=PALETTE["muted"])
        return
    layers = [row["layer"] for row in rows]
    colors = [PALETTE["blue"], PALETTE["green"], PALETTE["orange"], PALETTE["red"], PALETTE["purple"]]
    for idx, (metric, label) in enumerate(metrics):
        values = [np.nan if row.get(metric) is None else row[metric] for row in rows]
        ax.plot(layers, values, linewidth=2.0, marker="o", markersize=3, color=colors[idx % len(colors)], label=label)
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel("Layer", color=PALETTE["ink"])
    ax.set_ylabel("Accuracy / agreement", color=PALETTE["ink"])
    ax.set_ylim(0, 1.03)
    ax.grid(color=PALETTE["grid"], linewidth=0.8, alpha=0.75)
    ax.legend(frameon=False, fontsize=7.2, loc="best")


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


def plot_wrong_confusion(ax, gold_ids, pred_ids, title):
    setup_axis(ax)
    matrix = confusion_counts(gold_ids, pred_ids)
    normalized = normalize_rows(matrix)
    cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("err_cm", ["#f7f7f2", "#dfeadf", "#79b88b", "#236a62"])
    im = ax.imshow(normalized, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_title(title, fontsize=10.5, fontweight="bold", color=PALETTE["ink"])
    ax.set_xlabel("Model predicted emotion", color=PALETTE["ink"])
    ax.set_ylabel("Gold emotion", color=PALETTE["ink"])
    ax.set_xticks(np.arange(len(EMOTIONS)))
    ax.set_yticks(np.arange(len(EMOTIONS)))
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right", fontsize=6.4)
    ax.set_yticklabels(EMOTIONS, fontsize=6.4)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = normalized[i, j]
            if value >= 0.20:
                ax.text(j, i, f"{value:.0%}", ha="center", va="center", fontsize=5.6, color="white" if value > 0.45 else PALETTE["ink"])
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cbar.ax.tick_params(labelsize=6.5, colors=PALETTE["muted"])
    cbar.outline.set_edgecolor("#cfd5cc")


def save_plot(output_path, short_name, families, gold_ids, pred_ids, correct_mask, summary):
    fig = plt.figure(figsize=(15.5, 11.5), dpi=200, facecolor=PALETTE["paper"])
    grid = fig.add_gridspec(3, 2, height_ratios=[0.25, 1.0, 1.0], hspace=0.42, wspace=0.28)
    ax_title = fig.add_subplot(grid[0, :])
    ax_title.axis("off")
    ax_title.text(0.0, 0.68, f"{short_name} Error-centric Probe Analysis", fontsize=20, fontweight="bold", color=PALETTE["ink"])
    ax_title.text(
        0.0,
        0.22,
        f"Correct {summary['num_correct']}/{summary['num_examples']} ({summary['filter_accuracy']:.1%}), wrong {summary['num_wrong']}. "
        f"Verdict: {summary['error_alignment']['verdict']}.",
        fontsize=9.8,
        color=PALETTE["muted"],
    )

    plot_family_metric(
        fig.add_subplot(grid[1, 0]),
        families["gold_all"],
        [
            ("test_all_target_acc", "gold all"),
            ("test_correct_target_acc", "gold on correct"),
            ("test_wrong_target_acc", "gold on wrong"),
            ("test_wrong_model_pred_agreement", "agrees with model on wrong"),
        ],
        "Probe trained on human gold labels",
    )
    plot_family_metric(
        fig.add_subplot(grid[1, 1]),
        families["model_pred_all"],
        [
            ("test_all_target_acc", "model pred all"),
            ("test_correct_target_acc", "pred on correct"),
            ("test_wrong_target_acc", "pred on wrong"),
            ("test_wrong_gold_agreement", "agrees with gold on wrong"),
        ],
        "Probe trained on model predicted labels",
    )
    plot_family_metric(
        fig.add_subplot(grid[2, 0]),
        families["correct_gold"],
        [
            ("test_all_target_acc", "correct-test gold"),
            ("wrong_transfer_target_acc", "wrong-transfer gold"),
            ("wrong_transfer_model_pred_agreement", "wrong-transfer model agreement"),
        ],
        "Gold probe trained only on correct samples",
    )
    wrong_idx = np.where(~correct_mask)[0]
    plot_wrong_confusion(fig.add_subplot(grid[2, 1]), gold_ids[wrong_idx], pred_ids[wrong_idx], "Wrong-sample gold vs model prediction")

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def save_md(output_path, short_name, summary):
    ea = summary["error_alignment"]
    lines = [
        f"# {short_name} error-centric probing",
        "",
        f"- Total examples: {summary['num_examples']}",
        f"- Correct model predictions: {summary['num_correct']} ({summary['filter_accuracy']:.1%})",
        f"- Wrong model predictions: {summary['num_wrong']} ({summary['wrong_rate']:.1%})",
        f"- Interpretation tag: `{ea['verdict']}`",
        "",
        "## Key metrics",
        "",
        "| Metric | Layer | Value |",
        "|---|---:|---:|",
    ]

    metric_rows = [
        ("Gold-label probe on wrong samples", ea.get("gold_all_best_wrong_gold_acc")),
        ("Model-pred probe on wrong samples", ea.get("model_pred_all_best_wrong_pred_acc")),
        ("Correct-trained gold probe transfer to wrong", ea.get("correct_gold_best_wrong_transfer_gold_acc")),
        ("Correct-trained gold probe agrees with model wrong pred", ea.get("correct_gold_best_wrong_transfer_model_pred_agreement")),
        ("Wrong-only gold-label probe", ea.get("wrong_only_gold_best_acc")),
        ("Wrong-only model-pred probe", ea.get("wrong_only_model_pred_best_acc")),
    ]
    for label, item in metric_rows:
        if item is None:
            lines.append(f"| {label} | - | - |")
        else:
            lines.append(f"| {label} | {item['layer']} | {item['value']:.3f} |")

    lines.extend(
        [
            "",
            "## How to read this",
            "",
            "If the model-pred probe is stronger on wrong samples than the gold-label probe, the hidden state is closer to the model's wrong decision. "
            "If the gold-label probe remains strong on wrong samples, the correct human emotion is still recoverable and the error is more likely in the readout/decision step.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    short_name = args.model_short_name or model_basename(args.model_path)
    output_dir = Path(args.output_dir) / short_name
    results_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_path = output_dir / "error_probe_results.json"
    if summary_path.exists() and not args.force:
        print(f"Existing results found: {summary_path}")
        print("Use --force to rerun.")
        return

    data = load_data(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, padding_side="left", trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype_from_arg(args.dtype),
        device_map=args.device if args.device == "cuda" else None,
        trust_remote_code=True,
    )
    if args.device != "cuda":
        model = model.to(args.device)
    model.eval()

    emotion_token_ids = emotion_to_token_ids(EMOTIONS, tokenizer)
    hidden_states, emotion_logits = collect_hidden_logits(args, data, tokenizer, model, emotion_token_ids)
    probs = emotion_logits.softmax(dim=-1)
    pred_ids = emotion_logits.argmax(dim=-1).long().numpy()
    gold_ids = data["emotion_id"].to_numpy(dtype=np.int64)
    correct_mask = pred_ids == gold_ids
    wrong_mask = ~correct_mask

    if args.save_hidden_states:
        torch.save(
            {
                "hidden_states": hidden_states,
                "emotion_logits": emotion_logits,
                "gold_ids": torch.tensor(gold_ids),
                "pred_ids": torch.tensor(pred_ids),
            },
            output_dir / "error_probe_hidden_logits.pt",
        )
    else:
        torch.save(
            {
                "emotion_logits": emotion_logits,
                "gold_ids": torch.tensor(gold_ids),
                "pred_ids": torch.tensor(pred_ids),
                "correct_mask": torch.tensor(correct_mask),
            },
            output_dir / "error_probe_logits.pt",
        )

    extra_wrong = {"wrong_transfer": wrong_mask}
    families = {
        "gold_all": run_probe_family(
            hidden_states,
            gold_ids,
            pred_ids,
            correct_mask,
            np.ones_like(correct_mask, dtype=bool),
            "gold_all",
            "gold",
            "model_pred",
            args,
        ),
        "model_pred_all": run_probe_family(
            hidden_states,
            pred_ids,
            gold_ids,
            correct_mask,
            np.ones_like(correct_mask, dtype=bool),
            "model_pred_all",
            "model_pred",
            "gold",
            args,
        ),
        "correct_gold": run_probe_family(
            hidden_states,
            gold_ids,
            pred_ids,
            correct_mask,
            correct_mask,
            "correct_gold",
            "gold",
            "model_pred",
            args,
            extra_eval_masks=extra_wrong,
        ),
        "wrong_gold": run_probe_family(
            hidden_states,
            gold_ids,
            pred_ids,
            correct_mask,
            wrong_mask,
            "wrong_gold",
            "gold",
            "model_pred",
            args,
        ),
        "wrong_model_pred": run_probe_family(
            hidden_states,
            pred_ids,
            gold_ids,
            correct_mask,
            wrong_mask,
            "wrong_model_pred",
            "model_pred",
            "gold",
            args,
        ),
    }

    max_prob = probs.max(dim=-1).values.numpy()
    sorted_probs = torch.sort(probs, dim=-1, descending=True).values
    margin = (sorted_probs[:, 0] - sorted_probs[:, 1]).numpy()

    summary = {
        "model_path": str(args.model_path),
        "model_short_name": short_name,
        "prompt_type": args.prompt_type,
        "num_examples": int(len(data)),
        "num_correct": int(correct_mask.sum()),
        "num_wrong": int(wrong_mask.sum()),
        "filter_accuracy": float(correct_mask.mean()),
        "wrong_rate": float(wrong_mask.mean()),
        "gold_class_counts": class_counts(gold_ids),
        "pred_class_counts": class_counts(pred_ids),
        "wrong_gold_class_counts": class_counts(gold_ids[wrong_mask]),
        "wrong_pred_class_counts": class_counts(pred_ids[wrong_mask]),
        "mean_confidence_correct": float(max_prob[correct_mask].mean()) if correct_mask.any() else None,
        "mean_confidence_wrong": float(max_prob[wrong_mask].mean()) if wrong_mask.any() else None,
        "mean_margin_correct": float(margin[correct_mask].mean()) if correct_mask.any() else None,
        "mean_margin_wrong": float(margin[wrong_mask].mean()) if wrong_mask.any() else None,
        "families": families,
        "error_alignment": summarize_error_alignment(families),
        "status": "completed",
    }

    save_json(output_dir / "error_probe_results.json", summary)
    save_json(results_dir / f"{short_name.lower()}_error_probe_results.json", summary)

    rows = []
    for family_name, family in families.items():
        for row in family.get("results", []):
            rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / "error_probe_results.csv", index=False)
    pd.DataFrame(rows).to_csv(results_dir / f"{short_name.lower()}_error_probe_results.csv", index=False)

    save_plot(output_dir / "error_probe_report.png", short_name, families, gold_ids, pred_ids, correct_mask, summary)
    save_plot(results_dir / f"{short_name.lower()}_error_probe_report.png", short_name, families, gold_ids, pred_ids, correct_mask, summary)
    save_md(output_dir / "error_probe_analysis.md", short_name, summary)
    save_md(results_dir / f"{short_name.lower()}_error_probe_analysis.md", short_name, summary)

    print(json.dumps(to_jsonable({k: v for k, v in summary.items() if k != "families"}), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
