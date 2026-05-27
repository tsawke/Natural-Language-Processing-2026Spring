import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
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


def parse_args():
    parser = argparse.ArgumentParser(description="Generic HuggingFace replication of the paper's fuller pipeline.")
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--model_short_name", default=None)
    parser.add_argument("--data_path", default=str(EMO_DIR / "data" / "enVent_gen_Data.csv"))
    parser.add_argument("--output_dir", default=str(PROJECT_DIR / "outputs_full_hf"))
    parser.add_argument("--results_dir", default=str(PROJECT_DIR / "results"))
    parser.add_argument("--prompt_type", default="joy_sadness_0")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--sample_limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument(
        "--steps",
        nargs="*",
        default=[
            "filter",
            "bbox",
            "hidden",
            "emotion_probe",
            "nonlinear_probe",
            "appraisal_probe",
            "zero",
            "random",
            "patch",
            "emotion_promotion",
            "appraisal_surgery",
        ],
        help="Subset of: filter bbox hidden emotion_probe nonlinear_probe appraisal_probe zero random patch emotion_promotion appraisal_surgery",
    )
    parser.add_argument("--layers", default="all", help="'all' or comma-separated layer ids.")
    parser.add_argument("--intervention_stride", type=int, default=2)
    parser.add_argument("--span", type=int, default=3)
    parser.add_argument("--patch_experiments", type=int, default=40)
    parser.add_argument("--promotion_emotions", nargs="*", default=["anger", "joy", "fear", "sadness"])
    parser.add_argument("--surgery_appraisals", nargs="*", default=["pleasantness:+1", "pleasantness:-1", "other_responsblt:+1"])
    parser.add_argument("--promotion_beta", type=float, default=1.0)
    parser.add_argument("--normalize_promotion", action="store_true")
    parser.add_argument("--drop_rare_filtered_classes", action="store_true")
    parser.add_argument("--min_class_count", type=int, default=2)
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


def model_basename(path):
    path = Path(path)
    if path.exists():
        return path.name
    return str(path).rstrip("/").split("/")[-1]


def batch_iter(items, batch_size):
    for start in range(0, len(items), batch_size):
        yield start, items[start : start + batch_size]


def to_jsonable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, torch.Tensor):
        if value.numel() == 1:
            return to_jsonable(value.item())
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2, ensure_ascii=True)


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
        data = data.sample(n=min(args.sample_limit, len(data)), random_state=args.seed)
    return data.reset_index(drop=True)


def emotion_to_token_ids(emotion_labels, tokenizer):
    probe_text = "Hello, I am a random text."
    batch = [f"{probe_text} {label}" for label in emotion_labels]
    inputs = tokenizer(batch, padding=True, truncation=False, return_tensors="pt")
    return inputs["input_ids"][:, -1]


def tokenize_batch(tokenizer, texts, args):
    return tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
    ).to(args.device)


def forward_model(model, inputs, output_hidden_states=False):
    kwargs = {"use_cache": False, "return_dict": True, "output_hidden_states": output_hidden_states}
    try:
        return model(**inputs, logits_to_keep=1, **kwargs)
    except TypeError:
        return model(**inputs, **kwargs)


def collect_logits(data, tokenizer, model, emotion_token_ids, args, desc="logits"):
    logits_out = []
    texts = data["input_text"].tolist()
    for _, batch_texts in tqdm(
        batch_iter(texts, args.batch_size),
        total=math.ceil(len(texts) / args.batch_size),
        desc=desc,
    ):
        inputs = tokenize_batch(tokenizer, batch_texts, args)
        with torch.inference_mode():
            outputs = forward_model(model, inputs, output_hidden_states=False)
        logits = outputs.logits[:, -1, :][:, emotion_token_ids.to(outputs.logits.device)]
        logits_out.append(logits.float().cpu())
        del outputs, logits
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return torch.cat(logits_out, dim=0)


def collect_hidden_states(data, tokenizer, model, layer_ids, args):
    all_hidden = []
    texts = data["input_text"].tolist()
    for _, batch_texts in tqdm(
        batch_iter(texts, args.batch_size),
        total=math.ceil(len(texts) / args.batch_size),
        desc="hidden",
    ):
        inputs = tokenize_batch(tokenizer, batch_texts, args)
        with torch.inference_mode():
            outputs = forward_model(model, inputs, output_hidden_states=True)
        # hidden_states[0] is embedding output; hidden_states[1:] are block outputs.
        hidden = torch.stack([outputs.hidden_states[layer + 1][:, -1, :].float().cpu() for layer in layer_ids], dim=1)
        all_hidden.append(hidden)
        del outputs, hidden
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return torch.cat(all_hidden, dim=0)


def get_decoder_layers(model):
    candidates = [
        ("model", "layers"),
        ("model", "decoder", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("base_model", "model", "layers"),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if not hasattr(obj, attr):
                ok = False
                break
            obj = getattr(obj, attr)
        if ok and hasattr(obj, "__len__"):
            return obj
    raise ValueError("Could not find decoder layers for this model.")


def output_hidden_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple):
        return output[0]
    if isinstance(output, list):
        return output[0]
    raise TypeError(f"Unsupported layer output type: {type(output)!r}")


def replace_output_hidden(output, new_hidden):
    if isinstance(output, torch.Tensor):
        return new_hidden
    if isinstance(output, tuple):
        return (new_hidden,) + output[1:]
    if isinstance(output, list):
        out = list(output)
        out[0] = new_hidden
        return out
    raise TypeError(f"Unsupported layer output type: {type(output)!r}")


def run_with_layer_edit(model, layers, layer_ids, edit_by_layer, inputs):
    handles = []

    def make_hook(layer_id):
        def hook(_module, _inputs, output):
            hidden = output_hidden_tensor(output)
            new_hidden = edit_by_layer(layer_id, hidden)
            return replace_output_hidden(output, new_hidden)
        return hook

    for layer_id in layer_ids:
        handles.append(layers[layer_id].register_forward_hook(make_hook(layer_id)))
    try:
        with torch.inference_mode():
            return forward_model(model, inputs, output_hidden_states=False)
    finally:
        for handle in handles:
            handle.remove()


def collect_intervened_logits(data, tokenizer, model, emotion_token_ids, layers, layer_ids, args, mode, seed=100):
    returned = []
    rng = torch.Generator(device=args.device)
    rng.manual_seed(seed)

    def edit_by_layer(_layer_id, hidden):
        edited = hidden.clone()
        values = edited[:, [-1], :]
        if mode == "zero":
            edited[:, [-1], :] = 0
        elif mode == "random":
            random_values = torch.randn(values.shape, generator=rng, device=values.device, dtype=values.dtype)
            random_values = random_values / random_values.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            random_values = random_values * values.norm(dim=-1, keepdim=True)
            edited[:, [-1], :] = random_values
        else:
            raise ValueError(mode)
        return edited

    texts = data["input_text"].tolist()
    for _, batch_texts in tqdm(
        batch_iter(texts, args.batch_size),
        total=math.ceil(len(texts) / args.batch_size),
        desc=f"{mode}:{layer_ids[0]}-{layer_ids[-1]}",
        leave=False,
    ):
        inputs = tokenize_batch(tokenizer, batch_texts, args)
        outputs = run_with_layer_edit(model, layers, layer_ids, edit_by_layer, inputs)
        logits = outputs.logits[:, -1, :][:, emotion_token_ids.to(outputs.logits.device)]
        returned.append(logits.float().cpu())
        del outputs, logits
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return torch.cat(returned, dim=0)


def capture_layer_values(model, layers, layer_ids, inputs):
    cache = {}
    handles = []

    def make_hook(layer_id):
        def hook(_module, _inputs, output):
            cache[layer_id] = output_hidden_tensor(output)[:, [-1], :].detach().clone()
            return output
        return hook

    for layer_id in layer_ids:
        handles.append(layers[layer_id].register_forward_hook(make_hook(layer_id)))
    try:
        with torch.inference_mode():
            outputs = forward_model(model, inputs, output_hidden_states=False)
    finally:
        for handle in handles:
            handle.remove()
    return outputs, cache


def patch_single_pair(source_text, target_text, tokenizer, model, emotion_token_ids, layers, layer_ids, args):
    source_inputs = tokenize_batch(tokenizer, [source_text], args)
    target_inputs = tokenize_batch(tokenizer, [target_text], args)

    source_outputs, source_cache = capture_layer_values(model, layers, layer_ids, source_inputs)
    with torch.inference_mode():
        target_outputs = forward_model(model, target_inputs, output_hidden_states=False)

    def edit_by_layer(layer_id, hidden):
        edited = hidden.clone()
        edited[:, [-1], :] = source_cache[layer_id].to(hidden.device, dtype=hidden.dtype)
        return edited

    patched_outputs = run_with_layer_edit(model, layers, layer_ids, edit_by_layer, target_inputs)
    ids = emotion_token_ids.to(patched_outputs.logits.device)
    return {
        "source_clean": source_outputs.logits[:, -1, :][:, ids].float().cpu()[0],
        "target_clean": target_outputs.logits[:, -1, :][:, ids].float().cpu()[0],
        "patched": patched_outputs.logits[:, -1, :][:, ids].float().cpu()[0],
    }


def fit_emotion_probe(hidden, labels, seed, nonlinear=False):
    x = hidden.numpy()
    y = labels.numpy()
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=seed, stratify=y)
    if nonlinear:
        clf = MLPClassifier(hidden_layer_sizes=(32,), max_iter=250, activation="relu", random_state=seed)
    else:
        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    clf.fit(x_train, y_train)
    row = {
        "accuracy_train": float(clf.score(x_train, y_train)),
        "accuracy_test": float(clf.score(x_test, y_test)),
    }
    if not nonlinear:
        row["classes"] = [int(v) for v in clf.classes_]
        row["weights"] = clf.coef_.astype(np.float32)
        row["bias"] = clf.intercept_.astype(np.float32)
    return row


def run_emotion_probes(hidden_states, labels, layer_ids, args, nonlinear=False):
    results = []
    weights = {}
    desc = "nonlinear_probe" if nonlinear else "emotion_probe"
    for idx, layer in tqdm(list(enumerate(layer_ids)), desc=desc):
        row = fit_emotion_probe(hidden_states[:, idx, :], labels.cpu(), args.seed, nonlinear=nonlinear)
        row["layer"] = int(layer)
        if not nonlinear:
            weights[int(layer)] = {
                "classes": row.pop("classes"),
                "weights": row.pop("weights"),
                "bias": row.pop("bias"),
            }
        results.append(row)
    return results, weights


def run_appraisal_probe(hidden_states, appraisal_values, layer_ids, args):
    results = {}
    weights = {}
    for app_idx, appraisal in enumerate(tqdm(APPRAISALS, desc="appraisal_probe")):
        results[appraisal] = []
        weights[appraisal] = {}
        y = appraisal_values[:, app_idx].numpy()
        for h_idx, layer in enumerate(layer_ids):
            x = hidden_states[:, h_idx, :].numpy()
            x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=args.seed)
            reg = Ridge(alpha=5.0)
            reg.fit(x_train, y_train)
            pred_train = reg.predict(x_train)
            pred_test = reg.predict(x_test)
            results[appraisal].append(
                {
                    "layer": int(layer),
                    "mse_train": float(mean_squared_error(y_train, pred_train)),
                    "mse_test": float(mean_squared_error(y_test, pred_test)),
                    "r2_train": float(r2_score(y_train, pred_train)),
                    "r2_test": float(r2_score(y_test, pred_test)),
                }
            )
            weights[appraisal][int(layer)] = {
                "weights": reg.coef_.astype(np.float32),
                "bias": np.asarray(reg.intercept_, dtype=np.float32),
            }
    return results, weights


def gold_logit_delta(clean_logits, new_logits, labels):
    labels = labels.long()
    clean_gold = clean_logits.gather(1, labels[:, None]).squeeze(1)
    new_gold = new_logits.gather(1, labels[:, None]).squeeze(1)
    clean_prob = clean_logits.softmax(dim=-1).gather(1, labels[:, None]).squeeze(1)
    new_prob = new_logits.softmax(dim=-1).gather(1, labels[:, None]).squeeze(1)
    return {
        "mean_gold_logit_delta": float((new_gold - clean_gold).mean()),
        "mean_gold_prob_delta": float((new_prob - clean_prob).mean()),
        "mean_abs_logit_delta": float((new_logits - clean_logits).abs().mean()),
    }


def intervention_layer_windows(num_layers, span, stride):
    half = span // 2
    centers = list(range(half, num_layers - half, max(1, stride)))
    return [(center, list(range(center - half, center + half + 1))) for center in centers]


def run_interventions(data, tokenizer, model, emotion_token_ids, layers, clean_logits, labels, args, mode):
    results = {}
    for center, layer_ids in tqdm(intervention_layer_windows(len(layers), args.span, args.intervention_stride), desc=mode):
        logits = collect_intervened_logits(data, tokenizer, model, emotion_token_ids, layers, layer_ids, args, mode)
        results[int(center)] = {
            "layers": [int(v) for v in layer_ids],
            "metrics": gold_logit_delta(clean_logits, logits, labels),
        }
    return results


def sample_patch_pairs(data, num_pairs, seed):
    rng = np.random.default_rng(seed)
    by_emotion = {emotion: data.index[data["emotion"] == emotion].to_numpy() for emotion in data["emotion"].unique()}
    emotions = [emotion for emotion, ids in by_emotion.items() if len(ids) > 0]
    pairs = []
    while len(pairs) < num_pairs and len(emotions) >= 2:
        source_emotion, target_emotion = rng.choice(emotions, size=2, replace=False)
        source_idx = int(rng.choice(by_emotion[source_emotion]))
        target_idx = int(rng.choice(by_emotion[target_emotion]))
        pairs.append((source_idx, target_idx))
    return pairs


def run_activation_patching(data, tokenizer, model, emotion_token_ids, layers, args):
    pairs = sample_patch_pairs(data, args.patch_experiments, args.seed)
    results = {}
    for center, layer_ids in tqdm(intervention_layer_windows(len(layers), args.span, args.intervention_stride), desc="patch"):
        source_gains = []
        target_drops = []
        source_prob_gains = []
        for source_idx, target_idx in tqdm(pairs, desc=f"patch:{center}", leave=False):
            source = data.loc[source_idx]
            target = data.loc[target_idx]
            out = patch_single_pair(source["input_text"], target["input_text"], tokenizer, model, emotion_token_ids, layers, layer_ids, args)
            source_id = int(source["emotion_id"])
            target_id = int(target["emotion_id"])
            source_gains.append(float(out["patched"][source_id] - out["target_clean"][source_id]))
            target_drops.append(float(out["patched"][target_id] - out["target_clean"][target_id]))
            source_prob_gains.append(float(out["patched"].softmax(dim=-1)[source_id] - out["target_clean"].softmax(dim=-1)[source_id]))
        results[int(center)] = {
            "layers": [int(v) for v in layer_ids],
            "num_pairs": len(pairs),
            "mean_source_logit_gain": float(np.mean(source_gains)) if source_gains else None,
            "mean_target_logit_delta": float(np.mean(target_drops)) if target_drops else None,
            "mean_source_prob_gain": float(np.mean(source_prob_gains)) if source_prob_gains else None,
        }
    return results


def collect_promoted_logits(data, tokenizer, model, emotion_token_ids, layers, vector_by_layer, args):
    returned = []
    layer_ids = sorted(vector_by_layer)

    def edit_by_layer(layer_id, hidden):
        vec = vector_by_layer[layer_id].to(hidden.device, dtype=hidden.dtype)
        if args.normalize_promotion:
            vec = vec / vec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        edited = hidden.clone()
        edited[:, [-1], :] = edited[:, [-1], :] + args.promotion_beta * vec.view(1, 1, -1)
        return edited

    texts = data["input_text"].tolist()
    for _, batch_texts in tqdm(
        batch_iter(texts, args.batch_size),
        total=math.ceil(len(texts) / args.batch_size),
        desc="promotion",
        leave=False,
    ):
        inputs = tokenize_batch(tokenizer, batch_texts, args)
        outputs = run_with_layer_edit(model, layers, layer_ids, edit_by_layer, inputs)
        logits = outputs.logits[:, -1, :][:, emotion_token_ids.to(outputs.logits.device)]
        returned.append(logits.float().cpu())
        del outputs, logits
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return torch.cat(returned, dim=0)


def run_emotion_promotion(data, tokenizer, model, emotion_token_ids, layers, clean_logits, emotion_weights, args):
    results = {}
    for emotion in args.promotion_emotions:
        emotion_id = EMOTIONS.index(emotion)
        results[emotion] = {}
        for center, layer_ids in tqdm(intervention_layer_windows(len(layers), args.span, args.intervention_stride), desc=f"promote:{emotion}"):
            vector_by_layer = {}
            for layer_id in layer_ids:
                if layer_id not in emotion_weights:
                    continue
                classes = emotion_weights[layer_id]["classes"]
                if emotion_id not in classes:
                    continue
                class_row = classes.index(emotion_id)
                vector_by_layer[layer_id] = torch.from_numpy(emotion_weights[layer_id]["weights"][class_row])
            if not vector_by_layer:
                continue
            logits = collect_promoted_logits(data, tokenizer, model, emotion_token_ids, layers, vector_by_layer, args)
            promoted_delta = logits[:, emotion_id] - clean_logits[:, emotion_id]
            promoted_prob_delta = logits.softmax(dim=-1)[:, emotion_id] - clean_logits.softmax(dim=-1)[:, emotion_id]
            results[emotion][int(center)] = {
                "layers": [int(v) for v in vector_by_layer],
                "mean_promoted_logit_delta": float(promoted_delta.mean()),
                "mean_promoted_prob_delta": float(promoted_prob_delta.mean()),
            }
    return results


def parse_surgery_specs(specs):
    parsed = []
    for spec in specs:
        if ":" not in spec:
            raise ValueError(f"Bad surgery spec {spec!r}; expected appraisal:+1")
        name, coeff = spec.split(":", 1)
        if name not in APPRAISALS:
            raise ValueError(f"Unknown appraisal in surgery spec: {name}")
        parsed.append((name, float(coeff)))
    return parsed


def run_appraisal_surgery(data, tokenizer, model, emotion_token_ids, layers, clean_logits, appraisal_weights, args):
    results = {}
    for appraisal, coeff in parse_surgery_specs(args.surgery_appraisals):
        key = f"{appraisal}:{coeff:+.1f}"
        results[key] = {}
        for center, layer_ids in tqdm(intervention_layer_windows(len(layers), args.span, args.intervention_stride), desc=f"surgery:{appraisal}"):
            vector_by_layer = {}
            for layer_id in layer_ids:
                if layer_id in appraisal_weights[appraisal]:
                    vector_by_layer[layer_id] = coeff * torch.from_numpy(appraisal_weights[appraisal][layer_id]["weights"])
            if not vector_by_layer:
                continue
            logits = collect_promoted_logits(data, tokenizer, model, emotion_token_ids, layers, vector_by_layer, args)
            delta = logits.softmax(dim=-1).mean(dim=0) - clean_logits.softmax(dim=-1).mean(dim=0)
            top = torch.argsort(delta.abs(), descending=True)[:5]
            results[key][int(center)] = {
                "layers": [int(v) for v in vector_by_layer],
                "top_mean_prob_deltas": {EMOTIONS[int(i)]: float(delta[int(i)]) for i in top},
            }
    return results


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    short_name = args.model_short_name or model_basename(args.model_path)
    output_dir = Path(args.output_dir) / short_name
    results_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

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

    layers = get_decoder_layers(model)
    if args.layers == "all":
        layer_ids = list(range(len(layers)))
    else:
        layer_ids = [int(v) for v in args.layers.split(",") if v.strip()]
    if not layer_ids:
        raise ValueError("No layers selected.")

    emotion_token_ids = emotion_to_token_ids(EMOTIONS, tokenizer)
    summary = {
        "model_path": str(args.model_path),
        "model_short_name": short_name,
        "num_input_examples": int(len(data)),
        "num_layers": int(len(layers)),
        "layer_ids": layer_ids,
        "steps": args.steps,
    }

    clean_logits_path = output_dir / "clean_emotion_logits.pt"
    filtered_path = output_dir / "filtered_train_data.csv"
    if args.force or not clean_logits_path.exists() or not filtered_path.exists():
        clean_logits_all = collect_logits(data, tokenizer, model, emotion_token_ids, args, desc="filter_logits")
        gold_all = torch.tensor(data["emotion_id"].to_numpy(), dtype=torch.long)
        pred_all = clean_logits_all.argmax(dim=-1)
        keep_mask = pred_all == gold_all
        filtered = data.loc[keep_mask.numpy()].copy()
        class_counts = filtered["emotion"].value_counts().reindex(EMOTIONS, fill_value=0)
        dropped = []
        if args.drop_rare_filtered_classes:
            rare = class_counts[(class_counts > 0) & (class_counts < args.min_class_count)].index.tolist()
            if rare:
                dropped = rare
                filtered = filtered.loc[~filtered["emotion"].isin(rare)].copy()
                keep_mask = keep_mask.clone()
                keep_mask[np.where(data["emotion"].isin(rare).to_numpy())[0]] = False
                class_counts = filtered["emotion"].value_counts().reindex(EMOTIONS, fill_value=0)

        filtered.to_csv(filtered_path, index=False)
        torch.save(
            {
                "clean_logits_all": clean_logits_all,
                "gold_ids_all": gold_all,
                "pred_ids_all": pred_all,
                "keep_mask": keep_mask,
                "clean_logits": clean_logits_all[keep_mask],
                "gold_ids": gold_all[keep_mask],
            },
            clean_logits_path,
        )
    else:
        filtered = pd.read_csv(filtered_path)

    clean_bundle = torch.load(clean_logits_path, map_location="cpu", weights_only=False)
    clean_logits = clean_bundle["clean_logits"]
    labels = clean_bundle["gold_ids"].long()
    filtered = pd.read_csv(filtered_path)
    appraisal_values = torch.tensor(filtered[APPRAISALS].to_numpy(dtype=np.float32))

    class_counts = filtered["emotion"].value_counts().reindex(EMOTIONS, fill_value=0)
    summary.update(
        {
            "num_filtered_examples": int(len(filtered)),
            "filter_accuracy": float(len(filtered) / len(data)),
            "class_counts": {emotion: int(count) for emotion, count in class_counts.items()},
            "retained_emotions": [emotion for emotion, count in class_counts.items() if count > 0],
        }
    )
    if len(filtered) < 20 or (class_counts > 0).sum() < 2 or class_counts[class_counts > 0].min() < 2:
        summary["status"] = "not_trainable_after_filter"
        save_json(output_dir / "full_pipeline_summary.json", summary)
        save_json(results_dir / f"{short_name.lower()}_full_pipeline_summary.json", summary)
        print(json.dumps(summary, indent=2))
        return

    hidden_path = output_dir / f"hidden_states_block_last_layers_{'_'.join(map(str, layer_ids))}.pt"
    hidden_states = None
    if any(step in args.steps for step in ["hidden", "emotion_probe", "nonlinear_probe", "appraisal_probe", "emotion_promotion", "appraisal_surgery"]):
        if args.force or not hidden_path.exists():
            hidden_states = collect_hidden_states(filtered, tokenizer, model, layer_ids, args)
            if args.save_hidden_states:
                torch.save({"layer_ids": layer_ids, "hidden_states": hidden_states}, hidden_path)
        else:
            hidden_states = torch.load(hidden_path, map_location="cpu", weights_only=False)["hidden_states"]

    if "bbox" in args.steps:
        bbox = fit_emotion_probe(appraisal_values, labels, args.seed, nonlinear=False)
        summary["bbox_appraisal_to_emotion"] = {
            "accuracy_train": bbox["accuracy_train"],
            "accuracy_test": bbox["accuracy_test"],
        }

    emotion_weights = None
    if "emotion_probe" in args.steps:
        emotion_probe_results, emotion_weights = run_emotion_probes(hidden_states, labels, layer_ids, args, nonlinear=False)
        torch.save({"results": emotion_probe_results, "weights": emotion_weights}, output_dir / "emotion_probe_block_last.pt")
        best = max(emotion_probe_results, key=lambda row: row["accuracy_test"])
        summary["emotion_probe"] = {"best_layer": int(best["layer"]), "best_test_accuracy": float(best["accuracy_test"])}

    if "nonlinear_probe" in args.steps:
        nonlinear_results, _ = run_emotion_probes(hidden_states, labels, layer_ids, args, nonlinear=True)
        torch.save({"results": nonlinear_results}, output_dir / "nonlinear_emotion_probe_block_last.pt")
        best = max(nonlinear_results, key=lambda row: row["accuracy_test"])
        summary["nonlinear_emotion_probe"] = {"best_layer": int(best["layer"]), "best_test_accuracy": float(best["accuracy_test"])}

    appraisal_weights = None
    if "appraisal_probe" in args.steps:
        appraisal_results, appraisal_weights = run_appraisal_probe(hidden_states, appraisal_values, layer_ids, args)
        torch.save({"results": appraisal_results, "weights": appraisal_weights}, output_dir / "appraisal_probe_block_last.pt")
        best_by_appraisal = {}
        for appraisal, rows in appraisal_results.items():
            best = max(rows, key=lambda row: row["r2_test"])
            best_by_appraisal[appraisal] = {"best_layer": int(best["layer"]), "best_r2_test": float(best["r2_test"])}
        summary["appraisal_probe"] = {
            "mean_best_r2_test": float(np.mean([v["best_r2_test"] for v in best_by_appraisal.values()])),
            "best_by_appraisal": best_by_appraisal,
        }

    if "zero" in args.steps:
        zero_results = run_interventions(filtered, tokenizer, model, emotion_token_ids, layers, clean_logits, labels, args, "zero")
        torch.save(zero_results, output_dir / "zero_intervention_block_last.pt")
        best_effect = min(zero_results.items(), key=lambda kv: kv[1]["metrics"]["mean_gold_logit_delta"])
        summary["zero_intervention"] = {"strongest_center_layer": int(best_effect[0]), **best_effect[1]["metrics"]}

    if "random" in args.steps:
        random_results = run_interventions(filtered, tokenizer, model, emotion_token_ids, layers, clean_logits, labels, args, "random")
        torch.save(random_results, output_dir / "random_intervention_block_last.pt")
        best_effect = max(random_results.items(), key=lambda kv: abs(kv[1]["metrics"]["mean_gold_logit_delta"]))
        summary["random_intervention"] = {"strongest_center_layer": int(best_effect[0]), **best_effect[1]["metrics"]}

    if "patch" in args.steps:
        patch_results = run_activation_patching(filtered, tokenizer, model, emotion_token_ids, layers, args)
        torch.save(patch_results, output_dir / "activation_patching_block_last.pt")
        best_patch = max(patch_results.items(), key=lambda kv: kv[1]["mean_source_prob_gain"] or -1e9)
        summary["activation_patching"] = {"best_center_layer": int(best_patch[0]), **best_patch[1]}

    if "emotion_promotion" in args.steps:
        if emotion_weights is None:
            probe_bundle = torch.load(output_dir / "emotion_probe_block_last.pt", map_location="cpu", weights_only=False)
            emotion_weights = probe_bundle["weights"]
        promotion_results = run_emotion_promotion(filtered, tokenizer, model, emotion_token_ids, layers, clean_logits, emotion_weights, args)
        torch.save(promotion_results, output_dir / "emotion_promotion_block_last.pt")
        summary["emotion_promotion"] = {}
        for emotion, rows in promotion_results.items():
            if rows:
                best = max(rows.items(), key=lambda kv: kv[1]["mean_promoted_prob_delta"])
                summary["emotion_promotion"][emotion] = {"best_center_layer": int(best[0]), **best[1]}

    if "appraisal_surgery" in args.steps:
        if appraisal_weights is None:
            app_bundle = torch.load(output_dir / "appraisal_probe_block_last.pt", map_location="cpu", weights_only=False)
            appraisal_weights = app_bundle["weights"]
        surgery_results = run_appraisal_surgery(filtered, tokenizer, model, emotion_token_ids, layers, clean_logits, appraisal_weights, args)
        torch.save(surgery_results, output_dir / "appraisal_surgery_block_last.pt")
        summary["appraisal_surgery"] = {
            spec: max(rows.items(), key=lambda kv: sum(abs(v) for v in kv[1]["top_mean_prob_deltas"].values()))[1]
            for spec, rows in surgery_results.items()
            if rows
        }

    summary["status"] = "completed"
    save_json(output_dir / "full_pipeline_summary.json", summary)
    save_json(results_dir / f"{short_name.lower()}_full_pipeline_summary.json", summary)
    print(json.dumps(to_jsonable(summary), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
