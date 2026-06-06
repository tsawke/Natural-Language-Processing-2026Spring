"""
Direct Preference Optimization (DPO) training script for CS310 NLP A5.

This file keeps the assignment-provided structure, fills every required code
region, and adds reproducible CLI defaults for a 12GB local GPU.
"""

import argparse
import json
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tiktoken
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from utils import GPTModel


DEFAULT_SEED = 123
DEFAULT_PAD_TOKEN_ID = 50256


#####################################
# Dataset utilities
#####################################


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


class PreferenceDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # Pre-tokenize texts
        self.encoded_texts = []
        for entry in data:
            ### START YOUR CODE ###
            prompt = format_input(entry)
            chosen = entry["chosen"]
            rejected = entry["rejected"]
            ### END YOUR CODE ###

            chosen_full_text = prompt + "\n\n" + chosen
            rejected_full_text = prompt + "\n\n" + rejected

            ### START YOUR CODE ###
            prompt_tokens = tokenizer.encode(prompt, allowed_special={"<|endoftext|>"})
            chosen_full_tokens = tokenizer.encode(
                chosen_full_text, allowed_special={"<|endoftext|>"}
            )
            rejected_full_tokens = tokenizer.encode(
                rejected_full_text, allowed_special={"<|endoftext|>"}
            )
            ### END YOUR CODE ###

            self.encoded_texts.append(
                {
                    "prompt": prompt_tokens,
                    "chosen": chosen_full_tokens,
                    "rejected": rejected_full_tokens,
                }
            )

    def __getitem__(self, index):
        item = self.encoded_texts[index].copy()
        item["index"] = index
        return item

    def __len__(self):
        return len(self.data)


def custom_collate_fn(
    batch,
    pad_token_id=DEFAULT_PAD_TOKEN_ID,
    allowed_max_length=None,
    mask_prompt_tokens=True,
    device="cpu",
):
    batch_data = {
        "prompt": [],
        "chosen": [],
        "rejected": [],
        "rejected_mask": [],
        "chosen_mask": [],
        "indices": [],
    }

    max_length_common = 0
    if batch:
        for key in ["chosen", "rejected"]:
            current_max = max(len(item[key]) + 1 for item in batch)
            max_length_common = max(max_length_common, current_max)

    for item in batch:
        batch_data["indices"].append(item["index"])
        prompt = torch.tensor(item["prompt"], dtype=torch.long)
        batch_data["prompt"].append(prompt)

        for key in ["chosen", "rejected"]:
            sequence = item[key]
            padded = sequence + [pad_token_id] * (max_length_common - len(sequence))
            mask = torch.ones(len(padded), dtype=torch.bool)
            mask[len(sequence) :] = False

            if mask_prompt_tokens:
                mask[: prompt.shape[0] + 2] = False

            batch_data[key].append(torch.tensor(padded, dtype=torch.long))
            batch_data[f"{key}_mask"].append(mask)

    for key in ["chosen", "rejected", "chosen_mask", "rejected_mask"]:
        tensor_stack = torch.stack(batch_data[key])
        if allowed_max_length is not None:
            tensor_stack = tensor_stack[:, :allowed_max_length]
        batch_data[key] = tensor_stack.to(device)
    batch_data["indices"] = torch.tensor(batch_data["indices"], dtype=torch.long)

    return batch_data


def init_data_loaders(data, tokenizer, batch_size, collate_fn, seed=DEFAULT_SEED):
    # Split data into train_data, test_data, val_data
    train_portion = int(len(data) * 0.85)  # 85% for training
    test_portion = int(len(data) * 0.1)  # 10% for testing
    val_portion = (
        len(data) - train_portion - test_portion
    )  # Remaining 5% for validation

    ### START YOUR CODE ###
    train_data = data[:train_portion]
    test_data = data[train_portion : train_portion + test_portion]
    val_data = data[train_portion + test_portion :]

    train_dataset = PreferenceDataset(train_data, tokenizer)
    test_dataset = PreferenceDataset(test_data, tokenizer)
    val_dataset = PreferenceDataset(val_data, tokenizer)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=collate_fn,
        generator=generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        collate_fn=collate_fn,
    )
    ### END YOUR CODE ###

    assert len(train_data) == train_portion
    assert len(test_data) == test_portion
    assert len(val_data) == val_portion

    return train_loader, test_loader, val_loader


#####################################
# DPO Loss
#####################################


def compute_dpo_loss(
    model_chosen_logprobs,
    model_rejected_logprobs,
    reference_chosen_logprobs,
    reference_rejected_logprobs,
    beta=0.1,
):
    model_logratios = model_chosen_logprobs - model_rejected_logprobs
    reference_logratios = reference_chosen_logprobs - reference_rejected_logprobs
    logits = model_logratios - reference_logratios

    losses = -F.logsigmoid(beta * logits)

    chosen_rewards = (model_chosen_logprobs - reference_chosen_logprobs).detach()
    rejected_rewards = (model_rejected_logprobs - reference_rejected_logprobs).detach()

    return losses.mean(), chosen_rewards.mean(), rejected_rewards.mean()


def compute_logprobs(logits, labels, selection_mask=None):
    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]

    log_probs = F.log_softmax(logits, dim=-1)

    selected_log_probs = torch.gather(
        input=log_probs, dim=-1, index=labels.unsqueeze(-1)
    ).squeeze(-1)

    if selection_mask is not None:
        mask = selection_mask[:, 1:].clone()
        selected_log_probs = selected_log_probs * mask
        token_counts = mask.sum(-1).clamp_min(1)
        avg_log_prob = selected_log_probs.sum(-1) / token_counts
        return avg_log_prob
    else:
        return selected_log_probs.mean(-1)


def compute_dpo_loss_batch(batch, policy_model, reference_model, beta):
    policy_chosen_log_probas = compute_logprobs(
        logits=policy_model(batch["chosen"]),
        labels=batch["chosen"],
        selection_mask=batch["chosen_mask"],
    )
    policy_rejected_log_probas = compute_logprobs(
        logits=policy_model(batch["rejected"]),
        labels=batch["rejected"],
        selection_mask=batch["rejected_mask"],
    )

    with torch.no_grad():
        ref_chosen_log_probas = compute_logprobs(
            logits=reference_model(batch["chosen"]),
            labels=batch["chosen"],
            selection_mask=batch["chosen_mask"],
        )
        ref_rejected_log_probas = compute_logprobs(
            logits=reference_model(batch["rejected"]),
            labels=batch["rejected"],
            selection_mask=batch["rejected_mask"],
        )

    loss, chosen_rewards, rejected_rewards = compute_dpo_loss(
        model_chosen_logprobs=policy_chosen_log_probas,
        model_rejected_logprobs=policy_rejected_log_probas,
        reference_chosen_logprobs=ref_chosen_log_probas,
        reference_rejected_logprobs=ref_rejected_log_probas,
        beta=beta,
    )
    return loss, chosen_rewards, rejected_rewards


def compute_dpo_loss_batch_with_reference_logprobs(
    batch, policy_model, reference_logprobs, beta
):
    policy_chosen_log_probas = compute_logprobs(
        logits=policy_model(batch["chosen"]),
        labels=batch["chosen"],
        selection_mask=batch["chosen_mask"],
    )
    policy_rejected_log_probas = compute_logprobs(
        logits=policy_model(batch["rejected"]),
        labels=batch["rejected"],
        selection_mask=batch["rejected_mask"],
    )

    indices = batch["indices"]
    device = policy_chosen_log_probas.device
    ref_chosen_log_probas = reference_logprobs["chosen"][indices].to(device)
    ref_rejected_log_probas = reference_logprobs["rejected"][indices].to(device)

    loss, chosen_rewards, rejected_rewards = compute_dpo_loss(
        model_chosen_logprobs=policy_chosen_log_probas,
        model_rejected_logprobs=policy_rejected_log_probas,
        reference_chosen_logprobs=ref_chosen_log_probas,
        reference_rejected_logprobs=ref_rejected_log_probas,
        beta=beta,
    )
    return loss, chosen_rewards, rejected_rewards


#####################################
# Training
#####################################


def get_autocast_context(device, use_amp, amp_dtype):
    if not use_amp or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


def evaluate_dpo_loss_loader(
    data_loader,
    policy_model,
    reference_model,
    beta,
    eval_iter,
    device,
    use_amp=False,
    amp_dtype="fp16",
    reference_logprobs=None,
):
    policy_model.eval()
    if reference_model is not None:
        reference_model.eval()

    total_loss = 0.0
    total_chosen_rewards = 0.0
    total_rejected_rewards = 0.0
    num_batches = min(eval_iter, len(data_loader)) if eval_iter else len(data_loader)

    if num_batches == 0:
        return float("nan"), float("nan"), float("nan")

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            if batch_idx >= num_batches:
                break
            with get_autocast_context(device, use_amp, amp_dtype):
                if reference_logprobs is None:
                    loss, chosen_rewards, rejected_rewards = compute_dpo_loss_batch(
                        batch, policy_model, reference_model, beta
                    )
                else:
                    loss, chosen_rewards, rejected_rewards = (
                        compute_dpo_loss_batch_with_reference_logprobs(
                            batch, policy_model, reference_logprobs, beta
                        )
                    )
            total_loss += loss.item()
            total_chosen_rewards += chosen_rewards.item()
            total_rejected_rewards += rejected_rewards.item()

    policy_model.train()
    return (
        total_loss / num_batches,
        total_chosen_rewards / num_batches,
        total_rejected_rewards / num_batches,
    )


def train_model_dpo_simple(
    policy_model,
    reference_model,
    train_loader,
    val_loader,
    optimizer,
    num_epochs,
    beta,
    eval_freq,
    eval_iter,
    tokenizer,
    device,
    grad_accum_steps=1,
    use_amp=False,
    amp_dtype="fp16",
    train_reference_logprobs=None,
    val_reference_logprobs=None,
    checkpoint_path=None,
    checkpoint_freq=0,
):
    tracking = {
        "train_losses": [],
        "train_chosen_rewards": [],
        "train_rejected_rewards": [],
        "train_reward_margins": [],
        "val_losses": [],
        "val_chosen_rewards": [],
        "val_rejected_rewards": [],
        "val_reward_margins": [],
        "tokens_seen": [],
        "optimizer_steps": [],
    }
    tokens_seen, global_step = 0, -1

    if reference_model is not None:
        reference_model.eval()
        for param in reference_model.parameters():
            param.requires_grad = False
    elif train_reference_logprobs is None or val_reference_logprobs is None:
        raise ValueError("A reference model or precomputed reference logprobs are required.")

    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp and device.type == "cuda" and amp_dtype == "fp16"
    )

    for epoch in range(num_epochs):
        policy_model.train()
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(train_loader):
            global_step += 1
            tokens_seen += batch["chosen"].numel() + batch["rejected"].numel()

            with get_autocast_context(device, use_amp, amp_dtype):
                if train_reference_logprobs is None:
                    loss, chosen_rewards, rejected_rewards = compute_dpo_loss_batch(
                        batch, policy_model, reference_model, beta
                    )
                else:
                    loss, chosen_rewards, rejected_rewards = (
                        compute_dpo_loss_batch_with_reference_logprobs(
                            batch, policy_model, train_reference_logprobs, beta
                        )
                    )
                scaled_loss = loss / grad_accum_steps

            scaler.scale(scaled_loss).backward()

            is_accum_boundary = (batch_idx + 1) % grad_accum_steps == 0
            is_last_batch = (batch_idx + 1) == len(train_loader)
            if is_accum_boundary or is_last_batch:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(policy_model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            if global_step % eval_freq == 0 or is_last_batch:
                train_loss, train_chosen, train_rejected = evaluate_dpo_loss_loader(
                    train_loader,
                    policy_model,
                    reference_model,
                    beta,
                    eval_iter,
                    device,
                    use_amp,
                    amp_dtype,
                    train_reference_logprobs,
                )
                val_loss, val_chosen, val_rejected = evaluate_dpo_loss_loader(
                    val_loader,
                    policy_model,
                    reference_model,
                    beta,
                    eval_iter,
                    device,
                    use_amp,
                    amp_dtype,
                    val_reference_logprobs,
                )

                train_margin = train_chosen - train_rejected
                val_margin = val_chosen - val_rejected

                tracking["train_losses"].append(train_loss)
                tracking["train_chosen_rewards"].append(train_chosen)
                tracking["train_rejected_rewards"].append(train_rejected)
                tracking["train_reward_margins"].append(train_margin)
                tracking["val_losses"].append(val_loss)
                tracking["val_chosen_rewards"].append(val_chosen)
                tracking["val_rejected_rewards"].append(val_rejected)
                tracking["val_reward_margins"].append(val_margin)
                tracking["tokens_seen"].append(tokens_seen)
                tracking["optimizer_steps"].append(global_step + 1)

                print(
                    f"Ep {epoch + 1} Step {global_step + 1:04d}: "
                    f"train loss {train_loss:.4f}, val loss {val_loss:.4f}, "
                    f"train margin {train_margin:.4f}, val margin {val_margin:.4f}"
                )
                if checkpoint_path and (
                    checkpoint_freq <= 0
                    or (global_step + 1) % checkpoint_freq == 0
                    or is_last_batch
                ):
                    torch.save(policy_model.state_dict(), checkpoint_path)
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    return tracking


def save_curve(x_values, train_values, val_values, path, ylabel, title):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(x_values, train_values, marker="o", linewidth=1.8, label="Train")
    ax.plot(x_values, val_values, marker="s", linewidth=1.8, label="Validation")
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def build_model_config(model_size):
    base_config = {
        "vocab_size": 50257,
        "context_length": 1024,
        "drop_rate": 0.0,
        "qkv_bias": True,
    }
    model_configs = {
        "124M": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "355M": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    }
    base_config.update(model_configs[model_size])
    return base_config


def load_model_from_checkpoint(model_config, checkpoint_path, device):
    state_dict = torch.load(
        checkpoint_path, map_location=torch.device("cpu"), weights_only=True
    )

    model = GPTModel(model_config)
    model.load_state_dict(state_dict)
    model.to(device)
    del state_dict
    return model


def load_dpo_models(model_config, checkpoint_path, device):
    policy_model = load_model_from_checkpoint(model_config, checkpoint_path, device)
    reference_model = load_model_from_checkpoint(model_config, checkpoint_path, device)

    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad = False

    return policy_model, reference_model


def precompute_reference_logprobs(
    data_loader,
    reference_model,
    device,
    use_amp=False,
    amp_dtype="fp16",
):
    reference_model.eval()
    chosen_logprobs = torch.empty(len(data_loader.dataset), dtype=torch.float32)
    rejected_logprobs = torch.empty(len(data_loader.dataset), dtype=torch.float32)

    with torch.no_grad():
        for batch in data_loader:
            indices = batch["indices"]
            with get_autocast_context(device, use_amp, amp_dtype):
                ref_chosen = compute_logprobs(
                    logits=reference_model(batch["chosen"]),
                    labels=batch["chosen"],
                    selection_mask=batch["chosen_mask"],
                )
                ref_rejected = compute_logprobs(
                    logits=reference_model(batch["rejected"]),
                    labels=batch["rejected"],
                    selection_mask=batch["rejected_mask"],
                )
            chosen_logprobs[indices] = ref_chosen.detach().float().cpu()
            rejected_logprobs[indices] = ref_rejected.detach().float().cpu()

    return {"chosen": chosen_logprobs, "rejected": rejected_logprobs}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        type=str,
        default="original_files/instruction-data-with-preference.json",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="original_files/gpt2-355M-sft-instruction-mask1.pth",
    )
    parser.add_argument("--model_size", type=str, default="355M", choices=["124M", "355M"])
    parser.add_argument("--output_dir", type=str, default="a5_outputs/dpo")
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--eval_freq", type=int, default=40)
    parser.add_argument("--eval_iter", type=int, default=8)
    parser.add_argument("--allowed_max_length", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--amp", type=int, choices=[0, 1], default=1)
    parser.add_argument("--amp_dtype", type=str, choices=["fp16", "bf16"], default="fp16")
    parser.add_argument(
        "--precompute_reference",
        type=int,
        choices=[0, 1],
        default=1,
        help="Precompute frozen reference logprobs to reduce training memory.",
    )
    parser.add_argument("--checkpoint_freq", type=int, default=80)
    return parser.parse_args()


#####################################
# Main
#####################################


if __name__ == "__main__":
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print("Device:", device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load dataset
    with open(args.data, "r", encoding="utf-8") as file:
        data = json.load(file)
    print("Number of entries:", len(data))

    # Tokenizer and data loaders
    tokenizer = tiktoken.get_encoding("gpt2")

    customized_collate_fn = partial(
        custom_collate_fn,
        device=device,
        mask_prompt_tokens=True,
        allowed_max_length=args.allowed_max_length,
    )
    torch.manual_seed(args.seed)

    # Initialize data loaders
    ### START YOUR CODE ###
    train_loader, test_loader, val_loader = init_data_loaders(
        data,
        tokenizer,
        batch_size=args.batch_size,
        collate_fn=customized_collate_fn,
        seed=args.seed,
    )
    ### END YOUR CODE ###
    print(
        "Split sizes:",
        len(train_loader.dataset),
        len(test_loader.dataset),
        len(val_loader.dataset),
    )

    # Configure the model
    BASE_CONFIG = build_model_config(args.model_size)

    # Load policy and reference models
    ### START YOUR CODE ###
    train_reference_logprobs = None
    val_reference_logprobs = None
    if args.precompute_reference:
        reference_model = load_model_from_checkpoint(BASE_CONFIG, args.model_path, device)
        reference_model.eval()
        for param in reference_model.parameters():
            param.requires_grad = False
        print("Precomputing frozen reference logprobs...")
        train_reference_logprobs = precompute_reference_logprobs(
            train_loader,
            reference_model,
            device,
            use_amp=bool(args.amp),
            amp_dtype=args.amp_dtype,
        )
        val_reference_logprobs = precompute_reference_logprobs(
            val_loader,
            reference_model,
            device,
            use_amp=bool(args.amp),
            amp_dtype=args.amp_dtype,
        )
        del reference_model
        reference_model = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
        policy_model = load_model_from_checkpoint(BASE_CONFIG, args.model_path, device)
    else:
        policy_model, reference_model = load_dpo_models(
            BASE_CONFIG, args.model_path, device
        )
    ### END YOUR CODE ###
    print("Pretrained policy/reference state loaded.")

    # Training
    start_time = time.time()
    torch.manual_seed(args.seed)

    optimizer = torch.optim.AdamW(
        policy_model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    num_epochs = args.num_epochs

    ### START YOUR CODE ###
    latest_checkpoint_path = output_dir / "gpt2-medium355M-dpo.latest.pth"
    tracking = train_model_dpo_simple(
        policy_model=policy_model,
        reference_model=reference_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        num_epochs=num_epochs,
        beta=args.beta,
        eval_freq=args.eval_freq,
        eval_iter=args.eval_iter,
        tokenizer=tokenizer,
        device=device,
        grad_accum_steps=args.grad_accum_steps,
        use_amp=bool(args.amp),
        amp_dtype=args.amp_dtype,
        train_reference_logprobs=train_reference_logprobs,
        val_reference_logprobs=val_reference_logprobs,
        checkpoint_path=latest_checkpoint_path,
        checkpoint_freq=args.checkpoint_freq,
    )
    ### END YOUR CODE ###

    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    # Save the policy model
    ### START YOUR CODE ###
    model_save_path = output_dir / "gpt2-medium355M-dpo.pth"
    torch.save(policy_model.state_dict(), model_save_path)
    ### END YOUR CODE ###
    print(f"Saved policy model to {model_save_path}")

    # Plot the loss and reward margin curves
    ### START YOUR CODE HERE ###
    loss_plot_path = output_dir / "dpo_loss_curve.png"
    reward_margin_plot_path = output_dir / "dpo_reward_margin_curve.png"
    x_values = tracking["optimizer_steps"]
    save_curve(
        x_values,
        tracking["train_losses"],
        tracking["val_losses"],
        loss_plot_path,
        ylabel="DPO loss",
        title="DPO Training and Validation Loss",
    )
    save_curve(
        x_values,
        tracking["train_reward_margins"],
        tracking["val_reward_margins"],
        reward_margin_plot_path,
        ylabel="Reward margin",
        title="DPO Reward Margin",
    )
    ### END YOUR CODE HERE ###

    summary = {
        "data": args.data,
        "model_path": args.model_path,
        "model_size": args.model_size,
        "device": str(device),
        "num_entries": len(data),
        "split_sizes": {
            "train": len(train_loader.dataset),
            "test": len(test_loader.dataset),
            "val": len(val_loader.dataset),
        },
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch_size": args.batch_size * args.grad_accum_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "beta": args.beta,
        "eval_freq": args.eval_freq,
        "eval_iter": args.eval_iter,
        "allowed_max_length": args.allowed_max_length,
        "seed": args.seed,
        "amp": bool(args.amp),
        "amp_dtype": args.amp_dtype,
        "precompute_reference": bool(args.precompute_reference),
        "latest_checkpoint_path": str(latest_checkpoint_path),
        "checkpoint_freq": args.checkpoint_freq,
        "execution_time_minutes": execution_time_minutes,
        "model_save_path": str(model_save_path),
        "loss_plot_path": str(loss_plot_path),
        "reward_margin_plot_path": str(reward_margin_plot_path),
        "tracking": tracking,
    }
    summary_path = output_dir / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"Saved training summary to {summary_path}")
