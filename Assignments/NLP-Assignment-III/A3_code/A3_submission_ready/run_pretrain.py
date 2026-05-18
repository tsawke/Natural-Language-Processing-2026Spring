# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch

"""
Script for pretraining a GPT-2 124M parameter model on Chinese Wikipedia text.

The script supports:
- in-memory loading for small/debug runs
- streaming shard-based loading for large directory training
- periodic evaluation and checkpointing
- target-token based stopping
"""

import argparse
import json
import math
import time
from pathlib import Path

from tokenizers import Tokenizer
import torch

from utils import (
    GPTModel,
    calc_loss_batch,
    create_dataloader_v1,
    create_sharded_dataloader,
    ensure_eot_token,
    evaluate_model,
    plot_losses,
    read_data_from_path,
    split_file_paths,
    collect_text_files,
)


def create_dataloaders(
    data_path,
    tokenizer,
    train_ratio,
    batch_size,
    max_length,
    stride,
    num_workers=0,
    max_files=None,
    seed=123,
):
    """
    Create training and validation dataloaders.

    Directory inputs use streaming shard-based loading.
    File inputs use the in-memory dataset for convenience.
    """
    path = Path(data_path)
    if path.is_dir():
        file_paths = collect_text_files(str(path))
        if max_files is not None:
            file_paths = file_paths[:max_files]
        train_files, val_files = split_file_paths(file_paths, train_ratio)
        train_loader = create_sharded_dataloader(
            train_files,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_length=max_length,
            stride=stride,
            shuffle_files=True,
            drop_last=True,
            num_workers=num_workers,
            seed=seed,
        )
        val_loader = create_sharded_dataloader(
            val_files,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_length=max_length,
            stride=stride,
            shuffle_files=False,
            drop_last=False,
            num_workers=num_workers,
            seed=seed,
        )
        return train_loader, val_loader, {
            "data_mode": "streaming",
            "total_files": len(file_paths),
            "train_files": len(train_files),
            "val_files": len(val_files),
        }

    text_data = ensure_eot_token(read_data_from_path(str(path), max_files=max_files))
    split_idx = int(train_ratio * len(text_data))
    split_idx = min(max(split_idx, 1), len(text_data) - 1)
    train_loader = create_dataloader_v1(
        text_data[:split_idx],
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        stride=stride,
        drop_last=True,
        shuffle=True,
        num_workers=num_workers,
    )
    val_loader = create_dataloader_v1(
        text_data[split_idx:],
        tokenizer=tokenizer,
        batch_size=batch_size,
        max_length=max_length,
        stride=stride,
        drop_last=False,
        shuffle=False,
        num_workers=num_workers,
    )
    return train_loader, val_loader, {
        "data_mode": "in_memory",
        "total_characters": len(text_data),
    }


def convert_time(seconds):
    """Convert seconds to hours, minutes, seconds."""
    hours, rem = divmod(int(seconds), 3600)
    minutes, seconds = divmod(rem, 60)
    return hours, minutes, seconds


def save_checkpoint(
    checkpoint_path,
    model,
    optimizer,
    epoch,
    epoch_step,
    global_step,
    tokens_seen,
    train_losses,
    val_losses,
    track_tokens_seen,
):
    checkpoint = {
        "epoch": epoch,
        "epoch_step": epoch_step,
        "global_step": global_step,
        "tokens_seen": tokens_seen,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "track_tokens_seen": track_tokens_seen,
    }
    torch.save(checkpoint, checkpoint_path)


def optimizer_to_device(optimizer, device):
    """Move optimizer state tensors onto the selected device."""
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def load_checkpoint(checkpoint_path, model, optimizer, device):
    """Restore model/optimizer state from a checkpoint file."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    optimizer_to_device(optimizer, device)
    return checkpoint


def print_data_info(
    data_info,
    tokenizer,
    model,
    target_tokens,
    target_val_loss,
    full_epochs_only,
    max_steps,
):
    print("\nData / training setup", flush=True)
    print(f"  data_mode: {data_info['data_mode']}", flush=True)
    if data_info["data_mode"] == "streaming":
        print(f"  total_files: {data_info['total_files']}", flush=True)
        print(f"  train_files: {data_info['train_files']}", flush=True)
        print(f"  val_files: {data_info['val_files']}", flush=True)
        print("  total_batches_per_epoch: streaming / computed during iteration", flush=True)
    else:
        print(f"  total_characters: {data_info['total_characters']:,}", flush=True)
        print("  total_batches_per_epoch: in-memory loader", flush=True)
    print(f"  vocab_size: {tokenizer.get_vocab_size():,}", flush=True)
    print(f"  context_length: {model.pos_emb.weight.shape[0]}", flush=True)
    print(f"  target_tokens: {target_tokens:,}", flush=True)
    if target_val_loss is not None:
        print(f"  target_val_loss: {target_val_loss:.4f}", flush=True)
    print(f"  full_epochs_only: {full_epochs_only}", flush=True)
    if max_steps is not None:
        print(f"  max_steps_override: {max_steps:,}", flush=True)


def train_model_simple(
    model,
    optimizer,
    device,
    n_epochs,
    eval_freq,
    eval_iter,
    output_dir,
    save_ckpt_freq,
    tokenizer,
    data_path,
    batch_size=4,
    train_ratio=0.90,
    target_tokens=100_000_000,
    target_val_loss=None,
    full_epochs_only=False,
    num_workers=0,
    max_files=None,
    max_steps=None,
    log_interval=50,
    seed=123,
    resume_state=None,
):
    """
    Simple training loop for GPT model.
    """
    def should_continue_training(current_epoch, seen_tokens, current_val_loss):
        if current_epoch < n_epochs:
            return True
        if seen_tokens < target_tokens:
            return True
        if target_val_loss is not None:
            if current_val_loss is None or current_val_loss > target_val_loss:
                return True
        return False

    train_losses = list(resume_state.get("train_losses", [])) if resume_state else []
    val_losses = list(resume_state.get("val_losses", [])) if resume_state else []
    track_tokens_seen = list(resume_state.get("track_tokens_seen", [])) if resume_state else []
    tokens_seen = int(resume_state.get("tokens_seen", 0)) if resume_state else 0
    global_step = int(resume_state.get("global_step", 0)) if resume_state else 0
    start_time = time.time()
    latest_train_loss = train_losses[-1] if train_losses else None
    latest_val_loss = val_losses[-1] if val_losses else None
    stop_reason = None
    resume_epoch = 0
    resume_epoch_step = 0

    train_loader, val_loader, data_info = create_dataloaders(
        data_path=data_path,
        tokenizer=tokenizer,
        train_ratio=train_ratio,
        batch_size=batch_size,
        max_length=model.pos_emb.weight.shape[0],
        stride=model.pos_emb.weight.shape[0],
        num_workers=num_workers,
        max_files=max_files,
        seed=seed,
    )
    print_data_info(
        data_info,
        tokenizer,
        model,
        target_tokens,
        target_val_loss,
        full_epochs_only,
        max_steps,
    )

    if resume_state:
        resume_epoch = max(int(resume_state.get("epoch", 1)) - 1, 0)
        stored_epoch_step = resume_state.get("epoch_step")
        if stored_epoch_step is not None:
            resume_epoch_step = int(stored_epoch_step)
        elif resume_epoch == 0:
            resume_epoch_step = global_step
            print(
                "Warning: checkpoint does not contain epoch_step; "
                "inferring it from global_step because the run is still in epoch 1.",
                flush=True,
            )
        else:
            print(
                "Warning: checkpoint does not contain epoch_step for a resumed run beyond epoch 1. "
                "This epoch will restart from its beginning.",
                flush=True,
            )
        print("\nResume setup", flush=True)
        print(f"  checkpoint_path: {resume_state.get('checkpoint_path')}", flush=True)
        print(f"  restored_epoch_1based: {resume_epoch + 1}", flush=True)
        print(f"  restored_epoch_step: {resume_epoch_step:,}", flush=True)
        print(f"  restored_global_step: {global_step:,}", flush=True)
        print(f"  restored_tokens_seen: {tokens_seen:,}", flush=True)

    last_epoch = max(int(resume_state.get("epoch", 0)), 0) if resume_state else 0
    epoch_steps = 0
    try:
        epoch = resume_epoch
        while should_continue_training(epoch, tokens_seen, latest_val_loss):
            if hasattr(train_loader.dataset, "set_epoch"):
                train_loader.dataset.set_epoch(epoch)

            model.train()
            train_iter = iter(train_loader)
            skip_batches = resume_epoch_step if epoch == resume_epoch else 0
            epoch_steps = skip_batches
            epoch_tokens = 0

            if skip_batches > 0:
                print(
                    f"Resuming epoch {epoch + 1}: skipping {skip_batches:,} already-trained batches...",
                    flush=True,
                )
                skipped = 0
                while skipped < skip_batches:
                    try:
                        next(train_iter)
                    except StopIteration:
                        print(
                            f"Reached the end of epoch {epoch + 1} while skipping resumed batches "
                            f"({skipped:,}/{skip_batches:,}).",
                            flush=True,
                        )
                        break
                    skipped += 1
                    if skipped % 2000 == 0 or skipped == skip_batches:
                        print(
                            f"  skipped {skipped:,}/{skip_batches:,} resumed batches",
                            flush=True,
                        )
                epoch_steps = skipped
                resume_epoch_step = 0

            for input_batch, target_batch in train_iter:
                optimizer.zero_grad(set_to_none=True)
                loss = calc_loss_batch(input_batch, target_batch, model, device)
                loss.backward()
                optimizer.step()

                batch_tokens = int(input_batch.numel())
                tokens_seen += batch_tokens
                epoch_tokens += batch_tokens
                global_step += 1
                epoch_steps += 1

                if global_step % log_interval == 0:
                    elapsed = time.time() - start_time
                    gpu_mem = None
                    if torch.cuda.is_available():
                        gpu_mem = torch.cuda.max_memory_allocated() / 1e9
                    progress_msg = (
                        f"Progress Step {global_step:06d}: "
                        f"batch_loss={loss.item():.4f}, tokens_seen={tokens_seen:,}, "
                        f"elapsed={elapsed / 60:.1f} min"
                    )
                    if gpu_mem is not None:
                        progress_msg += f", max_gpu_mem={gpu_mem:.2f} GB"
                    print(progress_msg, flush=True)

                if global_step % eval_freq == 0:
                    train_loss, val_loss = evaluate_model(
                        model, train_loader, val_loader, device, eval_iter
                    )
                    latest_train_loss = train_loss
                    latest_val_loss = val_loss
                    train_losses.append(train_loss)
                    val_losses.append(val_loss)
                    track_tokens_seen.append(tokens_seen)
                    perplexity = math.exp(val_loss) if math.isfinite(val_loss) else float("inf")
                    print(
                        f"Ep {epoch + 1} Step {global_step:06d}: "
                        f"train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, "
                        f"val_ppl={perplexity:.2f}, tokens_seen={tokens_seen:,}"
                    , flush=True)

                    if (
                        not full_epochs_only
                        and
                        tokens_seen >= target_tokens
                        and (
                            target_val_loss is None
                            or val_loss <= target_val_loss
                        )
                    ):
                        stop_reason = (
                            f"Reached target_tokens={target_tokens:,}"
                            if target_val_loss is None
                            else (
                                f"Reached target_tokens={target_tokens:,} and "
                                f"val_loss={val_loss:.4f} <= target_val_loss={target_val_loss:.4f}"
                            )
                        )
                        print(stop_reason, flush=True)
                        break

                if global_step % save_ckpt_freq == 0:
                    ckpt_path = output_dir / f"checkpoint_step_{global_step:06d}.pt"
                    save_checkpoint(
                        ckpt_path,
                        model,
                        optimizer,
                        epoch=epoch + 1,
                        epoch_step=epoch_steps,
                        global_step=global_step,
                        tokens_seen=tokens_seen,
                        train_losses=train_losses,
                        val_losses=val_losses,
                        track_tokens_seen=track_tokens_seen,
                    )
                    print(f"Saved checkpoint to: {ckpt_path}", flush=True)

                if max_steps is not None and global_step >= max_steps:
                    stop_reason = f"Reached max_steps={max_steps:,}"
                    print(f"Reached max_steps={max_steps:,}; stopping early.", flush=True)
                    break

                if (
                    not full_epochs_only
                    and
                    tokens_seen >= target_tokens
                    and epoch + 1 >= n_epochs
                    and target_val_loss is None
                ):
                    stop_reason = f"Reached target_tokens={target_tokens:,}"
                    break

            last_epoch = epoch + 1
            elapsed = time.time() - start_time
            h, m, s = convert_time(elapsed)
            print(
                f"Finished epoch {epoch + 1}: steps={epoch_steps:,}, "
                f"epoch_tokens={epoch_tokens:,}, total_tokens={tokens_seen:,}, "
                f"elapsed={h:02d}:{m:02d}:{s:02d}"
            , flush=True)

            if epoch_steps == 0:
                raise RuntimeError(
                    "No training batches were generated. Check the dataset size, "
                    "context length, and batch size."
                )

            if max_steps is not None and global_step >= max_steps:
                break
            if stop_reason is not None:
                break
            if (
                tokens_seen >= target_tokens
                and epoch + 1 >= n_epochs
                and target_val_loss is None
            ):
                break
            if (
                tokens_seen >= target_tokens
                and epoch + 1 >= n_epochs
                and target_val_loss is not None
                and latest_val_loss is not None
                and latest_val_loss <= target_val_loss
            ):
                stop_reason = (
                    f"Reached target_tokens={target_tokens:,} and "
                    f"latest_val_loss={latest_val_loss:.4f} <= target_val_loss={target_val_loss:.4f}"
                )
                break
            epoch += 1

    except KeyboardInterrupt:
        interrupted_path = output_dir / "checkpoint_interrupted.pt"
        save_checkpoint(
            interrupted_path,
            model,
            optimizer,
            epoch=last_epoch,
            epoch_step=epoch_steps,
            global_step=global_step,
            tokens_seen=tokens_seen,
            train_losses=train_losses,
            val_losses=val_losses,
            track_tokens_seen=track_tokens_seen,
        )
        print(f"Training interrupted. Saved checkpoint to: {interrupted_path}", flush=True)

    if not train_losses:
        train_loss, val_loss = evaluate_model(model, train_loader, val_loader, device, eval_iter)
        latest_train_loss = train_loss
        latest_val_loss = val_loss
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        track_tokens_seen.append(tokens_seen)

    final_checkpoint_path = output_dir / "checkpoint_final.pt"
    save_checkpoint(
        final_checkpoint_path,
        model,
        optimizer,
        epoch=last_epoch,
        epoch_step=epoch_steps,
        global_step=global_step,
        tokens_seen=tokens_seen,
        train_losses=train_losses,
        val_losses=val_losses,
        track_tokens_seen=track_tokens_seen,
    )
    print(f"Saved final checkpoint to: {final_checkpoint_path}", flush=True)

    summary = {
        "epochs_completed": last_epoch,
        "global_step": global_step,
        "tokens_seen": tokens_seen,
        "final_train_loss": train_losses[-1],
        "final_val_loss": val_losses[-1],
        "final_val_perplexity": math.exp(val_losses[-1]) if math.isfinite(val_losses[-1]) else None,
        "target_tokens_reached": tokens_seen >= target_tokens,
        "target_val_loss": target_val_loss,
        "full_epochs_only": full_epochs_only,
        "target_val_loss_reached": (
            latest_val_loss is not None and target_val_loss is not None and latest_val_loss <= target_val_loss
        ),
        "stop_reason": stop_reason,
        "data_info": data_info,
        "checkpoint_path": str(final_checkpoint_path.resolve()),
        "resumed_from": resume_state.get("checkpoint_path") if resume_state else None,
    }
    return train_losses, val_losses, track_tokens_seen, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="GPT Model Training Configuration",
    )

    parser.add_argument(
        "--data_file",
        "--data",
        type=str,
        required=True,
        help="Path to the training data file or directory containing .txt files.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="a3_outputs",
        help="Directory where the model checkpoints and outputs will be saved.",
    )
    parser.add_argument(
        "--n_epochs",
        type=int,
        default=1,
        help="Minimum number of epochs to train.",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        required=True,
        help="Path to the tokenizer JSON file.",
    )
    parser.add_argument(
        "--eval_freq",
        type=int,
        default=500,
        help="Frequency of evaluations during training (in steps).",
    )
    parser.add_argument(
        "--eval_iter",
        type=int,
        default=5,
        help="Number of batches to use during each train/val evaluation.",
    )
    parser.add_argument(
        "--save_ckpt_freq",
        type=int,
        default=5000,
        help="Frequency of saving model checkpoints during training (in steps).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="Learning rate for the optimizer.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Batch size for training.",
    )
    parser.add_argument(
        "--train_ratio",
        type=float,
        default=0.90,
        help="Ratio of data for training (rest for validation).",
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=52000,
        help="Vocabulary size (should match tokenizer).",
    )
    parser.add_argument(
        "--target_tokens",
        type=int,
        default=100_000_000,
        help="Stop once at least this many tokens have been seen after the minimum epochs.",
    )
    parser.add_argument(
        "--target_val_loss",
        type=float,
        default=None,
        help="Optional validation-loss threshold. If set, training continues until both target_tokens and this validation loss threshold are reached.",
    )
    parser.add_argument(
        "--full_epochs_only",
        action="store_true",
        help="Do not stop in the middle of an epoch when token/loss targets are reached; only check stopping conditions between full epochs.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Number of dataloader workers. Use 0 for safest Windows behavior.",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Optional limit on the number of input text shards for smoke tests.",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Optional cap on the number of optimization steps for smoke tests.",
    )
    parser.add_argument(
        "--log_interval",
        type=int,
        default=50,
        help="Print lightweight progress every N optimization steps.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Use a very small model for debugging purposes.",
    )
    parser.add_argument(
        "--allow_cpu",
        action="store_true",
        help="Allow CPU fallback. By default this script expects a CUDA GPU.",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Optional checkpoint path to resume model/optimizer state and training counters from.",
    )

    args = parser.parse_args()

    if args.debug:
        GPT_CONFIG_124M = {
            "vocab_size": args.vocab_size,
            "context_length": 10,
            "emb_dim": 12,
            "n_heads": 2,
            "n_layers": 2,
            "drop_rate": 0.0,
            "qkv_bias": False,
        }
    else:
        GPT_CONFIG_124M = {
            "vocab_size": args.vocab_size,
            "context_length": 1024,
            "emb_dim": 768,
            "n_heads": 12,
            "n_layers": 12,
            "drop_rate": 0.1,
            "qkv_bias": False,
        }

    print(f"Loading tokenizer from: {args.tokenizer}", flush=True)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    actual_vocab_size = tokenizer.get_vocab_size()
    if actual_vocab_size != args.vocab_size:
        print(
            f"Warning: tokenizer vocab size ({actual_vocab_size}) does not match "
            f"--vocab_size ({args.vocab_size}). Using the tokenizer vocab size."
        , flush=True)
        GPT_CONFIG_124M["vocab_size"] = actual_vocab_size

    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError(
            "CUDA is not available, but this script is configured to require GPU training. "
            "If you intentionally want CPU fallback, rerun with --allow_cpu."
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = "cpu"
    cuda_total_memory_gb = None
    print(f"Using device: {device}", flush=True)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device_name = torch.cuda.get_device_name(0)
        cuda_total_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"CUDA device: {device_name}", flush=True)
        print(
            f"CUDA total memory: {cuda_total_memory_gb:.2f} GB",
            flush=True,
        )

    model = GPTModel(GPT_CONFIG_124M).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total model parameters: {total_params:,} ({total_params / 1e6:.2f}M)", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    resume_state = None
    if args.resume_from is not None:
        checkpoint_path = Path(args.resume_from)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {checkpoint_path}")
        print(f"Loading checkpoint from: {checkpoint_path}", flush=True)
        resume_state = load_checkpoint(checkpoint_path, model, optimizer, device)
        resume_state["checkpoint_path"] = str(checkpoint_path.resolve())
        print(
            f"Restored checkpoint with global_step={resume_state.get('global_step', 0):,}, "
            f"tokens_seen={resume_state.get('tokens_seen', 0):,}",
            flush=True,
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Outputs will be saved to: {output_dir.resolve()}", flush=True)
    print("\nStarting training...", flush=True)

    train_losses, val_losses, tokens_seen, training_summary = train_model_simple(
        model=model,
        optimizer=optimizer,
        device=device,
        n_epochs=args.n_epochs,
        eval_freq=args.eval_freq,
        eval_iter=args.eval_iter,
        output_dir=output_dir,
        save_ckpt_freq=args.save_ckpt_freq,
        tokenizer=tokenizer,
        data_path=args.data_file,
        batch_size=args.batch_size,
        train_ratio=args.train_ratio,
        target_tokens=args.target_tokens,
        target_val_loss=args.target_val_loss,
        full_epochs_only=args.full_epochs_only,
        num_workers=args.num_workers,
        max_files=args.max_files,
        max_steps=args.max_steps,
        log_interval=args.log_interval,
        seed=args.seed,
        resume_state=resume_state,
    )

    loss_plot_path = output_dir / "loss.pdf"
    epochs_tensor = torch.linspace(0, max(training_summary["epochs_completed"], 1), len(train_losses))
    plot_losses(epochs_tensor, tokens_seen, train_losses, val_losses, output_path=loss_plot_path)
    print(f"Saved loss curve to: {loss_plot_path}", flush=True)

    final_model_path = output_dir / "model_final.pth"
    torch.save(model.state_dict(), final_model_path)
    print(f"Saved final model weights to: {final_model_path}", flush=True)

    summary = {
        "data_file": str(Path(args.data_file).resolve()),
        "tokenizer_path": str(Path(args.tokenizer).resolve()),
        "output_dir": str(output_dir.resolve()),
        "device": str(device),
        "device_name": device_name,
        "cuda_total_memory_gb": cuda_total_memory_gb,
        "model_config": GPT_CONFIG_124M,
        "total_parameters": total_params,
        "batch_size": args.batch_size,
        "n_epochs_minimum": args.n_epochs,
        "train_ratio": args.train_ratio,
        "learning_rate": args.lr,
        "eval_freq": args.eval_freq,
        "eval_iter": args.eval_iter,
        "save_ckpt_freq": args.save_ckpt_freq,
        "target_tokens": args.target_tokens,
        "target_val_loss": args.target_val_loss,
        "full_epochs_only": args.full_epochs_only,
        "num_workers": args.num_workers,
        "max_files": args.max_files,
        "max_steps": args.max_steps,
        "log_interval": args.log_interval,
        "seed": args.seed,
        "debug": args.debug,
        "resume_from": str(Path(args.resume_from).resolve()) if args.resume_from else None,
        "tokens_seen_history": tokens_seen,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "loss_plot_path": str(loss_plot_path.resolve()),
        "final_model_path": str(final_model_path.resolve()),
        "training_summary": training_summary,
    }

    if torch.cuda.is_available():
        summary["max_gpu_memory_allocated_gb"] = torch.cuda.max_memory_allocated() / 1e9

    summary_path = output_dir / "training_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved training summary to: {summary_path}", flush=True)

    if torch.cuda.is_available():
        print(f"Maximum GPU memory allocated: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
    print("Training completed!", flush=True)
