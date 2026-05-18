import argparse
import json
import os
from pathlib import Path
from threading import Event, Thread
import time

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from utils import EOT_TOKEN, collect_text_files, encode_text, read_text_file


def format_bytes(num_bytes):
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024.0 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def build_tokenizer(pre_tokenizer_name):
    tokenizer = Tokenizer(models.BPE(unk_token="<|endoftext|>"))
    if pre_tokenizer_name == "Whitespace":
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    elif pre_tokenizer_name == "ByteLevel":
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
    else:
        raise ValueError(f"Unsupported pre-tokenizer: {pre_tokenizer_name}")
    return tokenizer


def heartbeat(label, stop_event, every_seconds, progress_state=None):
    start_time = time.time()
    while not stop_event.wait(every_seconds):
        elapsed = time.time() - start_time
        if progress_state is None:
            print(
                f"[heartbeat] {label} still running... elapsed={elapsed / 60:.1f} min",
                flush=True,
            )
            continue

        phase = progress_state.get("phase", "unknown")
        fed_files = progress_state.get("fed_files", 0)
        total_files = progress_state.get("total_files", 0)
        fed_bytes = progress_state.get("fed_bytes", 0)
        total_bytes = progress_state.get("total_bytes", 0)
        counted_files = progress_state.get("counted_files", 0)
        counted_tokens = progress_state.get("counted_tokens", 0)
        progress_mode = progress_state.get("progress_mode", "visible")

        parts = [f"[heartbeat] {label}", f"phase={phase}", f"elapsed={elapsed / 60:.1f} min"]
        if progress_mode == "unavailable":
            parts.append("internal_progress=unavailable_in_file_backend")
        elif total_files:
            parts.append(f"files={fed_files}/{total_files}")
        if progress_mode != "unavailable" and total_bytes:
            parts.append(
                f"bytes={format_bytes(fed_bytes)}/{format_bytes(total_bytes)}"
            )
        if phase == "token_counting":
            parts.append(f"counted_files={counted_files}/{total_files}")
            parts.append(f"counted_tokens={counted_tokens:,}")
        print(", ".join(parts), flush=True)


def count_tokens_in_files(tokenizer, file_paths, progress_every=25, progress_state=None):
    total_tokens = 0
    for idx, file_path in enumerate(file_paths, start=1):
        text = read_text_file(file_path)
        token_count = len(encode_text(tokenizer, text))
        total_tokens += token_count
        if progress_state is not None:
            progress_state["phase"] = "token_counting"
            progress_state["counted_files"] = idx
            progress_state["counted_tokens"] = total_tokens
        if idx == 1 or idx == len(file_paths) or idx % progress_every == 0:
            pct = 100.0 * idx / len(file_paths)
            print(
                f"[{idx}/{len(file_paths)}] Counted {token_count:,} tokens in {file_path} "
                f"(running total: {total_tokens:,}, {pct:.1f}% files)",
                flush=True,
            )
    return total_tokens


def split_documents(text):
    marker = f"\n{EOT_TOKEN}\n"
    docs = []
    for part in text.split(marker):
        stripped = part.strip()
        if stripped:
            docs.append(f"{stripped}\n{EOT_TOKEN}\n")
    return docs


def build_sample_corpus(
    file_paths,
    sample_output,
    sample_bytes_per_file,
    progress_every=25,
):
    sample_output = Path(sample_output)
    sample_output.parent.mkdir(parents=True, exist_ok=True)

    total_sample_bytes = 0
    total_sample_docs = 0

    with open(sample_output, "w", encoding="utf-8") as out_file:
        for idx, file_path in enumerate(file_paths, start=1):
            text = read_text_file(file_path)
            docs = split_documents(text)

            current_bytes = 0
            current_docs = 0
            selected = []
            for doc in docs:
                doc_bytes = len(doc.encode("utf-8"))
                if current_docs > 0 and current_bytes + doc_bytes > sample_bytes_per_file:
                    break
                selected.append(doc)
                current_bytes += doc_bytes
                current_docs += 1

            out_file.write("".join(selected))
            total_sample_bytes += current_bytes
            total_sample_docs += current_docs

            if idx == 1 or idx == len(file_paths) or idx % progress_every == 0:
                pct = 100.0 * idx / len(file_paths)
                print(
                    f"[sample {idx}/{len(file_paths)} | {pct:.1f}% files] "
                    f"selected {current_docs} docs / {format_bytes(current_bytes)} from {file_path}",
                    flush=True,
                )

    return {
        "sample_output": str(sample_output.resolve()),
        "sample_bytes_per_file": sample_bytes_per_file,
        "sample_total_bytes": total_sample_bytes,
        "sample_total_docs": total_sample_docs,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train a BPE tokenizer on Chinese text data from scratch."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to the input Chinese text file or directory.",
    )
    parser.add_argument(
        "--vocab_size",
        type=int,
        default=52000,
        help="Vocabulary size.",
    )
    parser.add_argument(
        "--pre_tokenizer",
        type=str,
        choices=["Whitespace", "ByteLevel"],
        default="ByteLevel",
        help="Pre-tokenizer to use.",
    )
    parser.add_argument(
        "--min_freq",
        type=int,
        default=2,
        help="Minimum frequency for a token to be included in the vocabulary.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="a3_outputs/wikizh_tokenizer_bytelevel_52000.json",
        help="Path to save the trained tokenizer.",
    )
    parser.add_argument(
        "--stats_output",
        type=str,
        default="a3_outputs/tokenizer_stats.json",
        help="Path to save tokenizer statistics.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="Maximum number of CPU threads for tokenizer training/counting.",
    )
    parser.add_argument(
        "--progress_every",
        type=int,
        default=25,
        help="Print progress every N files during token counting.",
    )
    parser.add_argument(
        "--feed_progress_every",
        type=int,
        default=50,
        help="Print progress every N files while feeding text into tokenizer training.",
    )
    parser.add_argument(
        "--heartbeat_seconds",
        type=int,
        default=60,
        help="Print heartbeat status every N seconds.",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["files", "iterator"],
        default="files",
        help=(
            "Tokenizer training backend. "
            "'files' is more memory efficient and recommended for full runs; "
            "'iterator' provides file-level progress but can use more memory."
        ),
    )
    parser.add_argument(
        "--sample_bytes_per_file",
        type=int,
        default=None,
        help=(
            "If set, build a representative tokenizer training sample by taking up to this many "
            "bytes of whole documents from each extracted shard, then train on that sample."
        ),
    )
    parser.add_argument(
        "--sample_output",
        type=str,
        default="a3_outputs/tokenizer_training_sample.txt",
        help="Path to save the representative tokenizer training sample.",
    )
    args = parser.parse_args()

    os.environ["RAYON_NUM_THREADS"] = str(args.threads)
    os.environ["TOKENIZERS_PARALLELISM"] = "true"

    file_paths = collect_text_files(args.input)
    total_bytes = sum(Path(file_path).stat().st_size for file_path in file_paths)
    print(f"Training tokenizer on {len(file_paths)} text file(s).", flush=True)
    print(f"Using RAYON_NUM_THREADS={args.threads}", flush=True)
    print(f"Full corpus size: {format_bytes(total_bytes)}", flush=True)
    print(f"Training backend: {args.backend}", flush=True)
    tokenizer = build_tokenizer(args.pre_tokenizer)

    sample_stats = None
    training_paths = file_paths
    if args.sample_bytes_per_file is not None:
        print(
            f"Building representative training sample with up to "
            f"{format_bytes(args.sample_bytes_per_file)} per file "
            f"(keeping whole documents, so a very large single document can exceed the per-file target)...",
            flush=True,
        )
        sample_stats = build_sample_corpus(
            file_paths=file_paths,
            sample_output=args.sample_output,
            sample_bytes_per_file=args.sample_bytes_per_file,
            progress_every=args.feed_progress_every,
        )
        training_paths = [args.sample_output]
        print(
            f"Sample corpus ready: {format_bytes(sample_stats['sample_total_bytes'])}, "
            f"{sample_stats['sample_total_docs']:,} docs -> {sample_stats['sample_output']}",
            flush=True,
        )
    training_total_bytes = sum(Path(file_path).stat().st_size for file_path in training_paths)
    print(
        f"Tokenizer training source: {len(training_paths)} file(s), "
        f"{format_bytes(training_total_bytes)}",
        flush=True,
    )

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=["<|endoftext|>"],
        min_frequency=args.min_freq,
        show_progress=True,
    )
    print("Starting tokenizer training...", flush=True)
    progress_state = {
        "phase": "feeding_files",
        "fed_files": 0,
        "total_files": len(training_paths),
        "fed_bytes": 0,
        "total_bytes": training_total_bytes,
        "counted_files": 0,
        "counted_tokens": 0,
        "progress_mode": "visible",
    }
    stop_event = Event()
    heartbeat_thread = Thread(
        target=heartbeat,
        args=("Tokenizer training", stop_event, args.heartbeat_seconds, progress_state),
        daemon=True,
    )
    heartbeat_thread.start()
    try:
        if args.backend == "iterator":
            def training_iterator():
                for idx, file_path in enumerate(training_paths, start=1):
                    text = read_text_file(file_path)
                    progress_state["phase"] = "feeding_files"
                    progress_state["fed_files"] = idx
                    progress_state["fed_bytes"] += len(text.encode("utf-8"))
                    if idx == 1 or idx == len(training_paths) or idx % args.feed_progress_every == 0:
                        pct_files = 100.0 * idx / len(training_paths)
                        pct_bytes = (
                            100.0 * progress_state["fed_bytes"] / total_bytes if total_bytes else 0.0
                        )
                        print(
                            f"[feed {idx}/{len(training_paths)} | {pct_files:.1f}% files | "
                            f"{pct_bytes:.1f}% bytes] Loading {file_path} into tokenizer trainer",
                            flush=True,
                        )
                    yield text

                progress_state["phase"] = "bpe_merge_phase"
                print(
                    "[feed complete] All files were handed to the tokenizer trainer. "
                    "Now waiting for the internal BPE merge stage to finish.",
                    flush=True,
                )

            tokenizer.train_from_iterator(
                training_iterator(),
                trainer=trainer,
                length=len(training_paths),
            )
        else:
            progress_state["phase"] = "rust_file_backend_training"
            progress_state["fed_files"] = 0
            progress_state["fed_bytes"] = 0
            progress_state["progress_mode"] = "unavailable"
            print(
                "Using file backend for tokenizer training. "
                "This mode usually uses less memory on full corpora, "
                "but cannot expose exact per-file internal progress.",
                flush=True,
            )
            tokenizer.train(training_paths, trainer)
            progress_state["phase"] = "bpe_merge_phase"
            progress_state["progress_mode"] = "unavailable"
    finally:
        stop_event.set()
        heartbeat_thread.join(timeout=1)
    print("Tokenizer training finished.", flush=True)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    print(f"Saved tokenizer to: {output_path.resolve()}", flush=True)

    print("Starting full-corpus token counting...", flush=True)
    progress_state["total_files"] = len(file_paths)
    progress_state["total_bytes"] = total_bytes
    progress_state["progress_mode"] = "visible"
    total_tokens = count_tokens_in_files(
        tokenizer,
        file_paths,
        progress_every=args.progress_every,
        progress_state=progress_state,
    )
    stats = {
        "input_path": str(Path(args.input).resolve()),
        "file_count": len(file_paths),
        "vocab_size": tokenizer.get_vocab_size(),
        "pre_tokenizer": args.pre_tokenizer,
        "min_frequency": args.min_freq,
        "training_backend": args.backend,
        "threads": args.threads,
        "tokenizer_output": str(output_path.resolve()),
        "total_tokens": total_tokens,
    }
    if sample_stats is not None:
        stats["sample_training"] = sample_stats

    stats_path = Path(args.stats_output)
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved tokenizer stats to: {stats_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
