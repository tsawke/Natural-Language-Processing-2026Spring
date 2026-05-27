import argparse
import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download


MODELS = [
    {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "local_name": "Qwen2.5-0.5B-Instruct",
        "batch_size": 8,
    },
    {
        "repo_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "local_name": "Qwen2.5-1.5B-Instruct",
        "batch_size": 4,
    },
    {
        "repo_id": "Qwen/Qwen2.5-3B-Instruct",
        "local_name": "Qwen2.5-3B-Instruct",
        "batch_size": 2,
    },
    {
        "repo_id": "allenai/OLMo-2-0425-1B-Instruct",
        "local_name": "OLMo-2-0425-1B-Instruct",
        "batch_size": 4,
    },
    {
        "repo_id": "internlm/internlm2_5-1_8b-chat",
        "local_name": "internlm2_5-1_8b-chat",
        "batch_size": 4,
    },
    {
        "repo_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",
        "local_name": "SmolLM2-1.7B-Instruct",
        "batch_size": 4,
    },
    {
        "repo_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "local_name": "TinyLlama-1.1B-Chat-v1.0",
        "batch_size": 4,
    },
    {
        "repo_id": "EleutherAI/pythia-1b",
        "local_name": "pythia-1b",
        "batch_size": 4,
    },
    {
        "repo_id": "openbmb/MiniCPM4-0.5B",
        "local_name": "MiniCPM4-0.5B",
        "batch_size": 8,
    },
    {
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "local_name": "DeepSeek-R1-Distill-Qwen-1.5B",
        "batch_size": 4,
    },
    {
        "repo_id": "Qwen/Qwen3-4B-Instruct-2507",
        "local_name": "Qwen3-4B-Instruct-2507",
        "batch_size": 1,
    },
]


ALLOW_PATTERNS = [
    "*.json",
    "*.md",
    "*.txt",
    "*.py",
    "*.model",
    "*.tiktoken",
    "*.safetensors",
    "LICENSE*",
    ".gitattributes",
]

METADATA_ALLOW_PATTERNS = [pattern for pattern in ALLOW_PATTERNS if pattern != "*.safetensors"]

IGNORE_PATTERNS = [
    "onnx/*",
    "runs/*",
    "*.onnx",
    "*.gguf",
    "*.h5",
    "*.ot",
    "*.msgpack",
    "*.pth",
    "*.pt",
]


def parse_args():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Download optional HF models into Project/models.")
    parser.add_argument("--models_dir", default=str(project_dir / "models"))
    parser.add_argument("--only", nargs="*", default=None, help="Download only these local_name values.")
    parser.add_argument("--force", action="store_true", help="Re-download even if config and weight files exist.")
    parser.add_argument("--manifest", default=str(project_dir / "models" / "optional_models_manifest.json"))
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("HF_ENDPOINT"),
        help="Optional Hugging Face-compatible endpoint, e.g. https://hf-mirror.com.",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN"),
        help="Optional Hugging Face access token. Can also be set via HF_TOKEN.",
    )
    parser.add_argument("--max_workers", type=int, default=8)
    parser.add_argument("--metadata_only", action="store_true", help="Download configs/tokenizers only, not weights.")
    return parser.parse_args()


def has_model_files(path):
    return (path / "config.json").exists() and any(path.glob("*.safetensors"))


def main():
    args = parse_args()
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    selected = MODELS
    if args.only:
        wanted = set(args.only)
        selected = [item for item in MODELS if item["local_name"] in wanted or item["repo_id"] in wanted]
        missing = wanted - {item["local_name"] for item in selected} - {item["repo_id"] for item in selected}
        if missing:
            raise ValueError(f"Unknown model(s): {sorted(missing)}")

    completed = []
    failed = []
    for index, item in enumerate(selected, start=1):
        target_dir = models_dir / item["local_name"]
        print(f"\n[{index}/{len(selected)}] {item['repo_id']} -> {target_dir}", flush=True)
        if has_model_files(target_dir) and not args.force:
            print("  already present, skipping download", flush=True)
            completed.append({**item, "local_path": str(target_dir), "status": "already_present"})
            continue

        try:
            snapshot_download(
                repo_id=item["repo_id"],
                local_dir=str(target_dir),
                allow_patterns=METADATA_ALLOW_PATTERNS if args.metadata_only else ALLOW_PATTERNS,
                ignore_patterns=IGNORE_PATTERNS,
                resume_download=True,
                endpoint=args.endpoint,
                token=args.token,
                max_workers=args.max_workers,
            )
            completed.append({**item, "local_path": str(target_dir), "status": "downloaded"})
        except Exception as exc:
            print(f"  failed: {exc}", flush=True)
            failed.append({**item, "local_path": str(target_dir), "status": "failed", "error": repr(exc)})

        manifest_path = Path(args.manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({"completed": completed, "failed": failed}, f, indent=2, ensure_ascii=True)

    print("\nDownload summary", flush=True)
    print(f"  completed: {len(completed)}", flush=True)
    print(f"  failed: {len(failed)}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
