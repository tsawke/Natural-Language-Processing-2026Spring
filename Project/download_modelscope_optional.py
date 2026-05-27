import argparse
import json
from pathlib import Path

from modelscope import snapshot_download


MODELSCOPE_MODELS = [
    {
        "model_id": "Qwen/Qwen2.5-3B-Instruct",
        "local_name": "Qwen2.5-3B-Instruct",
    },
    {
        "model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "local_name": "Qwen3-4B-Instruct-2507",
    },
    {
        "model_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "local_name": "DeepSeek-R1-Distill-Qwen-1.5B",
    },
    {
        "model_id": "Shanghai_AI_Laboratory/internlm2_5-1_8b-chat",
        "local_name": "internlm2_5-1_8b-chat",
    },
    {
        "model_id": "OpenBMB/MiniCPM4-0.5B",
        "local_name": "MiniCPM4-0.5B",
    },
]


def parse_args():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Download selected optional models from ModelScope.")
    parser.add_argument("--models_dir", default=str(project_dir / "models"))
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--manifest", default=str(project_dir / "models" / "modelscope_download_manifest.json"))
    return parser.parse_args()


def main():
    args = parse_args()
    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    selected = MODELSCOPE_MODELS
    if args.only:
        wanted = set(args.only)
        selected = [item for item in MODELSCOPE_MODELS if item["local_name"] in wanted or item["model_id"] in wanted]
        missing = wanted - {item["local_name"] for item in selected} - {item["model_id"] for item in selected}
        if missing:
            raise ValueError(f"Unknown ModelScope model(s): {sorted(missing)}")

    completed = []
    failed = []
    for idx, item in enumerate(selected, start=1):
        local_dir = models_dir / item["local_name"]
        print(f"\n[{idx}/{len(selected)}] {item['model_id']} -> {local_dir}", flush=True)
        try:
            snapshot_download(item["model_id"], local_dir=str(local_dir), max_workers=args.max_workers)
            completed.append({**item, "local_path": str(local_dir), "status": "downloaded"})
        except Exception as exc:
            print(f"  failed: {exc}", flush=True)
            failed.append({**item, "local_path": str(local_dir), "status": "failed", "error": repr(exc)})

        manifest_path = Path(args.manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump({"completed": completed, "failed": failed}, f, indent=2, ensure_ascii=True)

    print("\nModelScope download summary", flush=True)
    print(f"  completed: {len(completed)}", flush=True)
    print(f"  failed: {len(failed)}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
