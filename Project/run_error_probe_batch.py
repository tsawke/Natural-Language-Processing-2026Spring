import argparse
import json
import subprocess
import sys
from pathlib import Path

from download_optional_models import MODELS


EXTRA_MODELS = [
    {
        "repo_id": "local/OLMo-1B-hf",
        "local_name": "OLMo-1B-hf",
        "batch_size": 4,
    },
]


def parse_args():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run error-centric probing for local models.")
    parser.add_argument("--models_dir", default=str(project_dir / "models"))
    parser.add_argument("--output_dir", default=str(project_dir / "outputs_error_probe"))
    parser.add_argument("--results_dir", default=str(project_dir / "results"))
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--min_class_count", type=int, default=3)
    parser.add_argument("--classifier", choices=["ridge", "logistic"], default="ridge")
    return parser.parse_args()


def model_manifest():
    merged = {item["local_name"]: item for item in EXTRA_MODELS + MODELS}
    return [merged[name] for name in sorted(merged)]


def main():
    args = parse_args()
    project_dir = Path(__file__).resolve().parent
    models_dir = Path(args.models_dir)
    output_dir = Path(args.output_dir)
    results_dir = Path(args.results_dir)

    selected = model_manifest()
    if args.only:
        wanted = set(args.only)
        selected = [item for item in selected if item["local_name"] in wanted]
        missing = wanted - {item["local_name"] for item in selected}
        if missing:
            raise ValueError(f"Unknown model(s): {sorted(missing)}")

    completed = []
    failed = []
    for index, item in enumerate(selected, start=1):
        name = item["local_name"]
        model_path = models_dir / name
        short_name = f"{name.replace('-Instruct', '')}-error"
        result_json = output_dir / short_name / "error_probe_results.json"
        print(f"\n[{index}/{len(selected)}] error-probing {name}", flush=True)

        if not model_path.exists():
            print(f"  missing local model: {model_path}", flush=True)
            failed.append({**item, "status": "missing_model"})
            continue
        if result_json.exists() and not args.force:
            print("  existing error probe found, skipping", flush=True)
            completed.append({**item, "status": "already_present", "model_short_name": short_name})
            continue

        cmd = [
            sys.executable,
            str(project_dir / "run_error_probe_hf.py"),
            "--model_path",
            str(model_path),
            "--model_short_name",
            short_name,
            "--batch_size",
            str(item.get("batch_size", 4)),
            "--max_length",
            str(args.max_length),
            "--min_class_count",
            str(args.min_class_count),
            "--classifier",
            args.classifier,
            "--output_dir",
            str(output_dir),
            "--results_dir",
            str(results_dir),
        ]
        if args.force:
            cmd.append("--force")
        try:
            subprocess.run(cmd, cwd=str(project_dir), check=True)
            completed.append({**item, "status": "evaluated", "model_short_name": short_name})
        except subprocess.CalledProcessError as exc:
            print(f"  failed with exit code {exc.returncode}", flush=True)
            failed.append({**item, "status": "failed", "returncode": exc.returncode, "model_short_name": short_name})

        manifest = {"completed": completed, "failed": failed}
        with open(results_dir / "error_probe_batch_manifest.json", "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=True)

    print(f"\ncompleted: {len(completed)}", flush=True)
    print(f"failed: {len(failed)}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
