import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from download_optional_models import MODELS


EXISTING_MODELS = [
    {
        "repo_id": "local/OLMo-1B-hf",
        "local_name": "OLMo-1B-hf",
        "batch_size": 4,
    },
]


def parse_args():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Run linear-probe evaluation for models in Project/models.")
    parser.add_argument("--models_dir", default=str(project_dir / "models"))
    parser.add_argument("--results_dir", default=str(project_dir / "results"))
    parser.add_argument("--emo_dir", default=str(project_dir / "emo-llm"))
    parser.add_argument("--only", nargs="*", default=None, help="Evaluate only these local model directory names.")
    parser.add_argument("--force", action="store_true", help="Re-run even if JSON output already exists.")
    parser.add_argument("--copy_results", action="store_true", default=True)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--drop_rare_filtered_classes", action="store_true")
    return parser.parse_args()


def model_manifest():
    merged = {item["local_name"]: item for item in EXISTING_MODELS + MODELS}
    return [merged[name] for name in sorted(merged)]


def copy_model_results(emo_output_dir, results_dir, model_name):
    results_dir.mkdir(parents=True, exist_ok=True)
    safe = model_name.lower()
    for src_name, suffix in [
        ("linear_probe_accuracy.pdf", "emotion_probe_line.pdf"),
        ("linear_probe_results.csv", "linear_probe_results.csv"),
        ("linear_probe_results.json", "linear_probe_results.json"),
        ("linear_probe_results.pt", "linear_probe_results.pt"),
        ("filtered_train_data.csv", "filtered_train_data.csv"),
    ]:
        src = emo_output_dir / model_name / src_name
        if src.exists():
            shutil.copy2(src, results_dir / f"{safe}_{suffix}")


def main():
    args = parse_args()
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    emo_dir = Path(args.emo_dir)
    outputs_dir = emo_dir / "outputs_hf"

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
        model_name = item["local_name"]
        model_path = models_dir / model_name
        out_json = outputs_dir / model_name / "linear_probe_results.json"

        print(f"\n[{index}/{len(selected)}] evaluating {model_name}", flush=True)
        if not model_path.exists():
            print(f"  missing local model path: {model_path}", flush=True)
            failed.append({**item, "status": "missing_model"})
            continue

        if out_json.exists() and not args.force:
            print("  existing evaluation found, skipping", flush=True)
            copy_model_results(outputs_dir, results_dir, model_name)
            completed.append({**item, "status": "already_present"})
            continue

        cmd = [
            sys.executable,
            "run_linear_probe_hf.py",
            "--model_path",
            str(model_path),
            "--model_short_name",
            model_name,
            "--batch_size",
            str(item.get("batch_size", 2)),
            "--max_length",
            str(args.max_length),
        ]
        if args.drop_rare_filtered_classes:
            cmd.append("--drop_rare_filtered_classes")
        try:
            subprocess.run(cmd, cwd=str(emo_dir), check=True)
            copy_model_results(outputs_dir, results_dir, model_name)
            completed.append({**item, "status": "evaluated"})
        except subprocess.CalledProcessError as exc:
            failed.append({**item, "status": "failed", "returncode": exc.returncode})
            print(f"  failed with exit code {exc.returncode}", flush=True)

        with open(results_dir / "all_model_eval_manifest.json", "w", encoding="utf-8") as f:
            json.dump({"completed": completed, "failed": failed}, f, indent=2, ensure_ascii=True)

    print("\nEvaluation summary", flush=True)
    print(f"  completed: {len(completed)}", flush=True)
    print(f"  failed: {len(failed)}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
