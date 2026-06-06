import os
from pathlib import Path

from alpaca_eval.main import evaluate


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "a5_outputs" / "eval_real_terminal"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["OPENAI_CLIENT_CONFIG_PATH"] = str(ROOT / "openai_configs.yaml")

    evaluate(
        model_outputs=ROOT / "a5_outputs" / "eval" / "model_outputs.json",
        reference_outputs=ROOT / "original_files" / "reference_outputs.json",
        annotators_config=ROOT / "qwen_judge",
        output_path=OUTPUT_DIR,
        precomputed_leaderboard=None,
        is_overwrite_leaderboard=True,
    )


if __name__ == "__main__":
    main()
