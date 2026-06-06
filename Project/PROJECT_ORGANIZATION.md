# Project Directory Organization

This project directory keeps runnable experiment scripts at the project root.
Several scripts infer paths from `Path(__file__)`, so moving them into a
`scripts/` folder would require code changes and could break existing commands.

## Main Folders

- `docs/papers/`: course project PDF and the selected ACL Findings paper.
- `models/`: downloaded local Hugging Face / ModelScope model folders.
- `emo-llm/`: source code from the paper/project repository.
- `outputs_full_hf/`: generated full-pipeline intermediate outputs.
- `outputs_error_probe/`: generated error-probe intermediate outputs.
- `deliverables/`: final submission-facing files separated from raw results:
  report source/PDF, Beamer source/PDF, and presentation figures.
- `results/`: experiment outputs, raw per-model result files, plots, reports,
  logs, smoke tests, and manifests.

## Root Scripts

- `download_*.py`: model download helpers.
- `run_all_model_evals.py`: linear-probe batch evaluation.
- `run_full_pipeline_hf.py`: full-pipeline replication runner.
- `run_error_probe_hf.py`: error-centric probing runner.
- `run_error_probe_batch.py`: batch wrapper for error-centric probing.
- `plot_*.py`: report and visualization generation scripts.

## Notes

- Raw per-model CSV/JSON/PT outputs remain directly under `results/` for
  compatibility with the existing plotting and analysis scripts.
- Generated summaries, logs, smoke-test outputs, and manifests are grouped into
  subfolders under `results/`.
- Per-model presentation artifacts, such as single-model figures and short
  analysis markdown files, are under `results/reports/*/per_model/`.
- Final submission artifacts are under `deliverables/`; `results/merged/`
  remains the canonical merged data source.
