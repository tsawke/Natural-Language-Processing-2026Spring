# Results Layout

Raw per-model outputs are intentionally kept in this folder:

- `*_linear_probe_results.csv/json/pt`
- `*_filtered_train_data.csv`
- `*_error_probe_results.csv/json`
- `*_full_pipeline_summary.json`

Organized subfolders:

- `logs/`: run logs and failure/debug logs.
- `smoke/error_probe/`: small smoke-test outputs for error-centric probing.
- `smoke/full_pipeline/`: small smoke-test outputs for the full pipeline.
- `reports/linear_probe/`: aggregate linear-probe figures and reports.
- `reports/error_probe/`: aggregate error-probe figures and analysis reports.
- `reports/full_pipeline/`: aggregate full-pipeline figures and reports.
- `reports/*/per_model/`: per-model figures or short per-model analysis files.
- `manifests/`: run manifests and model/download status files.

This structure keeps existing scripts easy to rerun while separating final
presentation artifacts from temporary/debug artifacts.
