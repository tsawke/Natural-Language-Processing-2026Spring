# Final Deliverables

This directory contains the submission-facing artifacts separated from raw
experiment outputs.

## Layout

- `report/`: final Markdown report, LaTeX source, and compiled PDF.
- `slides/`: Beamer source and compiled PDF for the 5-minute presentation.
- `figures/`: figures used by the report and slides.
  - `paper_style_current_case_probe_heatmaps.*`: current-case analogue of the
    paper's layer-wise probe heatmap for hidden-state probes.
  - `paper_style_current_case_transfer_proxy_heatmaps.*`: probe-transfer
    diagnostic in the visual style of the paper's activation-patching heatmap;
    this is not a causal activation-patching result.

Canonical merged result tables remain in `Project/results/merged`. Raw
per-model CSV/JSON/PT outputs remain under `Project/results` so the existing
analysis scripts can still run without path changes.
