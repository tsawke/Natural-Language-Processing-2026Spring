CS310 NLP Assignment 4 submission manifest

Required files included:
- run_sft.py: complete SFT training/generation script.
- A4_report.pdf: report with the successful loss curve and judge outputs.
- responses.json: masking-condition responses, also duplicated as a4_outputs/mask/responses_mask.json.
- a4_outputs/mask/responses_mask.json: 110 test responses for masking.
- a4_outputs/nonmask/responses_nonmask.json: 110 test responses for non-masking.

Supplementary files included:
- utils.py: model implementation imported by run_sft.py.
- ollama_evaluate_v2.py and caddy-cert.pem: local/remote judge evaluation support.
- loss plots, judge outputs, and training summaries for both masking and non-masking runs.

Evaluation summary:
- Masking condition: 110/110, average score 2.52.
- Non-masking condition: 110/110, average score 2.40.

Large checkpoint files (*.pth) are not included in the zip because the assignment submit list asks for
the training script, generated responses, and PDF report. The trained checkpoints remain locally under
a4_outputs/mask and a4_outputs/nonmask.
