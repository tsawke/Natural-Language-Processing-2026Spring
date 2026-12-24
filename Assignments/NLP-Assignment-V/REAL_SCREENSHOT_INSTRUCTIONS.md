# Real Evaluation Screenshot Reproduction

The report uses a real terminal screenshot saved as:

```text
report_assets/qwen_eval_result.png
```

The corresponding terminal log is saved as:

```text
a5_outputs/eval_real_terminal/terminal_output.txt
```

To reproduce the screenshot evidence, run the commands below in PowerShell and capture the terminal section that shows the printed leaderboard.

## 1. Rerun the real AlpacaEval/Qwen evaluation

```powershell
Set-Location "D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-V"
New-Item -ItemType Directory -Force ".\a5_outputs\eval_real_terminal" | Out-Null

& "python" -B ".\run_real_qwen_eval.py" 2>&1 |
  Tee-Object -FilePath ".\a5_outputs\eval_real_terminal\terminal_output.txt"
```

The expected printed result is:

```text
                     length_controlled_winrate  win_rate  standard_error  n_total  avg_length
gpt2-medium355M-dpo                      77.87     74.99            1.41      805         123
```

## 2. Save or refresh the screenshot

Save the screenshot to this exact path:

```text
D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-V\report_assets\qwen_eval_result.png
```

Also copy it into the submission folder:

```powershell
Copy-Item ".\report_assets\qwen_eval_result.png" ".\submission\report_assets\qwen_eval_result.png" -Force
```

## 3. Rebuild the report PDF and zip after updating the screenshot

```powershell
& "python" -B .\build_a5_report_pdf.py

Copy-Item ".\A5_report.md" ".\submission\A5_report.md" -Force
Copy-Item ".\A5_report.pdf" ".\submission\A5_report.pdf" -Force
Copy-Item ".\REAL_SCREENSHOT_INSTRUCTIONS.md" ".\submission\REAL_SCREENSHOT_INSTRUCTIONS.md" -Force
Copy-Item ".\report_assets\qwen_eval_result.png" ".\submission\report_assets\qwen_eval_result.png" -Force

Compress-Archive -Path ".\submission\*" -DestinationPath ".\NLP-Assignment-V-REDACTED_submission.zip" -Force
```

After rebuilding, open `A5_report.pdf` and confirm page 4 contains the real terminal screenshot.
