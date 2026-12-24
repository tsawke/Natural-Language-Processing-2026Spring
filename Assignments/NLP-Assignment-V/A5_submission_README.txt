CS310 NLP Assignment 5 submission

Student: Anonymous
Student ID: REDACTED

Main files:
- run_dpo.py
- generate_dpo_responses.py
- utils.py
- model_outputs.json
- A5_report.md
- A5_report.pdf
- REAL_SCREENSHOT_INSTRUCTIONS.md
- a5_outputs/dpo/training_summary.json
- a5_outputs/dpo/dpo_loss_curve.png
- a5_outputs/dpo/dpo_reward_margin_curve.png
- a5_outputs/eval/leaderboard.csv
- a5_outputs/eval/annotations.json
- a5_outputs/eval_real_terminal/terminal_output.txt
- report_assets/qwen_eval_result.png

Final result:
- AlpacaEval/Qwen win rate against the old accepted baseline reference_outputs.json: 74.99%
- Length-controlled win rate: 77.87%
- Discrete win rate: 75.22%
- Evaluated examples: 805
- Final train/validation DPO loss: 0.5559 / 0.6314
- Final train/validation reward margin: 3.8587 / 1.3008

Screenshot note:
- report_assets/qwen_eval_result.png has been replaced with a real terminal screenshot from the AlpacaEval/Qwen rerun.
- The captured terminal log is stored at a5_outputs/eval_real_terminal/terminal_output.txt.

Large checkpoint:
- The trained DPO checkpoint is stored outside this submission folder at:
  a5_outputs/dpo/gpt2-medium355M-dpo.pth

Reproduction commands:
1. Train DPO:
   python run_dpo.py --output_dir a5_outputs/dpo --num_epochs 1 --batch_size 2 --grad_accum_steps 4 --eval_freq 80 --eval_iter 4 --amp 1 --precompute_reference 1 --checkpoint_freq 80

2. Generate AlpacaEval outputs:
   python generate_dpo_responses.py --input original_files/alpaca_eval.json --output a5_outputs/eval/model_outputs.json --model a5_outputs/dpo/gpt2-medium355M-dpo.pth --generator_name gpt2-medium355M-dpo --max_new_tokens 256

3. Evaluate against the old accepted baseline:
   set OPENAI_CLIENT_CONFIG_PATH=D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-V\openai_configs.yaml
   C:\Users\local-user\.conda\envs\nlp\Scripts\alpaca_eval.exe evaluate --model_outputs D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-V\a5_outputs\eval\model_outputs.json --reference_outputs D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-V\original_files\reference_outputs.json --annotators_config D:\workspace\Natural-Language-Processing-2026Spring\Assignments\NLP-Assignment-V\qwen_judge
