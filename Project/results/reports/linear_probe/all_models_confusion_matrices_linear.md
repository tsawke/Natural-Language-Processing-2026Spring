# All Linear-probe Confusion Matrices

Matrices are row-normalized next-token emotion predictions before post-filter probing.

| Model | Kept | Keep rate | Diagonal mean | Top off-diagonal confusions |
|---|---:|---:|---:|---|
| Qwen2.5-3B | 3415/6600 | 51.7% | 50.4% | disgust->anger 49%; trust->relief 39%; shame->guilt 36% |
| Qwen3-4B-2507 | 3415/6600 | 51.7% | 51.5% | disgust->anger 53%; shame->guilt 41%; surprise->joy 40% |
| Qwen2.5-1.5B | 3240/6600 | 49.1% | 47.6% | disgust->anger 48%; shame->anger 32%; shame->guilt 28% |
| SmolLM2-1.7B | 3183/6600 | 48.2% | 46.8% | disgust->anger 39%; neutral->boredom 26%; surprise->joy 25% |
| OLMo-2-0425-1B | 2901/6600 | 44.0% | 42.2% | disgust->anger 57%; surprise->joy 48%; shame->anger 44% |
| Qwen3-1.7B | 2677/6600 | 40.6% | 40.6% | surprise->joy 54%; shame->guilt 44%; disgust->anger 44% |
| Qwen2.5-0.5B | 2332/6600 | 35.3% | 32.8% | shame->anger 78%; guilt->anger 71%; disgust->anger 65% |
| Qwen3-0.6B | 2122/6600 | 32.2% | 29.9% | shame->anger 61%; disgust->anger 56%; guilt->anger 53% |
| DeepSeek-R1-Distill-Qwen-1.5B | 2002/6600 | 30.3% | 28.6% | disgust->anger 41%; shame->anger 38%; disgust->fear 37% |
| TinyLlama-1.1B | 877/6600 | 13.3% | 12.3% | joy->surprise 77%; pride->surprise 77%; relief->surprise 74% |
| pythia-1b | 654/6600 | 9.9% | 9.2% | guilt->anger 99%; disgust->anger 97%; shame->anger 96% |
| internlm2_5-1_8b-chat | 599/6600 | 9.1% | 8.4% | neutral->joy 98%; boredom->joy 97%; pride->joy 96% |
