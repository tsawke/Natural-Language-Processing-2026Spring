# All Full-pipeline Confusion Matrices

Matrices are row-normalized next-token emotion predictions before post-filter probing.

| Model | Kept | Keep rate | Diagonal mean | Top off-diagonal confusions |
|---|---:|---:|---:|---|
| OLMo-2-0425-1B-full | 2901/6600 | 44.0% | 42.2% | disgust->anger 57%; surprise->joy 48%; shame->anger 44% |
| Qwen2.5-0.5B-full | 2332/6600 | 35.3% | 32.8% | shame->anger 78%; guilt->anger 71%; disgust->anger 65% |
