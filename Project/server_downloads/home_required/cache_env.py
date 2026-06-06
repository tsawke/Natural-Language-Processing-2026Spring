"""Configure Hugging Face / PyTorch download caches before any hub imports."""
import os
from pathlib import Path
from typing import Optional, Union

_CONFIGURED_FLAG = "_EMO_LLM_CACHE_CONFIGURED"


def setup_download_dirs(cache_root: Optional[Union[str, Path]] = None) -> Path:
    """Point model/dataset downloads to D: (or CACHE_ROOT from .env)."""
    if os.environ.get(_CONFIGURED_FLAG):
        return Path(os.environ["HF_HUB_CACHE"]).parent.parent

    from dotenv import load_dotenv

    load_dotenv()

    root = Path(cache_root or os.getenv("CACHE_ROOT", r"D:\emo-llm-cache"))
    hf_home = root / "huggingface"
    hub_cache = hf_home / "hub"
    torch_home = root / "torch"
    datasets_cache = root / "datasets"

    for path in (hf_home, hub_cache, torch_home, datasets_cache):
        path.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HF_HUB_CACHE", str(hub_cache))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(hub_cache))
    os.environ.setdefault("TORCH_HOME", str(torch_home))
    os.environ.setdefault("HF_DATASETS_CACHE", str(datasets_cache))
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    os.environ[_CONFIGURED_FLAG] = "1"
    return root
