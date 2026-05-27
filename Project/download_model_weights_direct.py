import argparse
import os
import time
from pathlib import Path
from urllib.parse import quote

import requests
from huggingface_hub import HfApi

from download_optional_models import MODELS


def parse_args():
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Directly download safetensors weights with resume support.")
    parser.add_argument("--models_dir", default=str(project_dir / "models"))
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT") or "https://huggingface.co")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN"))
    parser.add_argument("--revision", default="main")
    parser.add_argument("--chunk_mb", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=120)
    return parser.parse_args()


def pick_models(names):
    if not names:
        return MODELS
    wanted = set(names)
    picked = [item for item in MODELS if item["local_name"] in wanted or item["repo_id"] in wanted]
    missing = wanted - {item["local_name"] for item in picked} - {item["repo_id"] for item in picked}
    if missing:
        raise ValueError(f"Unknown model(s): {sorted(missing)}")
    return picked


def resolve_url(endpoint, repo_id, revision, filename):
    endpoint = endpoint.rstrip("/")
    encoded_filename = "/".join(quote(part) for part in filename.split("/"))
    return f"{endpoint}/{repo_id}/resolve/{revision}/{encoded_filename}"


def remote_size(url, headers, timeout):
    response = requests.head(url, headers=headers, allow_redirects=True, timeout=timeout)
    response.raise_for_status()
    length = response.headers.get("content-length")
    return int(length) if length is not None else None


def download_file(url, target_path, token=None, chunk_size=8 * 1024 * 1024, timeout=120):
    target_path.parent.mkdir(parents=True, exist_ok=True)
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    expected_size = remote_size(url, headers, timeout)
    current_size = target_path.stat().st_size if target_path.exists() else 0
    if expected_size is not None and current_size == expected_size:
        print(f"    exists: {target_path.name} ({expected_size / 1024 ** 3:.2f} GiB)", flush=True)
        return

    if current_size > 0:
        headers["Range"] = f"bytes={current_size}-"
        mode = "ab"
        print(f"    resume: {target_path.name} from {current_size / 1024 ** 3:.2f} GiB", flush=True)
    else:
        mode = "wb"
        print(f"    download: {target_path.name}", flush=True)

    with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=timeout) as response:
        if response.status_code == 416:
            return
        response.raise_for_status()
        if current_size > 0 and response.status_code == 200:
            print("    server ignored Range; restarting this file", flush=True)
            mode = "wb"
            current_size = 0
        downloaded = current_size
        start = time.time()
        last_report = start
        with open(target_path, mode + ("" if "b" in mode else "b")) as f:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                f.write(chunk)
                downloaded += len(chunk)
                now = time.time()
                if now - last_report >= 10:
                    rate = (downloaded - current_size) / max(now - start, 1) / 1024 ** 2
                    total = f" / {expected_size / 1024 ** 3:.2f} GiB" if expected_size else ""
                    print(f"      {downloaded / 1024 ** 3:.2f} GiB{total}, {rate:.2f} MiB/s", flush=True)
                    last_report = now

    final_size = target_path.stat().st_size
    if expected_size is not None and final_size != expected_size:
        raise RuntimeError(f"Size mismatch for {target_path}: {final_size} != {expected_size}")


def main():
    args = parse_args()
    models_dir = Path(args.models_dir)
    api = HfApi(endpoint=args.endpoint, token=args.token)

    for item in pick_models(args.only):
        repo_id = item["repo_id"]
        local_name = item["local_name"]
        local_dir = models_dir / local_name
        print(f"\n{repo_id} -> {local_dir}", flush=True)
        files = api.list_repo_files(repo_id, revision=args.revision)
        weight_files = [
            filename
            for filename in files
            if filename.endswith(".safetensors") and not filename.startswith("onnx/")
        ]
        if not weight_files:
            print("  no safetensors files found", flush=True)
            continue
        for filename in weight_files:
            url = resolve_url(args.endpoint, repo_id, args.revision, filename)
            target_path = local_dir / filename
            download_file(
                url,
                target_path,
                token=args.token,
                chunk_size=args.chunk_mb * 1024 * 1024,
                timeout=args.timeout,
            )


if __name__ == "__main__":
    main()
