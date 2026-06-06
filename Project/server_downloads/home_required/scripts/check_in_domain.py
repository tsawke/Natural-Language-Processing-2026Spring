"""Quick in-domain match stats for a local model."""
import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cache_env

cache_env.setup_download_dirs()

from local_model import load_local_model
from prompt_manager import build_prompt
from utils import TextDataset, emotion_to_token_ids, get_emotion_logits

EMOTIONS = [
    "anger", "boredom", "disgust", "fear", "guilt", "joy", "neutral",
    "pride", "relief", "sadness", "shame", "surprise", "trust",
]
emotion_to_id = {e: i for i, e in enumerate(EMOTIONS)}
id_to_emotion = {v: k for k, v in emotion_to_id.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--max_samples", type=int, default=200)
    args = parser.parse_args()

    df = pd.read_csv("data/enVent_gen_Data.csv", encoding="ISO-8859-1")
    df["emotion"] = df["emotion"].replace("no-emotion", "neutral")
    df = df.sample(n=min(args.max_samples, len(df)), random_state=42).reset_index(drop=True)
    df["emotion_id"] = df["emotion"].map(emotion_to_id).astype(int)
    df["input_text"] = df["hidden_emo_text"].apply(build_prompt(shots=[], prompt_index=0))

    labels = torch.from_numpy(df[["emotion_id"]].to_numpy())
    dl = DataLoader(TextDataset(df["input_text"].tolist(), labels), batch_size=1, shuffle=False)

    model, tokenizer, _ = load_local_model(args.model_path, device_map="cpu")
    ids = emotion_to_token_ids(EMOTIONS, tokenizer)
    probs = get_emotion_logits(dl, tokenizer, model, ids_to_pick=ids)
    pred = [id_to_emotion[i.item()] for i in probs.argmax(dim=1)]

    n = len(df)
    match = sum(p == g for p, g in zip(pred, df["emotion"]))
    print(f"Model: {args.model_path}")
    print(f"GT classes in sample: {df['emotion'].nunique()}")
    print(f"Match: {match}/{n} ({100 * match / n:.1f}%)")
    print(f"Filtered out: {n - match}/{n} ({100 * (n - match) / n:.1f}%)")
    print(f"Predicted distribution: {dict(Counter(pred))}")
    kept = df[[p == g for p, g in zip(pred, df["emotion"])]]
    if len(kept):
        print(f"Kept ({len(kept)}): {kept['emotion'].value_counts().to_dict()}")
    else:
        print("Kept: 0 samples")


if __name__ == "__main__":
    main()
