import csv
import math
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from utils import normalize_en_word, tokenize_en_text


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_filtered_sentences(path: str, corpus) -> List[List[str]]:
    sentences: List[List[str]] = []
    with open(path, encoding="utf8") as f:
        for line in f:
            words = [w for w in tokenize_en_text(line) if w in corpus.word2id]
            if words:
                sentences.append(words)
    return sentences


def build_pair_dataset(sentences: List[List[str]], word2id: Dict[str, int], window_size: int) -> Tuple[np.ndarray, np.ndarray]:
    centers, outsides = [], []
    for sent in sentences:
        ids = [word2id[w] for w in sent]
        n = len(ids)
        for i, center_id in enumerate(ids):
            left = max(0, i - window_size)
            right = min(n, i + window_size + 1)
            for j in range(left, right):
                if j == i:
                    continue
                centers.append(center_id)
                outsides.append(ids[j])
    return np.asarray(centers, dtype=np.int64), np.asarray(outsides, dtype=np.int64)


def build_negative_distribution(corpus) -> np.ndarray:
    freq = np.array([corpus.word_frequency[i] for i in range(corpus.vocab_size)], dtype=np.float64)
    prob = freq ** 0.75
    prob /= prob.sum()
    return prob


def sample_negatives(positive_ids: np.ndarray, k: int, prob: np.ndarray, vocab_size: int) -> np.ndarray:
    negatives = np.random.choice(vocab_size, size=(len(positive_ids), k), p=prob)
    mask = negatives == positive_ids[:, None]
    while mask.any():
        negatives[mask] = np.random.choice(vocab_size, size=mask.sum(), p=prob)
        mask = negatives == positive_ids[:, None]
    return negatives


def evaluate_analogies(
    embedding: np.ndarray,
    word2id: Dict[str, int],
    id2word: Dict[int, str],
    csv_path: str,
    topn: int = 5,
):
    with open(csv_path, encoding="utf8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb_norm = embedding / norms

    total = len(rows)
    covered = 0
    correct = 0
    covered_correct = 0
    details = []

    for row in rows:
        raw_w1, raw_w2, raw_w3, raw_w4 = row["Word1"], row["Word2"], row["Word3"], row["Word4"]
        w1 = normalize_en_word(raw_w1)
        w2 = normalize_en_word(raw_w2)
        w3 = normalize_en_word(raw_w3)
        w4 = normalize_en_word(raw_w4)
        subject = row.get("Subject", "")
        if not all(w in word2id for w in [w1, w2, w3, w4]):
            details.append({
                "Word1": raw_w1,
                "Word2": raw_w2,
                "Word3": raw_w3,
                "Word4": raw_w4,
                "NormalizedWord1": w1,
                "NormalizedWord2": w2,
                "NormalizedWord3": w3,
                "NormalizedWord4": w4,
                "Prediction": "",
                "Predictions": [],
                "Covered": False,
                "Correct": False,
                "Subject": subject,
            })
            continue

        covered += 1
        query = emb_norm[word2id[w2]] - emb_norm[word2id[w1]] + emb_norm[word2id[w3]]
        query /= (np.linalg.norm(query) + 1e-12)
        sims = emb_norm @ query
        sims[word2id[w1]] = -np.inf
        sims[word2id[w2]] = -np.inf
        sims[word2id[w3]] = -np.inf
        top_ids = np.argsort(-sims)[:topn]
        predictions = [id2word[int(idx)] for idx in top_ids]
        pred = predictions[0] if predictions else ""
        ok = w4 in predictions

        covered_correct += int(ok)
        correct += int(ok)
        details.append({
            "Word1": raw_w1,
            "Word2": raw_w2,
            "Word3": raw_w3,
            "Word4": raw_w4,
            "NormalizedWord1": w1,
            "NormalizedWord2": w2,
            "NormalizedWord3": w3,
            "NormalizedWord4": w4,
            "Prediction": pred,
            "Predictions": predictions,
            "Covered": True,
            "Correct": bool(ok),
            "Subject": subject,
        })

    return {
        "total": total,
        "covered": covered,
        "correct": correct,
        "coverage": covered / total,
        "overall_accuracy": correct / total,
        "covered_accuracy": covered_correct / covered if covered else 0.0,
        "topn": topn,
        "details": details,
    }


def load_embedding_txt(path: str):
    with open(path, encoding="utf8") as f:
        header = f.readline().strip().split()
        vocab_size, emb_size = int(header[0]), int(header[1])
        id2word = {}
        word2id = {}
        vectors = np.zeros((vocab_size, emb_size), dtype=np.float32)
        for idx, line in enumerate(f):
            parts = line.rstrip().split()
            word = parts[0]
            vec = np.asarray(list(map(float, parts[1:])), dtype=np.float32)
            id2word[idx] = word
            word2id[word] = idx
            vectors[idx] = vec
    return word2id, id2word, vectors
