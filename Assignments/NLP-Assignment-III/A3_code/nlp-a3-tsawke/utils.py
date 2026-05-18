# Copyright (c) Sebastian Raschka under Apache License 2.0 (see LICENSE.txt).
# Source for "Build a Large Language Model From Scratch"
#   - https://www.manning.com/books/build-a-large-language-model-from-scratch
# Code: https://github.com/rasbt/LLMs-from-scratch
#
# This file collects the relevant GPT-2 pretraining utilities used in CS310 NLP.

import glob
import math
import random
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from tokenizers import Tokenizer as HFTokenizer
import tiktoken
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, IterableDataset, get_worker_info


EOT_TOKEN = "<|endoftext|>"


def read_text_file(file_path):
    """Read UTF-8 text data from a file."""
    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


def ensure_eot_token(text):
    """Append the special end-of-text token if it is not present at the end."""
    stripped = text.rstrip()
    if not stripped.endswith(EOT_TOKEN):
        if stripped:
            stripped = f"{stripped}\n{EOT_TOKEN}\n"
        else:
            stripped = f"{EOT_TOKEN}\n"
    return stripped


def collect_text_files(data_path):
    """Collect all .txt files from a file path or directory path."""
    path = Path(data_path)
    if path.is_file():
        return [str(path)]
    if path.is_dir():
        pattern = str(path / "**" / "*.txt")
        files = sorted(glob.glob(pattern, recursive=True))
        if not files:
            raise ValueError(f"No .txt files found in directory: {data_path}")
        return files
    raise ValueError(f"Path does not exist or is not a file/directory: {data_path}")


def split_file_paths(file_paths, train_ratio):
    """Split file paths into train and validation sets."""
    if not file_paths:
        raise ValueError("No file paths were provided for splitting.")
    if len(file_paths) == 1:
        return list(file_paths), list(file_paths)

    split_idx = int(len(file_paths) * train_ratio)
    split_idx = min(max(split_idx, 1), len(file_paths) - 1)
    return list(file_paths[:split_idx]), list(file_paths[split_idx:])


def encode_text(tokenizer, text):
    """Encode text with either tiktoken or HuggingFace/tokenizers tokenizers."""
    if hasattr(tokenizer, "encode"):
        try:
            encoded = tokenizer.encode(text, allowed_special={EOT_TOKEN})
            return encoded.ids if hasattr(encoded, "ids") else encoded
        except TypeError:
            encoded = tokenizer.encode(text)
            return encoded.ids if hasattr(encoded, "ids") else encoded

    encoded = tokenizer.encode(text)
    return encoded.ids if hasattr(encoded, "ids") else encoded


def read_data_from_path(data_path, max_files=None):
    """
    Read data from a file or directory into memory.

    This is useful for debugging or small-scale runs. For large directory
    training, prefer the sharded streaming dataset in this module.
    """
    file_paths = collect_text_files(data_path)
    if max_files is not None:
        file_paths = file_paths[:max_files]

    print(f"Reading {len(file_paths)} text file(s) from: {data_path}")
    parts = []
    for idx, file_path in enumerate(file_paths, start=1):
        print(f"  Reading file {idx}/{len(file_paths)}: {file_path}")
        parts.append(ensure_eot_token(read_text_file(file_path)))
    return "\n".join(parts)


class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []

        token_ids = encode_text(tokenizer, ensure_eot_token(txt))
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i : i + max_length]
            target_chunk = token_ids[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk, dtype=torch.long))
            self.target_ids.append(torch.tensor(target_chunk, dtype=torch.long))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


class TextFileShardDataset(IterableDataset):
    """
    Stream GPT training samples from a list of text shards.

    Each shard is loaded on demand, tokenized, and then split into
    next-token windows.
    """

    def __init__(
        self,
        file_paths,
        tokenizer,
        max_length,
        stride,
        shuffle_files=False,
        seed=123,
    ):
        super().__init__()
        self.file_paths = list(file_paths)
        self.max_length = max_length
        self.stride = stride
        self.shuffle_files = shuffle_files
        self.seed = seed
        self.epoch = 0
        self._tokenizer = tokenizer
        self._tokenizer_json = tokenizer.to_str() if hasattr(tokenizer, "to_str") else None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_tokenizer"] = None
        return state

    def _get_tokenizer(self):
        if self._tokenizer is None:
            if self._tokenizer_json is None:
                raise RuntimeError(
                    "Tokenizer could not be restored in a worker process. "
                    "Use num_workers=0 for tokenizers that cannot be serialized."
                )
            self._tokenizer = HFTokenizer.from_str(self._tokenizer_json)
        return self._tokenizer

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        tokenizer = self._get_tokenizer()
        files = list(self.file_paths)
        if self.shuffle_files and len(files) > 1:
            random.Random(self.seed + self.epoch).shuffle(files)

        worker_info = get_worker_info()
        if worker_info is not None:
            files = files[worker_info.id :: worker_info.num_workers]

        for file_path in files:
            text = ensure_eot_token(read_text_file(file_path))
            token_ids = encode_text(tokenizer, text)
            for i in range(0, len(token_ids) - self.max_length, self.stride):
                input_chunk = token_ids[i : i + self.max_length]
                target_chunk = token_ids[i + 1 : i + self.max_length + 1]
                yield (
                    torch.tensor(input_chunk, dtype=torch.long),
                    torch.tensor(target_chunk, dtype=torch.long),
                )


def create_dataloader_v1(
    txt,
    tokenizer=None,
    batch_size=4,
    max_length=256,
    stride=128,
    shuffle=True,
    drop_last=True,
    num_workers=0,
):
    if tokenizer is None:
        tokenizer = tiktoken.get_encoding("gpt2")

    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
    )


def create_sharded_dataloader(
    file_paths,
    tokenizer,
    batch_size=4,
    max_length=1024,
    stride=1024,
    shuffle_files=False,
    drop_last=True,
    num_workers=0,
    seed=123,
):
    dataset = TextFileShardDataset(
        file_paths=file_paths,
        tokenizer=tokenizer,
        max_length=max_length,
        stride=stride,
        shuffle_files=shuffle_files,
        seed=seed,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        drop_last=drop_last,
        num_workers=num_workers,
    )


class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out must be divisible by n_heads"

        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(context_length, context_length), diagonal=1).bool(),
        )

    def forward(self, x):
        b, num_tokens, _ = x.shape

        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)

        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)

        attn_weights = torch.softmax(attn_scores / math.sqrt(keys.shape[-1]), dim=-1)
        attn_weights = self.dropout(attn_weights)
        context_vec = (attn_weights @ values).transpose(1, 2).reshape(b, num_tokens, self.d_out)
        return self.out_proj(context_vec)


class LayerNorm(nn.Module):
    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))))


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(cfg["emb_dim"], 4 * cfg["emb_dim"]),
            GELU(),
            nn.Linear(4 * cfg["emb_dim"], cfg["emb_dim"]),
        )

    def forward(self, x):
        return self.layers(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"],
            d_out=cfg["emb_dim"],
            context_length=cfg["context_length"],
            num_heads=cfg["n_heads"],
            dropout=cfg["drop_rate"],
            qkv_bias=cfg["qkv_bias"],
        )
        self.ff = FeedForward(cfg)
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut

        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        return x + shortcut


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        _, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(tok_embeds + pos_embeds)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)


def calc_loss_batch(input_batch, target_batch, model, device):
    """Calculate the cross-entropy loss of a given batch."""
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(input_batch)
    return torch.nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())


def calc_loss_loader(data_loader, model, device, num_batches=None):
    """Calculate the mean loss over a loader or a limited number of batches."""
    total_loss = 0.0
    batches_seen = 0

    for input_batch, target_batch in data_loader:
        loss = calc_loss_batch(input_batch, target_batch, model, device)
        total_loss += loss.item()
        batches_seen += 1
        if num_batches is not None and batches_seen >= num_batches:
            break

    if batches_seen == 0:
        return float("nan")
    return total_loss / batches_seen


def text_to_token_ids(text, tokenizer):
    encoded = encode_text(tokenizer, text)
    return torch.tensor(encoded, dtype=torch.long).unsqueeze(0)


def token_ids_to_text(token_ids, tokenizer):
    flat = token_ids.squeeze(0).tolist()
    return tokenizer.decode(flat)


def generate_text_simple(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        idx_next = torch.argmax(logits, dim=-1, keepdim=True)
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


def generate_and_print_sample(model, tokenizer, device, start_context):
    model.eval()
    context_size = model.pos_emb.weight.shape[0]
    encoded = text_to_token_ids(start_context, tokenizer).to(device)
    with torch.no_grad():
        token_ids = generate_text_simple(
            model=model,
            idx=encoded,
            max_new_tokens=50,
            context_size=context_size,
        )
    print(token_ids_to_text(token_ids, tokenizer).replace("\n", " "))
    model.train()


def evaluate_model(model, train_loader, val_loader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=eval_iter)
        val_loss = calc_loss_loader(val_loader, model, device, num_batches=eval_iter)
    model.train()
    return train_loss, val_loss


def plot_losses(epochs_seen, tokens_seen, train_losses, val_losses, output_path="loss.pdf"):
    fig, ax1 = plt.subplots(figsize=(6, 4))

    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path)
    plt.close(fig)
