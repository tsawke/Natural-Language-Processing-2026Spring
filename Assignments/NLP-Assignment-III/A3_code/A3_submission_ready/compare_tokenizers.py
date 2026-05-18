import argparse
import json
import sys
from pathlib import Path

import tiktoken
from tokenizers import Tokenizer


DEFAULT_TEXTS = [
    "太阳照常升起。",
    "今天天气很好，我们去图书馆学习自然语言处理。",
    "大语言模型需要合适的分词器才能更好地处理中文。",
]


def configure_console_output():
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def safe_json(value):
    return json.dumps(value, ensure_ascii=False)


class ReferenceTokenizerAdapter:
    def __init__(self, tokenizer, name):
        self.tokenizer = tokenizer
        self.name = name

    def encode(self, text):
        encoded = self.tokenizer.encode(text)
        return encoded.ids if hasattr(encoded, "ids") else encoded

    def decode(self, token_ids):
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        return self.tokenizer.decode(token_ids)

    def raw_token_pieces(self, token_ids):
        if hasattr(self.tokenizer, "convert_ids_to_tokens"):
            return self.tokenizer.convert_ids_to_tokens(token_ids)

        if hasattr(self.tokenizer, "decode_single_token_bytes"):
            pieces = []
            for token_id in token_ids:
                token_bytes = self.tokenizer.decode_single_token_bytes(token_id)
                utf8_preview = token_bytes.decode("utf-8", errors="replace")
                pieces.append(f"{utf8_preview} <bytes:{token_bytes.hex(' ')}>")
            return pieces

        return ["<raw-token-unavailable>" for _ in token_ids]


def load_reference_tokenizer():
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        return ReferenceTokenizerAdapter(tokenizer, "HuggingFace GPT-2 (local cache)")
    except Exception:
        tokenizer = tiktoken.get_encoding("gpt2")
        return ReferenceTokenizerAdapter(tokenizer, "tiktoken gpt2")


def decoded_token_pieces(tokenizer, token_ids):
    return [tokenizer.decode([token_id]) for token_id in token_ids]


def trained_raw_token_pieces(tokenizer, token_ids):
    pieces = []
    for token_id in token_ids:
        piece = tokenizer.id_to_token(token_id)
        pieces.append(piece if piece is not None else "<unknown>")
    return pieces


def print_tokenizer_view(title, token_ids, raw_pieces, decoded_pieces):
    print(f"{title} token ids ({len(token_ids)}): {token_ids}")
    print(f"{title} raw pieces: {safe_json(raw_pieces)}")
    print(f"{title} decoded pieces: {safe_json(decoded_pieces)}")


def main():
    configure_console_output()

    parser = argparse.ArgumentParser(
        description="Compare a newly trained Chinese tokenizer against GPT-2 tokenization."
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default="a3_outputs/wikizh_tokenizer_bytelevel_52000.json",
        help="Path to the tokenizer trained from scratch.",
    )
    parser.add_argument(
        "--text",
        nargs="*",
        default=None,
        help="Optional list of texts to compare. Uses built-in Chinese samples by default.",
    )
    args = parser.parse_args()

    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.exists():
        raise FileNotFoundError(f"Tokenizer file not found: {tokenizer_path}")

    tokenizer_from_scratch = Tokenizer.from_file(str(tokenizer_path))
    tokenizer_gpt2_original = load_reference_tokenizer()
    texts = args.text or DEFAULT_TEXTS

    print(f"Loaded trained tokenizer from: {tokenizer_path.resolve()}")
    print(f"Reference tokenizer: {tokenizer_gpt2_original.name}")
    print(
        "Note: GPT-2 is a byte-level English tokenizer. For Chinese, its per-token decode "
        "often shows replacement characters because many tokens are only partial UTF-8 bytes."
    )

    for idx, text in enumerate(texts, start=1):
        tokenids_from_scratch = tokenizer_from_scratch.encode(text).ids
        tokenids_gpt2_original = tokenizer_gpt2_original.encode(text)

        trained_raw = trained_raw_token_pieces(tokenizer_from_scratch, tokenids_from_scratch)
        trained_decoded = decoded_token_pieces(tokenizer_from_scratch, tokenids_from_scratch)

        reference_raw = tokenizer_gpt2_original.raw_token_pieces(tokenids_gpt2_original)
        reference_decoded = decoded_token_pieces(tokenizer_gpt2_original, tokenids_gpt2_original)

        print(f"\n=== Sample {idx} ===")
        print(f"Text: {text}")
        print_tokenizer_view("Trained tokenizer", tokenids_from_scratch, trained_raw, trained_decoded)
        print_tokenizer_view(
            "Reference tokenizer",
            tokenids_gpt2_original,
            reference_raw,
            reference_decoded,
        )


if __name__ == "__main__":
    main()
