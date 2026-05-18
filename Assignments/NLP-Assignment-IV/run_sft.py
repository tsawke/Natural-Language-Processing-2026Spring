import argparse
import copy
import json
import random
from pathlib import Path

import matplotlib
import torch
import torch.nn.functional as F
from functools import partial
from torch.utils.data import Dataset, DataLoader
from transformers import GPT2TokenizerFast

try:
    import tiktoken
except ImportError:  # pragma: no cover - fallback is handled below
    tiktoken = None

from utils import GPTModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_SEED = 123
DEFAULT_PAD_TOKEN_ID = 50256


def load_tokenizer():
    if tiktoken is not None:
        try:
            tokenizer = tiktoken.get_encoding("gpt2")
            print("Using tokenizer backend: tiktoken:gpt2")
            return tokenizer
        except Exception as exc:
            print(f"Falling back to cached GPT2TokenizerFast: {exc}")

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2", local_files_only=True)
    print("Using tokenizer backend: transformers:gpt2")
    return tokenizer


def encode_text(tokenizer, text):
    if hasattr(tokenizer, "encode"):
        try:
            return tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        except TypeError:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            return encoded.ids if hasattr(encoded, "ids") else encoded

    encoded = tokenizer.encode(text, add_special_tokens=False)
    return encoded.ids if hasattr(encoded, "ids") else encoded


def decode_tokens(tokenizer, token_ids):
    token_ids = list(token_ids)
    if hasattr(tokenizer, "decode"):
        return tokenizer.decode(token_ids)
    return tokenizer.decode(token_ids)


def format_input(entry):
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."

        ### START YOUR CODE ###
        # Format the instruction
        f"\n\n### Instruction:\n{entry['instruction']}"
        ### END YOUR CODE ###
    )

    ### START YOUR CODE ###
    # Format the input
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    ### END YOUR CODE ###

    return instruction_text + input_text


def init_data_loaders(
    data,
    tokenizer,
    batch_size,
    dataset_class,
    collate_fn,
    seed=DEFAULT_SEED,
    shuffle_split=False,
):
    # Split data into train_data, test_data, val_data
    train_portion = int(len(data) * 0.85)  # 85% for training
    test_portion = int(len(data) * 0.1)    # 10% for testing
    val_portion = len(data) - train_portion - test_portion  # Remaining 5% for validation

    ### START YOUR CODE ###
    split_data = list(data)
    if shuffle_split:
        random.Random(seed).shuffle(split_data)

    train_data = split_data[:train_portion]
    test_data = split_data[train_portion:train_portion + test_portion]
    val_data = split_data[train_portion + test_portion:train_portion + test_portion + val_portion]

    train_dataset = dataset_class(train_data, tokenizer)
    test_dataset = dataset_class(test_data, tokenizer)
    val_dataset = dataset_class(val_data, tokenizer)

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        generator=train_generator,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    ### END YOUR CODE ###

    return train_loader, test_loader, val_loader


# InstructionDataset class, without masking the instruction_plus_input positions.
class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # Pre-tokenize texts
        self.encoded_texts = []
        for entry in data:
            ### START YOUR CODE ###
            # Format the instruction and input, by calling `format_input()`
            instruction_plus_input = format_input(entry)

            # Format the response
            response_text = f"\n\n### Response:\n{entry['output']}"

            # Concatenate the above two strings
            full_text = instruction_plus_input + response_text

            # Tokenize the full text, and append to self.encoded_texts
            self.encoded_texts.append(encode_text(tokenizer, full_text))
            ### END YOUR CODE ###

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


# InstructionDatasetMask class, with masking the instruction_plus_input positions.
class InstructionDatasetMask(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data

        # New: Separate list for instruction lengths
        self.instruction_lengths = []
        self.encoded_texts = []

        for entry in data:
            ### START YOUR CODE ###
            # Format the instruction and input, by calling `format_input()`
            instruction_plus_input = format_input(entry)

            # Format the response
            response_text = f"\n\n### Response:\n{entry['output']}"

            # Concatenate the above two strings
            full_text = instruction_plus_input + response_text

            # Tokenize the full text, and append to self.encoded_texts
            encoded_text = encode_text(tokenizer, full_text)
            self.encoded_texts.append(encoded_text)

            # New: collect instruction lengths, and append to self.instruction_lengths
            instruction_length = len(encode_text(tokenizer, instruction_plus_input))
            self.instruction_lengths.append(instruction_length)
            ### END YOUR CODE ###

    def __getitem__(self, index):
        # New: return both instruction lengths and texts separately
        return self.instruction_lengths[index], self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


# Custom collate function without masking
def custom_collate_fn(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
    ):
    # Find the longest sequence in the batch
    batch_max_length = max(len(item)+1 for item in batch)

    # Pad and prepare inputs and targets
    inputs_list, targets_list = [], []

    for item in batch:
        ### START YOUR CODE ###
        # Pad sequence to batch_max_length
        padded = item + [pad_token_id]
        padded = padded + [pad_token_id] * (batch_max_length - len(padded))

        # Truncate the last token for inputs
        # Shift +1 to the right for targets
        inputs = torch.tensor(padded[:-1], dtype=torch.long)
        targets = torch.tensor(padded[1:], dtype=torch.long)

        # Replace all but the first padding tokens in targets with ignore_index
        mask_indices = torch.nonzero(targets == pad_token_id, as_tuple=False).flatten()
        if mask_indices.numel() > 1:
            targets[mask_indices[1:]] = ignore_index
        ### END YOUR CODE ###

        # Optionally truncate to maximum sequence length
        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_list.append(inputs)
        targets_list.append(targets)

    # Convert list of inputs and targets to tensors and transfer to target device
    ### START YOUR CODE ###
    # Hint: call torch.stack()
    inputs_tensor = torch.stack(inputs_list).to(device)
    targets_tensor = torch.stack(targets_list).to(device)
    ### END YOUR CODE ###

    return inputs_tensor, targets_tensor


def custom_collate_fn_mask(
    batch,
    pad_token_id=50256,
    ignore_index=-100,
    allowed_max_length=None,
    device="cpu"
    ):
    ### START YOUR CODE ###
    batch_max_length = max(len(item) + 1 for _, item in batch)
    inputs_list, targets_list = [], []

    for instruction_length, item in batch:
        padded = item + [pad_token_id]
        padded = padded + [pad_token_id] * (batch_max_length - len(padded))

        inputs = torch.tensor(padded[:-1], dtype=torch.long)
        targets = torch.tensor(padded[1:], dtype=torch.long)

        mask_indices = torch.nonzero(targets == pad_token_id, as_tuple=False).flatten()
        if mask_indices.numel() > 1:
            targets[mask_indices[1:]] = ignore_index

        prompt_target_length = max(instruction_length - 1, 0)
        if prompt_target_length > 0:
            targets[:prompt_target_length] = ignore_index

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_list.append(inputs)
        targets_list.append(targets)

    return torch.stack(inputs_list).to(device), torch.stack(targets_list).to(device)
    ### END YOUR CODE ###


# Backwards-compatible alias for older local commands.
custom_collcate_fn_mask = custom_collate_fn_mask


def calc_loss_batch(inputs, targets, model):
    logits = model(inputs)
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
    )


@torch.no_grad()
def evaluate_model(model, data_loader):
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for inputs, targets in data_loader:
        loss = calc_loss_batch(inputs, targets, model)
        total_loss += loss.item()
        total_batches += 1

    return total_loss / max(total_batches, 1)


def train_model(
    model,
    optimizer,
    device,
    n_epochs,
    batch_size,
    train_loader,
    val_loader,
    restore_best_val=False,
):
    ### START YOUR CODE ###
    train_losses = []
    val_losses = []
    tokens_seen = []
    total_tokens_seen = 0
    best_val_loss = float("inf")
    best_state_dict = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }

    for epoch in range(n_epochs):
        model.train()
        running_train_loss = 0.0
        train_batches = 0

        for inputs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = calc_loss_batch(inputs, targets, model)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item()
            train_batches += 1
            total_tokens_seen += (targets != -100).sum().item()

        avg_train_loss = running_train_loss / max(train_batches, 1)
        avg_val_loss = evaluate_model(model, val_loader)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        tokens_seen.append(total_tokens_seen)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

        print(
            f"Epoch {epoch + 1}/{n_epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"tokens_seen={total_tokens_seen}"
        )

    if restore_best_val:
        model.load_state_dict(best_state_dict)
    ### END YOUR CODE ###
    return train_losses, val_losses, tokens_seen, best_val_loss


def generate(model, input_ids, max_new_tokens:int=256):
    ### START YOUR CODE ###
    idx = input_ids.clone()
    context_size = model.pos_emb.weight.shape[0]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -context_size:]
            logits = model(idx_cond)
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            idx = torch.cat((idx, next_token), dim=1)
            if bool((next_token == DEFAULT_PAD_TOKEN_ID).all()):
                break
    ### END YOUR CODE ###
    return idx


def resolve_output_paths(args):
    save_path = Path(args.save_path)
    output_dir = save_path.parent if save_path.parent != Path("") else Path(".")
    output_dir.mkdir(parents=True, exist_ok=True)

    responses_path = Path(args.responses_path) if args.responses_path else output_dir / "responses.json"
    loss_plot_path = Path(args.loss_plot_path) if args.loss_plot_path else output_dir / "loss.png"
    loss_pdf_path = Path(args.loss_pdf_path) if args.loss_pdf_path else output_dir / "loss.pdf"
    training_summary_path = (
        Path(args.training_summary_path)
        if args.training_summary_path
        else output_dir / "training_summary.json"
    )

    responses_path.parent.mkdir(parents=True, exist_ok=True)
    loss_plot_path.parent.mkdir(parents=True, exist_ok=True)
    loss_pdf_path.parent.mkdir(parents=True, exist_ok=True)
    training_summary_path.parent.mkdir(parents=True, exist_ok=True)

    return save_path, responses_path, loss_plot_path, loss_pdf_path, training_summary_path


def save_loss_plot(train_losses, val_losses, tokens_seen, png_path, pdf_path):
    epochs_seen = list(range(1, len(train_losses) + 1))
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(epochs_seen, train_losses, label="Training loss")
    ax1.plot(epochs_seen, val_losses, linestyle="-.", label="Validation loss")
    ax1.set_xlabel("Epochs")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def generate_test_responses(model, tokenizer, test_entries, device, max_new_tokens):
    responses = []
    model.eval()

    for entry in test_entries:
        prompt_text = format_input(entry) + "\n\n### Response:\n"
        prompt_ids = torch.tensor(
            encode_text(tokenizer, prompt_text),
            dtype=torch.long,
            device=device,
        ).unsqueeze(0)

        generated_ids = generate(model, prompt_ids, max_new_tokens=max_new_tokens)
        new_token_ids = generated_ids[0, prompt_ids.shape[1]:].tolist()
        if DEFAULT_PAD_TOKEN_ID in new_token_ids:
            eos_index = new_token_ids.index(DEFAULT_PAD_TOKEN_ID)
            new_token_ids = new_token_ids[:eos_index]

        model_response = decode_tokens(tokenizer, new_token_ids).strip()
        responses.append(
            {
                "instruction": entry["instruction"],
                "input": entry["input"],
                "output": entry["output"],
                "model_response": model_response,
            }
        )

    return responses


def main(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    allowed_max_length = 1024
    tokenizer = load_tokenizer()
    save_path, responses_path, loss_plot_path, loss_pdf_path, training_summary_path = resolve_output_paths(args)

    if args.mask_instructions == 1:
        CustomDataset = InstructionDatasetMask
        customized_collate_fn = partial(custom_collate_fn_mask, allowed_max_length=allowed_max_length, device=device)
    else:
        CustomDataset = InstructionDataset
        customized_collate_fn = partial(custom_collate_fn, allowed_max_length=allowed_max_length, device=device)
    
    # Load the data
    with open(args.data, "r", encoding="utf-8") as file:
        data = json.load(file)
    train_loader, test_loader, val_loader = init_data_loaders(
        data,
        tokenizer,
        args.batch_size,
        CustomDataset,
        customized_collate_fn,
        seed=args.seed,
        shuffle_split=bool(args.shuffle_split),
    )
    print(
        "Data loaded. "
        f"train={len(train_loader.dataset)} | "
        f"test={len(test_loader.dataset)} | "
        f"val={len(val_loader.dataset)}"
    )
    
    # Configure the model
    BASE_CONFIG = {
            "vocab_size": 50257,     # Vocabulary size
            "context_length": 1024,  # Context length
            "drop_rate": 0.0,        # Dropout rate
            "qkv_bias": True         # Query-key-value bias
    }
    model_configs = {
        "124M": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
        "355M": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    }
    BASE_CONFIG.update(model_configs[args.model_config])

    # Load the pretrained model
    ### START YOUR CODE ###
    model = GPTModel(BASE_CONFIG)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.to(device)
    ### END YOUR CODE ###
    print("Pretrained model loaded.")

    # Training hyperparameters
    num_epochs = args.num_epochs
    batch_size = args.batch_size
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # Run SFT 
    ### START YOUR CODE ###
    # Main training loop
    train_losses, val_losses, tokens_seen, best_val_loss = train_model(
        model,
        optimizer,
        device,
        num_epochs,
        batch_size,
        train_loader,
        val_loader,
        restore_best_val=bool(args.restore_best_val),
    )
    ### END YOUR CODE ###

    # Save the model
    ### START YOUR CODE ###
    torch.save(model.state_dict(), save_path)
    ### END YOUR CODE ###
    print(f"Saved model to: {save_path}")

    # Plot the training and validation losses
    ### START YOUR CODE ###
    save_loss_plot(train_losses, val_losses, tokens_seen, loss_plot_path, loss_pdf_path)
    ### END YOUR CODE ###
    print(f"Saved loss plots to: {loss_plot_path} and {loss_pdf_path}")

    summary = {
        "model_config": args.model_config,
        "model_path": args.model_path,
        "data_path": args.data,
        "mask_instructions": args.mask_instructions,
        "device": str(device),
        "num_epochs": num_epochs,
        "batch_size": batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "shuffle_split": args.shuffle_split,
        "train_size": len(train_loader.dataset),
        "test_size": len(test_loader.dataset),
        "val_size": len(val_loader.dataset),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "restore_best_val": args.restore_best_val,
        "save_path": str(save_path),
        "responses_path": str(responses_path),
        "loss_plot_path": str(loss_plot_path),
        "loss_pdf_path": str(loss_pdf_path),
    }
    with open(training_summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"Saved training summary to: {training_summary_path}")

    if args.generate_responses == 1:
        responses = generate_test_responses(
            model,
            tokenizer,
            test_loader.dataset.data,
            device,
            args.max_new_tokens,
        )
        with open(responses_path, "w", encoding="utf-8") as file:
            json.dump(responses, file, indent=2, ensure_ascii=False)
        print(f"Saved {len(responses)} generated responses to: {responses_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="instruction-data.json")
    parser.add_argument("--model_config", type=str, default="355M", choices=["124M", "355M"])
    parser.add_argument("--model_path", type=str, default="gpt2-355M.pth")
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--save_path", type=str, default="a4_outputs/sft_model.pth")
    parser.add_argument("--responses_path", type=str, default="")
    parser.add_argument("--loss_plot_path", type=str, default="")
    parser.add_argument("--loss_pdf_path", type=str, default="")
    parser.add_argument("--training_summary_path", type=str, default="")
    parser.add_argument("--mask_instructions", type=int, choices=[0, 1], default=0)
    parser.add_argument("--generate_responses", "--generate_response", dest="generate_responses", type=int, choices=[0, 1], default=0)
    parser.add_argument("--max_new_tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--shuffle_split", type=int, choices=[0, 1], default=0)
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.1)
    parser.add_argument("--restore_best_val", type=int, choices=[0, 1], default=0)
    args = parser.parse_args()
    main(args)
