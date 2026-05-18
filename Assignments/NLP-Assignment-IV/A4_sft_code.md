# CS310 Natural Language Processing

## Assignment 4: SFT for LLM

**Total points:** 30

## Goal

Run supervised fine-tuning (SFT) for a GPT-2 model with 355M parameters on a simple instruction-following dataset:

- `instruction-data.json`
- About 1k samples

## Submit

You need to submit:

- The complete training script: `run_sft.py`
- The generated model responses, e.g. `responses.json`
- A PDF report including the results for Requirement 3

## Requirements

### 1. Complete the code for running the SFT task

**Points:** 10

You need to:

- Load the weights of the pretrained GPT-2 model provided in `gpt2-355M.pth`.

    First, instantiate a `GPTModel` object, then call `load_state_dict` together with `torch.load` to load the pretrained weights.

- Reuse the code from the lab, including:

    - `format_input` function
    - `InstructionDataset` class
    - Custom collate function `custom_collate_fn`

- Implement the `init_data_loaders` function, which includes:

    - Dataset creation
    - DataLoader initialization

- Implement the `train_model` function.

    The main training loop should be included in this function. It has a similar structure to `train_model_simple` used in the pretraining assignment, but it takes fewer input arguments.

    It should return:

    - Training loss list
    - Validation loss list

    These two lists will be used for plotting the loss curves.

### 2. Mask out the instruction and input part

**Points:** 10

You need to:

- Implement a new class `InstructionDatasetMask`.

    It should contain a new member:

    - `self.instruction_lengths`

    This member stores the lengths of the concatenated instruction and input strings.

- Mark the tokens that need to be replaced with `ignore_index = -100`.

- Implement a corresponding new function:

    - `custom_collate_fn_mask`

    The major difference from `custom_collate_fn` is that the tokens in the instruction and input parts should be replaced with `-100`.

- Use the prepared argument:

    - `--mask_instructions`

    This argument controls which processing method to execute.

- After all training epochs are done, save the fine-tuned model weights by using:

    - `model.state_dict`
    - `torch.save`

    Example output file:

    - `sft_model.pth`

### 3. Generate responses on the test data and evaluate them using LLM-as-a-judge

**Points:** 10

You need to:

- Implement the `generate` function.

    This function takes:

    - The fine-tuned model
    - The token IDs of the instruction and input

    It should generate a certain number of new tokens.

- No random sampling is needed.

    A simple greedy decoding strategy is enough.

- KV-cache is optional, since efficiency is not the main consideration here.

- You can call the `generate` function at the end of training in the main function.

    Alternatively, you may write a standalone script for convenient use on any fine-tuned model.

- Use the prepared argument:

    - `--generate_response`

    This argument controls whether to generate responses.

- When this option is turned on, save the generated responses into a JSON output file.

- For the generated tokens, use `tokenizer.decode` to convert them back to strings.

- Save the decoded response as a new dictionary item with the key:

    - `model_response`

- The saved JSON output should have the following keys in each entry:

    - `instruction`
    - `input`
    - `output`
    - `model_response`

This is important because the later evaluation script relies on the exact keys.

Since 10% of the data is used as the test split, the output JSON should contain 110 entries.

After the responses on the test set are generated, use the provided `ollama_evaluate_v2.py` script to run the evaluation:

    python ollama_evaluate_v2.py \
        --file_path responses.json \
        --url 10.16.76.75 \
        --port 8080

This script will send the judging task as HTTP requests to an Ollama-served `gpt-oss` 20B model at the above IP address and port number.

If you can set up a `gpt-oss` 20B model via Ollama locally, you can replace the IP and port with:

- IP: `127.0.0.1`
- Port: `11434`

The server is running on a CPU-only desktop, so the evaluation speed will not be very fast.

Expected speed:

- About 2-3 seconds per sample

The time will be significantly longer if there are multiple requests at the same time.

> ⚠ Do not abuse the server, otherwise your IP address will be banned.

The LLM-as-a-judge will return the evaluation results in average scores.

## Report Requirements

In the report, include:

- One plot of training and validation loss curves for a successful run of SFT.
- Two screenshots of running the LLM-as-a-judge evaluation:

    - Non-masking condition
    - Masking condition for instruction and input tokens