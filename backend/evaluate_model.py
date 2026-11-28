
import os
import json
import re
from collections import Counter

import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
)

from peft import PeftModel


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_FOLDER = os.path.join(
    BASE_DIR,
    "uploaded_datasets"
)

MODEL_FOLDER = os.path.join(
    BASE_DIR,
    "trained_models",
    "qwen_lora"
)

TEST_DATASET_FILE = os.path.join(
    DATASET_FOLDER,
    "test_dataset.csv"
)

RESULTS_FILE = os.path.join(
    MODEL_FOLDER,
    "evaluation_results.json"
)

TRAINING_INFO_FILE = os.path.join(
    MODEL_FOLDER,
    "training_info.json"
)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
METHOD = "LoRA"

MAX_INPUT_LENGTH = 512
MAX_NEW_TOKENS = 80

# Use GPU when available.
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

MODEL_DTYPE = (
    torch.float16
    if DEVICE.type == "cuda"
    else torch.float32
)


# ==========================================
# HELPER: LOAD TRAINING METADATA
# ==========================================

training_info = {}

if os.path.exists(TRAINING_INFO_FILE):

    try:
        with open(
            TRAINING_INFO_FILE,
            "r",
            encoding="utf-8"
        ) as f:
            training_info = json.load(f)

    except (json.JSONDecodeError, OSError):
        print(
            "Warning: Could not read training_info.json."
        )


# ==========================================
# CHECK REQUIRED FILES
# ==========================================

print("\n================================")
print("LLMForge MODEL EVALUATION")
print("================================")

if not os.path.isfile(TEST_DATASET_FILE):

    raise FileNotFoundError(
        "test_dataset.csv not found.\n"
        "Please train the model first or provide the test dataset."
    )


adapter_config = os.path.join(
    MODEL_FOLDER,
    "adapter_config.json"
)

adapter_safetensors = os.path.join(
    MODEL_FOLDER,
    "adapter_model.safetensors"
)

adapter_bin = os.path.join(
    MODEL_FOLDER,
    "adapter_model.bin"
)

if not os.path.isfile(adapter_config):

    raise FileNotFoundError(
        "LoRA adapter_config.json not found.\n"
        "Please train the model first."
    )

if not (
    os.path.isfile(adapter_safetensors)
    or os.path.isfile(adapter_bin)
):

    raise FileNotFoundError(
        "LoRA adapter weights not found.\n"
        "Expected adapter_model.safetensors or adapter_model.bin."
    )


# ==========================================
# LOAD TEST DATASET
# ==========================================

print("\nLoading test dataset...")

test_df = pd.read_csv(
    TEST_DATASET_FILE
)

required_columns = [
    "instruction",
    "response"
]

for column in required_columns:

    if column not in test_df.columns:

        raise ValueError(
            f"Missing required dataset column: {column}"
        )


test_df = test_df.dropna(
    subset=required_columns
).copy()

# Normalize text values.
for column in required_columns:

    test_df[column] = (
        test_df[column]
        .astype(str)
        .str.strip()
    )

# Remove empty records.
test_df = test_df[
    (test_df["instruction"] != "")
    & (test_df["response"] != "")
].reset_index(drop=True)


if len(test_df) == 0:

    raise ValueError(
        "The test dataset contains no valid records."
    )


total_records = len(test_df)

print(
    f"Test records: {total_records}"
)


# ==========================================
# LOAD TOKENIZER
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    BASE_MODEL
)

if tokenizer.pad_token is None:

    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

print("Tokenizer loaded.")


# ==========================================
# LOAD BASE MODEL
# ==========================================

print("\nLoading base model...")
print(f"Device: {DEVICE}")
print(f"Model dtype: {MODEL_DTYPE}")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=MODEL_DTYPE
)

base_model.to(DEVICE)

print("Base model loaded.")


# ==========================================
# LOAD LORA ADAPTER
# ==========================================

print("\nLoading LoRA adapter...")

model = PeftModel.from_pretrained(
    base_model,
    MODEL_FOLDER
)

model.to(DEVICE)
model.eval()

print("LoRA adapter loaded successfully.")


# ==========================================
# TOKEN F1
# ==========================================

def token_f1(expected, generated):

    expected_tokens = re.findall(
        r"\w+",
        expected.lower()
    )

    generated_tokens = re.findall(
        r"\w+",
        generated.lower()
    )

    if not expected_tokens or not generated_tokens:
        return 0.0

    expected_counts = Counter(
        expected_tokens
    )

    generated_counts = Counter(
        generated_tokens
    )

    common = sum(
        min(expected_counts[token], generated_counts[token])
        for token in expected_counts
    )

    if common == 0:
        return 0.0

    precision = (
        common / len(generated_tokens)
    )

    recall = (
        common / len(expected_tokens)
    )

    if precision + recall == 0:
        return 0.0

    return (
        2 * precision * recall
        / (precision + recall)
    )


# ==========================================
# GENERATE RESPONSE
# ==========================================

def generate_response(question):

    prompt = (
        "### Instruction:\n"
        + str(question)
        + "\n\n"
        "### Response:\n"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_INPUT_LENGTH
    )

    # Move input tensors to the model device.
    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model.generate(

            input_ids=inputs["input_ids"],

            attention_mask=inputs["attention_mask"],

            max_new_tokens=MAX_NEW_TOKENS,

            do_sample=False,

            num_beams=1,

            repetition_penalty=1.15,

            no_repeat_ngram_size=3,

            pad_token_id=tokenizer.pad_token_id,

            eos_token_id=tokenizer.eos_token_id
        )

    input_length = inputs["input_ids"].shape[1]

    generated_tokens = outputs[
        0,
        input_length:
    ]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()

    # ----------------------------------
    # CLEAN RESPONSE
    # ----------------------------------

    if "### Response:" in response:

        response = (
            response
            .split("### Response:", 1)[1]
            .strip()
        )

    if "### Instruction:" in response:

        response = (
            response
            .split("### Instruction:", 1)[0]
            .strip()
        )

    if "###" in response:

        response = (
            response
            .split("###", 1)[0]
            .strip()
        )

    return response


# ==========================================
# EVALUATION
# ==========================================

results = []

exact_matches = 0

token_f1_scores = []

generated_word_counts = []

print("\n================================")
print("STARTING EVALUATION")
print("================================")


for index, row in test_df.iterrows():

    question = row["instruction"]
    expected = row["response"]

    print(
        f"\n[{index + 1}/{total_records}]"
    )

    print("Question:", question)
    print("Expected:", expected)

    generated = generate_response(
        question
    )

    print("Generated:", generated)

    # ----------------------------------
    # EXACT MATCH
    # ----------------------------------

    expected_clean = expected.strip().lower()
    generated_clean = generated.strip().lower()

    exact_match = (
        expected_clean == generated_clean
    )

    if exact_match:
        exact_matches += 1

    # ----------------------------------
    # TOKEN F1
    # ----------------------------------

    f1 = token_f1(
        expected,
        generated
    )

    token_f1_scores.append(f1)

    # ----------------------------------
    # WORD COUNT
    # ----------------------------------

    word_count = len(
        generated.split()
    )

    generated_word_counts.append(
        word_count
    )

    # ----------------------------------
    # SAVE RESULT
    # ----------------------------------

    results.append({

        "instruction": question,

        "expected_response": expected,

        "generated_response": generated,

        "exact_match": exact_match,

        # Stored as a decimal.
        # Example: 0.4130 = 41.30%
        "token_f1": round(f1, 4),

        "generated_words": word_count
    })


# ==========================================
# CALCULATE FINAL METRICS
# ==========================================

if total_records > 0:

    exact_match_accuracy = (
        exact_matches / total_records
    )

else:

    exact_match_accuracy = 0.0


average_token_f1 = (
    sum(token_f1_scores) / len(token_f1_scores)
    if token_f1_scores
    else 0.0
)


average_generated_words = (
    sum(generated_word_counts) / len(generated_word_counts)
    if generated_word_counts
    else 0.0
)


# ==========================================
# DATASET AND TRAINING INFORMATION
# ==========================================

training_records = training_info.get(
    "training_records"
)

dataset_name = training_info.get(
    "dataset_filename",
    os.path.basename(TEST_DATASET_FILE)
)

if training_records is None:

    training_records = "Not recorded"


# ==========================================
# SAVE EVALUATION RESULTS
# ==========================================

evaluation_results = {

    "model": BASE_MODEL,

    "method": METHOD,

    "dataset": dataset_name,

    "total_records": total_records,

    "testing_records": total_records,

    "training_records": training_records,

    "exact_matches": exact_matches,

    # Stored as a decimal.
    # Example: 0.25 = 25%
    "exact_match_accuracy": round(
        exact_match_accuracy,
        4
    ),

    # Stored as a decimal.
    # Example: 0.413 = 41.3%
    "average_token_f1": round(
        average_token_f1,
        4
    ),

    "average_generated_words": round(
        average_generated_words,
        2
    ),

    "results": results
}


os.makedirs(
    MODEL_FOLDER,
    exist_ok=True
)

with open(
    RESULTS_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        evaluation_results,
        f,
        indent=4,
        ensure_ascii=False
    )


# ==========================================
# DISPLAY SUMMARY
# ==========================================

print("\n")
print("================================")
print("EVALUATION COMPLETE")
print("================================")

print(
    f"\nTraining records: {training_records}"
)

print(
    f"Testing records: {total_records}"
)

print(
    f"Exact matches: {exact_matches}"
)

print(
    f"Exact Match Accuracy: "
    f"{exact_match_accuracy * 100:.2f}%"
)

print(
    f"Average Token F1: "
    f"{average_token_f1 * 100:.2f}%"
)

print(
    f"Average generated words: "
    f"{average_generated_words:.2f}"
)

print("\nResults saved to:")
print(RESULTS_FILE)

print("\n================================")
print("READY")
print("================================")
