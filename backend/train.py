
import os
import json
import time
from pathlib import Path

# ============================================
# ENVIRONMENT SETTINGS
# ============================================

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pandas as pd
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    default_data_collator,
)

from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)


# ============================================
# PYTORCH THREAD SETTINGS
# ============================================

torch.set_num_threads(1)

try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


# ============================================
# PROJECT PATHS
# ============================================

try:
    BASE_DIR = Path(__file__).resolve().parent
except NameError:
    BASE_DIR = Path("/content")

CONFIG_FOLDER = BASE_DIR / "configs"
DATASET_FOLDER = BASE_DIR / "uploaded_datasets"
OUTPUT_FOLDER = BASE_DIR / "trained_models"

CONFIG_FILE = CONFIG_FOLDER / "training_config.json"

CONFIG_FOLDER.mkdir(parents=True, exist_ok=True)
DATASET_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# ============================================
# SUPPORTED BASELINE
# ============================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B"
SUPPORTED_METHOD = "LoRA"

DEFAULT_EPOCHS = 1
DEFAULT_LEARNING_RATE = 0.0002
DEFAULT_BATCH_SIZE = 4
DEFAULT_GRADIENT_ACCUMULATION = 2
DEFAULT_LORA_RANK = 8
DEFAULT_MAX_LENGTH = 512


# ============================================
# DEVICE CONFIGURATION
# ============================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_FP16 = torch.cuda.is_available()

if DEVICE == "cuda":
    GPU_NAME = torch.cuda.get_device_name(0)
    torch.cuda.reset_peak_memory_stats()
else:
    GPU_NAME = "CPU"

print("\n========================================")
print("LLMForge - Qwen LoRA Training")
print("========================================")
print("Device:", DEVICE)
print("GPU:", GPU_NAME)
print("FP16:", USE_FP16)


# ============================================
# DEFAULT CONFIGURATION
# ============================================

DEFAULT_CONFIG = {
    "dataset": "/content/train_clean.csv",
    "test_dataset": "/content/test_clean.csv",
    "model": MODEL_NAME,
    "method": "LoRA",
    "epochs": DEFAULT_EPOCHS,
    "learning_rate": DEFAULT_LEARNING_RATE,
    "batch_size": DEFAULT_BATCH_SIZE,
    "gradient_accumulation_steps": DEFAULT_GRADIENT_ACCUMULATION,
    "lora_rank": DEFAULT_LORA_RANK,
    "max_length": DEFAULT_MAX_LENGTH
}

if CONFIG_FILE.exists():
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)

    if not isinstance(config, dict):
        raise ValueError("Training configuration must be a JSON object.")

    # Defaults fill missing configuration values.
    for key, value in DEFAULT_CONFIG.items():
        config.setdefault(key, value)

else:
    config = DEFAULT_CONFIG.copy()

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

print("\nTraining configuration:")
print(json.dumps(config, indent=4))


# ============================================
# VALIDATE MODEL AND METHOD
# ============================================

configured_model = str(config["model"]).strip()

if configured_model.lower() not in {
    MODEL_NAME.lower(),
    "qwen",
    "qwen2.5-0.5b",
    "qwen2.5 0.5b"
}:
    raise ValueError(
        f"This script currently supports only {MODEL_NAME}."
    )

if str(config["method"]).strip().lower() != "lora":
    raise ValueError(
        "This script implements LoRA only. "
        "QLoRA requires a separate 4-bit quantized training implementation."
    )


# ============================================
# READ TRAINING SETTINGS
# ============================================

try:
    epochs = int(config["epochs"])
    learning_rate = float(config["learning_rate"])
    batch_size = int(config["batch_size"])
    gradient_accumulation = int(
        config["gradient_accumulation_steps"]
    )
    lora_rank = int(config["lora_rank"])
    MAX_LENGTH = int(config["max_length"])

except (TypeError, ValueError, KeyError) as e:
    raise ValueError(f"Invalid training configuration: {e}")

if epochs < 1:
    raise ValueError("Epochs must be at least 1.")

if learning_rate <= 0:
    raise ValueError("Learning rate must be positive.")

if batch_size < 1 or gradient_accumulation < 1:
    raise ValueError("Batch size and gradient accumulation must be positive.")

if lora_rank < 1:
    raise ValueError("LoRA rank must be at least 1.")

if MAX_LENGTH < 32:
    raise ValueError("Maximum sequence length must be at least 32.")


# ============================================
# DATASET PATH RESOLUTION
# ============================================

def resolve_dataset_path(reference):
    if not reference:
        raise ValueError("A dataset path was not specified.")

    path = Path(str(reference).strip()).expanduser()

    candidates = []

    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend([
            BASE_DIR / path,
            DATASET_FOLDER / path,
            Path("/content") / path
        ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Dataset not found: {reference}\n"
        f"Checked locations: {[str(p) for p in candidates]}"
    )


train_path = resolve_dataset_path(config["dataset"])
test_path = resolve_dataset_path(config["test_dataset"])

if train_path.suffix.lower() != ".csv":
    raise ValueError("Training dataset must be a CSV file.")

if test_path.suffix.lower() != ".csv":
    raise ValueError("Testing dataset must be a CSV file.")

print("\n========================================")
print("DATASET LOADING")
print("========================================")
print("Training file:", train_path)
print("Testing file:", test_path)


# ============================================
# LOAD TRAINING DATA
# ============================================

train_df = pd.read_csv(train_path)

print("Original training records:", len(train_df))

required_columns = ["instruction", "response"]

for column in required_columns:
    if column not in train_df.columns:
        raise ValueError(
            f"Training dataset is missing column: {column}"
        )

train_df = train_df.dropna(
    subset=required_columns
).copy()

for column in required_columns:
    train_df[column] = (
        train_df[column].astype(str).str.strip()
    )

train_df = train_df[
    (train_df["instruction"] != "")
    & (train_df["response"] != "")
].reset_index(drop=True)

if len(train_df) == 0:
    raise ValueError("No valid training records were found.")

print("Valid training records:", len(train_df))


# ============================================
# LOAD AND VERIFY TEST DATA
# ============================================

test_df = pd.read_csv(test_path)

for column in required_columns:
    if column not in test_df.columns:
        raise ValueError(
            f"Testing dataset is missing column: {column}"
        )

test_df = test_df.dropna(
    subset=required_columns
).copy()

for column in required_columns:
    test_df[column] = (
        test_df[column].astype(str).str.strip()
    )

test_df = test_df[
    (test_df["instruction"] != "")
    & (test_df["response"] != "")
].reset_index(drop=True)

if len(test_df) == 0:
    raise ValueError("No valid testing records were found.")

print("Valid testing records:", len(test_df))

# IMPORTANT:
# The test dataset is only loaded and checked.
# It is never split, modified, or overwritten here.


# ============================================
# LOAD TOKENIZER
# ============================================

print("\n========================================")
print("TOKENIZER")
print("========================================")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

print("Tokenizer loaded successfully.")


# ============================================
# FORMAT TRAINING TEXT
# ============================================

def format_example(row):
    return (
        "### Instruction:\n"
        + str(row["instruction"])
        + "\n\n"
        + "### Response:\n"
        + str(row["response"])
        + tokenizer.eos_token
    )


train_df["text"] = train_df.apply(
    format_example,
    axis=1
)

print("\nExample training text:")
print("----------------------------------------")
print(train_df["text"].iloc[0])
print("----------------------------------------")


# ============================================
# CREATE HUGGING FACE DATASET
# ============================================

dataset = Dataset.from_pandas(
    train_df[["text"]],
    preserve_index=False
)

print("\nTraining examples:", len(dataset))


# ============================================
# LOAD BASE MODEL
# ============================================

print("\n========================================")
print("BASE MODEL")
print("========================================")

model_dtype = (
    torch.float16 if USE_FP16 else torch.float32
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=model_dtype
)

model.config.use_cache = False
model.config.pad_token_id = tokenizer.pad_token_id

print("Base model loaded successfully.")


# ============================================
# LORA CONFIGURATION
# ============================================

print("\n========================================")
print("LORA CONFIGURATION")
print("========================================")

lora_config = LoraConfig(
    r=lora_rank,
    lora_alpha=lora_rank * 2,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ]
)

model = get_peft_model(
    model,
    lora_config
)

print("LoRA successfully attached.")
model.print_trainable_parameters()


# ============================================
# TOKENIZATION
# ============================================

print("\n========================================")
print("TOKENIZATION")
print("========================================")

RESPONSE_MARKER = "### Response:\n"


def tokenize_function(examples):
    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    for text in examples["text"]:

        response_start = text.find(RESPONSE_MARKER)

        if response_start == -1:
            raise ValueError(
                "Training example does not contain the response marker."
            )

        prompt_text = text[
            :response_start + len(RESPONSE_MARKER)
        ]

        full_tokens = tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length"
        )

        prompt_tokens = tokenizer(
            prompt_text,
            truncation=True,
            max_length=MAX_LENGTH,
            padding=False
        )

        input_ids = full_tokens["input_ids"]
        attention_mask = full_tokens["attention_mask"]

        labels = input_ids.copy()

        prompt_length = len(prompt_tokens["input_ids"])

        # Ignore instruction and prompt tokens.
        for i in range(min(prompt_length, MAX_LENGTH)):
            labels[i] = -100

        # Ignore padding tokens.
        for i, mask_value in enumerate(attention_mask):
            if mask_value == 0:
                labels[i] = -100

        # Ensure a response token remains after truncation.
        if not any(label != -100 for label in labels):
            raise ValueError(
                "A training example has no response tokens "
                "after truncation. Increase max_length or "
                "shorten the example."
            )

        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        labels_list.append(labels)

    return {
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": labels_list
    }


tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"],
    desc="Tokenizing training dataset"
)

print("Tokenization successful.")
print("Tokenized examples:", len(tokenized_dataset))


# ============================================
# OUTPUT DIRECTORY
# ============================================

drive_root = Path("/content/drive/MyDrive")

if drive_root.exists():
    default_output_dir = (
        drive_root
        / "LLMForge"
        / "trained_models"
        / "qwen_lora"
    )
else:
    default_output_dir = (
        OUTPUT_FOLDER / "qwen_lora"
    )

output_reference = config.get(
    "output_dir",
    str(default_output_dir)
)

MODEL_OUTPUT_DIR = Path(output_reference).expanduser()

if not MODEL_OUTPUT_DIR.is_absolute():
    MODEL_OUTPUT_DIR = BASE_DIR / MODEL_OUTPUT_DIR

MODEL_OUTPUT_DIR = MODEL_OUTPUT_DIR.resolve()

# Avoid silently overwriting an earlier experiment.
if MODEL_OUTPUT_DIR.exists() and any(MODEL_OUTPUT_DIR.iterdir()):
    raise FileExistsError(
        f"Output directory is not empty: {MODEL_OUTPUT_DIR}\n"
        "Choose a new output_dir in the configuration, "
        "or deliberately move/archive the previous experiment."
    )

MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("\nAdapter output directory:")
print(MODEL_OUTPUT_DIR)


# ============================================
# TRAINING SETTINGS
# ============================================

print("\n========================================")
print("FINE-TUNING SETTINGS")
print("========================================")

print("Model:", MODEL_NAME)
print("Method:", SUPPORTED_METHOD)
print("Epochs:", epochs)
print("Learning rate:", learning_rate)
print("Batch size:", batch_size)
print("Gradient accumulation:", gradient_accumulation)
print("Effective batch size:", batch_size * gradient_accumulation)
print("LoRA rank:", lora_rank)
print("Maximum sequence length:", MAX_LENGTH)
print("Training records:", len(train_df))
print("Testing records:", len(test_df))
print("FP16:", USE_FP16)


# ============================================
# TRAINING ARGUMENTS
# ============================================

training_args = TrainingArguments(
    output_dir=str(MODEL_OUTPUT_DIR),

    num_train_epochs=epochs,

    per_device_train_batch_size=batch_size,

    gradient_accumulation_steps=gradient_accumulation,

    learning_rate=learning_rate,

    fp16=USE_FP16,

    bf16=False,

    logging_steps=25,

    save_strategy="no",

    report_to="none",

    optim="adamw_torch",

    dataloader_pin_memory=torch.cuda.is_available(),

    dataloader_num_workers=0,

    remove_unused_columns=False,

    seed=42,

    data_seed=42
)


# ============================================
# TRAINER
# ============================================

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=default_data_collator
)


# ============================================
# START TRAINING
# ============================================

print("\n========================================")
print("STARTING QWEN LORA FINE-TUNING")
print("========================================")

start_time = time.perf_counter()

training_result = trainer.train()

training_duration = time.perf_counter() - start_time

print("\nTraining completed successfully.")


# ============================================
# SAVE ADAPTER AND TOKENIZER
# ============================================

print("\n========================================")
print("SAVING MODEL ADAPTER")
print("========================================")

trainer.model.save_pretrained(
    str(MODEL_OUTPUT_DIR)
)

tokenizer.save_pretrained(
    str(MODEL_OUTPUT_DIR)
)

print("Adapter and tokenizer saved.")


# ============================================
# COLLECT RESOURCE METRICS
# ============================================

if torch.cuda.is_available():
    peak_gpu_memory_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3)
    )
else:
    peak_gpu_memory_gb = None


# ============================================
# SAVE TRAINING INFORMATION
# ============================================

training_info = {
    "base_model": MODEL_NAME,
    "method": SUPPORTED_METHOD,

    "dataset": str(train_path),
    "dataset_filename": train_path.name,
    "test_dataset": str(test_path),
    "test_dataset_filename": test_path.name,

    "training_records": len(train_df),
    "testing_records": len(test_df),

    "epochs": epochs,
    "learning_rate": learning_rate,
    "batch_size": batch_size,
    "gradient_accumulation_steps": gradient_accumulation,
    "effective_batch_size": batch_size * gradient_accumulation,

    "lora_rank": lora_rank,
    "max_length": MAX_LENGTH,

    "training_loss": float(training_result.training_loss),
    "training_runtime_seconds": training_duration,

    "device": DEVICE,
    "gpu": GPU_NAME,
    "fp16": USE_FP16,
    "peak_gpu_memory_gb": peak_gpu_memory_gb,

    "output_directory": str(MODEL_OUTPUT_DIR)
}

INFO_FILE = MODEL_OUTPUT_DIR / "training_info.json"

with open(INFO_FILE, "w", encoding="utf-8") as f:
    json.dump(training_info, f, indent=4)


# ============================================
# FINAL VERIFICATION
# ============================================

adapter_files = [
    "adapter_config.json",
    "adapter_model.safetensors"
]

print("\n========================================")
print("VERIFYING SAVED ADAPTER")
print("========================================")

for filename in adapter_files:
    file_path = MODEL_OUTPUT_DIR / filename

    if file_path.exists():
        print("Found:", filename)
    else:
        # PEFT may save adapter weights as .bin instead.
        if filename == "adapter_model.safetensors":
            bin_file = MODEL_OUTPUT_DIR / "adapter_model.bin"

            if bin_file.exists():
                print("Found: adapter_model.bin")
            else:
                raise FileNotFoundError(
                    "Adapter weights were not found."
                )
        else:
            raise FileNotFoundError(
                f"Required adapter file missing: {filename}"
            )

if not INFO_FILE.exists():
    raise FileNotFoundError("Training metadata was not saved.")

print("\n========================================")
print("LLMFORGE TRAINING FINISHED")
print("========================================")

print("Model:", MODEL_NAME)
print("Method:", SUPPORTED_METHOD)

print("Training records:", len(train_df))
print("Testing records:", len(test_df))

print("Training loss:", training_result.training_loss)

print(
    "Training duration:",
    round(training_duration / 60, 2),
    "minutes"
)

print("Peak GPU memory:", peak_gpu_memory_gb, "GB")

print("\nAdapter saved to:")
print(MODEL_OUTPUT_DIR)

print("\nTraining metadata saved to:")
print(INFO_FILE)

print("\nTest dataset was not modified:")
print(test_path)

print("\n========================================")
print("READY FOR EVALUATION")
print("========================================")

