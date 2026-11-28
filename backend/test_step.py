import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

MODEL_NAME = "Qwen/Qwen2.5-0.5B"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print("Loading model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float32
)

model.config.use_cache = False

print("Adding LoRA...")

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
)

model = get_peft_model(model, lora_config)

print("LoRA ready.")
model.print_trainable_parameters()

text = (
    "### Instruction:\n"
    "How do I check my order status?\n\n"
    "### Response:\n"
    "You can check your order status in the orders section of your account."
    + tokenizer.eos_token
)

print("Tokenizing...")

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    max_length=512
)

input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]

print("Input shape:", input_ids.shape)

print("Running forward pass...")

outputs = model(
    input_ids=input_ids,
    attention_mask=attention_mask,
    labels=input_ids
)

loss = outputs.loss

print("Loss:", loss.item())

print("Running backward pass...")

loss.backward()

print("================================")
print("REAL QWEN + LORA BACKWARD OK")
print("================================")