
from pathlib import Path
import re
import py_compile

path = Path(__file__).with_name("main.py")
source = path.read_text(encoding="utf-8")
original = source

def replace_once(old, new, label):
    global source
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected 1 match, found {count}. "
            "No changes have been saved."
        )
    source = source.replace(old, new, 1)

# 1. Register both adapter folders.
replace_once(
    'BASE_MODEL = "Qwen/Qwen2.5-0.5B"',
    '''BASE_MODEL = "Qwen/Qwen2.5-0.5B"

TRAINED_MODELS_DIR = os.path.join(BASE_DIR, "trained_models")

MODEL_REGISTRY = {
    "qwen_0_5b_lora": {
        "base_model": BASE_MODEL,
        "adapter_path": os.path.join(
            TRAINED_MODELS_DIR, "qwen_lora"
        ),
    },
    "qwen_0_5b_qlora": {
        "base_model": BASE_MODEL,
        "adapter_path": os.path.join(
            TRAINED_MODELS_DIR, "qwen_qlora"
        ),
    },
}''',
    "Model registry"
)

# 2. Add model selection to the API request.
# 2. Add model selection to the API request.
request_pattern = (
    r"(class GenerateRequest\(BaseModel\):\s*\n)"
    r"(\s+question:\s*str\s*\n)"
)

if "model_key: str = " not in source:
    source, count = re.subn(
        request_pattern,
        r"\1\2    model_key: str = \"qwen_0_5b_lora\"\n",
        source,
        count=1
    )

    if count != 1:
        raise RuntimeError(
            "Could not find GenerateRequest class."
        )

print("GenerateRequest supports model selection.")

# 3. Add a separate cache for each adapter.
replace_once(
    '''generation_tokenizer = None
generation_model = None''',
    '''generation_tokenizer = None
generation_model = None

generation_cache = {}''',
    "Model cache"
)

# 4. Replace the fixed LoRA loader with an adapter-aware loader.
# 4. Replace the fixed LoRA loader with an adapter-aware loader.

loader_start = source.index(
    "def load_trained_model():"
)

loader_end = source.index(
    '@app.post("/generate")',
    loader_start
)

new_loader = '''def load_trained_model(model_key="qwen_0_5b_lora"):

    global generation_tokenizer
    global generation_model

    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model_key: {model_key}")

    if (
        training_process is not None
        and training_process.poll() is None
    ):
        raise RuntimeError("Training is still running.")

    if model_key in generation_cache:
        generation_tokenizer, generation_model = (
            generation_cache[model_key]
        )
        return generation_tokenizer, generation_model

    config = MODEL_REGISTRY[model_key]
    adapter_path = config["adapter_path"]
    base_model_name = config["base_model"]

    if not os.path.isfile(
        os.path.join(adapter_path, "adapter_config.json")
    ):
        raise FileNotFoundError(
            f"Adapter configuration missing: {adapter_path}"
        )

    if not os.path.isfile(
        os.path.join(adapter_path, "adapter_model.safetensors")
    ):
        raise FileNotFoundError(
            f"Adapter weights missing: {adapter_path}"
        )

    tokenizer = AutoTokenizer.from_pretrained(base_model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float32
    )

    model = PeftModel.from_pretrained(
        base_model,
        adapter_path
    )

    model.eval()

    generation_cache[model_key] = (tokenizer, model)
    generation_tokenizer = tokenizer
    generation_model = model

    print("Loaded adapter:", model_key)

    return tokenizer, model


'''

source = (
    source[:loader_start]
    + new_loader
    + source[loader_end:]
)

print("Adapter-aware model loader inserted.")

# 5. Pass the selected adapter key from the request to the loader.
# 5. Pass selected adapter to the loader.

source, count = re.subn(
    r'(?<!def )load_trained_model\(\)',
    'load_trained_model(request.model_key)',
    source,
    count=1
)

if count != 1:
    raise RuntimeError(
        "Could not update the generation loader call."
    )