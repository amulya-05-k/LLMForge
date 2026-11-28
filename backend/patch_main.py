
from pathlib import Path
import re
import shutil

MAIN_FILE = Path(__file__).parent / "main.py"
BACKUP_FILE = Path(__file__).parent / "main.py.backup"

if not MAIN_FILE.exists():
    raise FileNotFoundError(f"main.py not found: {MAIN_FILE}")

source = MAIN_FILE.read_text(encoding="utf-8")

# Prevent accidentally patching the file twice.
if "MODEL_REGISTRY = {" in source:
    raise RuntimeError(
        "MODEL_REGISTRY already exists. "
        "main.py may already be patched. No changes made."
    )

# --------------------------------------------------
# 1. BACKUP
# --------------------------------------------------

shutil.copy2(MAIN_FILE, BACKUP_FILE)
print(f"Backup created: {BACKUP_FILE}")

# --------------------------------------------------
# 2. MODEL PATHS AND REGISTRY
# --------------------------------------------------

old_paths = '''TRAINED_MODEL_FOLDER = os.path.join(
    BASE_DIR,
    "trained_models",
    "qwen_lora"
)'''

new_paths = '''TRAINED_MODELS_DIR = os.path.join(
    BASE_DIR,
    "trained_models"
)

# Existing trained adapters.
MODEL_REGISTRY = {
    "qwen_0_5b_lora": {
        "base_model": "Qwen/Qwen2.5-0.5B",
        "adapter_path": os.path.join(
            TRAINED_MODELS_DIR, "qwen_lora"
        ),
    },
    "qwen_0_5b_qlora": {
        "base_model": "Qwen/Qwen2.5-0.5B",
        "adapter_path": os.path.join(
            TRAINED_MODELS_DIR, "qwen_qlora"
        ),
    },
}

# Compatibility path for existing training/status endpoints.
TRAINED_MODEL_FOLDER = MODEL_REGISTRY[
    "qwen_0_5b_lora"
]["adapter_path"]'''

assert old_paths in source, "Could not find the original model path block."
source = source.replace(old_paths, new_paths, 1)

# --------------------------------------------------
# 3. MODEL CACHE
# --------------------------------------------------

old_cache = '''generation_tokenizer = None
generation_model = None

model_lock = Lock()'''

new_cache = '''# Cache each selected adapter separately.
generation_cache = {}

# Retained for compatibility with existing training endpoints.
generation_tokenizer = None
generation_model = None

model_lock = Lock()'''

assert old_cache in source, "Could not find the original model cache."
source = source.replace(old_cache, new_cache, 1)

# --------------------------------------------------
# 4. ADAPTER FILE HELPERS
# --------------------------------------------------

helper_start = source.index("def get_adapter_model_file():")
helper_end = source.index(
    "def normalize_model_name(",
    helper_start
)

new_helpers = '''def get_adapter_model_file(model_key="qwen_0_5b_lora"):
    """Find the saved weights for the selected adapter."""

    config = MODEL_REGISTRY.get(model_key)

    if not config:
        return None

    adapter_folder = config["adapter_path"]

    for filename in (
        "adapter_model.safetensors",
        "adapter_model.bin"
    ):
        file_path = os.path.join(
            adapter_folder,
            filename
        )

        if os.path.isfile(file_path):
            return file_path

    return None


def trained_model_is_available(model_key="qwen_0_5b_lora"):
    """Check whether the selected adapter has valid PEFT files."""

    config = MODEL_REGISTRY.get(model_key)

    if not config:
        return False

    adapter_config_file = os.path.join(
        config["adapter_path"],
        "adapter_config.json"
    )

    return (
        os.path.isfile(adapter_config_file)
        and get_adapter_model_file(model_key) is not None
    )


def load_training_info(model_key="qwen_0_5b_lora"):
    """Load training metadata for the selected adapter."""

    config = MODEL_REGISTRY.get(model_key)

    if not config:
        return {}

    training_info_file = os.path.join(
        config["adapter_path"],
        "training_info.json"
    )

    if not os.path.isfile(training_info_file):
        return {}

    try:
        with open(
            training_info_file,
            "r",
            encoding="utf-8"
        ) as f:
            data = json.load(f)

        return data if isinstance(data, dict) else {}

    except (OSError, json.JSONDecodeError):
        return {}


'''

source = (
    source[:helper_start]
    + new_helpers
    + source[helper_end:]
)

# --------------------------------------------------
# 5. GENERATION REQUEST
# --------------------------------------------------

old_request = '''class GenerateRequest(BaseModel):
    question: str'''

new_request = '''class GenerateRequest(BaseModel):
    question: str
    model_key: str = "qwen_0_5b_lora"'''

assert old_request in source, "Could not find GenerateRequest."
source = source.replace(old_request, new_request, 1)

# --------------------------------------------------
# 6. CLEAR MODEL CACHE WHEN TRAINING CHANGES STATE
# --------------------------------------------------

source = source.replace(
    '''with model_lock:
            generation_model = None
            generation_tokenizer = None''',
    '''with model_lock:
            generation_cache.clear()
            generation_model = None
            generation_tokenizer = None'''
)

source = source.replace(
    '''with model_lock:
                        generation_model = None
                        generation_tokenizer = None''',
    '''with model_lock:
                        generation_cache.clear()
                        generation_model = None
                        generation_tokenizer = None'''
)

# --------------------------------------------------
# 7. MODEL LOADER
# --------------------------------------------------

loader_start = source.index("def load_trained_model():")
loader_end = source.index(
    'app.post("/generate")',
    loader_start
)

new_loader = '''def load_trained_model(model_key="qwen_0_5b_lora"):
    """
    Load Qwen2.5-0.5B with the selected LoRA or QLoRA adapter.

    QLoRA adapters are loaded onto the original base model.
    The adapter weights themselves are not a standalone model.
    """

    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unsupported model key: {model_key}. "
            f"Available models: {list(MODEL_REGISTRY.keys())}"
        )

    # Return cached model if already loaded.
    with model_lock:

        if model_key in generation_cache:
            print(f"Using cached adapter: {model_key}")
            return generation_cache[model_key]

        # Prevent loading during local training.
        if (
            training_process is not None
            and training_process.poll() is None
        ):
            raise RuntimeError(
                "Training is still running. "
                "Wait until training is completed."
            )

        config = MODEL_REGISTRY[model_key]

        base_model_name = config["base_model"]
        adapter_path = config["adapter_path"]

        # Verify adapter files.
        if not trained_model_is_available(model_key):
            raise FileNotFoundError(
                f"Adapter not found for {model_key}. "
                f"Check this folder: {adapter_path}"
            )

        # Select inference device.
        if torch.cuda.is_available():
            device = "cuda"
            model_dtype = torch.float16
        else:
            device = "cpu"
            model_dtype = torch.float32

        print("\\\\n================================")
        print("Loading LLMForge model")
        print("================================")
        print("Model key:", model_key)
        print("Base model:", base_model_name)
        print("Adapter:", adapter_path)
        print("Device:", device)

        # Load tokenizer.
        tokenizer = AutoTokenizer.from_pretrained(
            base_model_name
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Load original base model.
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=model_dtype,
            low_cpu_mem_usage=True
        )

        base_model.to(device)

        # Attach the selected PEFT adapter.
        model = PeftModel.from_pretrained(
            base_model,
            adapter_path
        )

        model.eval()

        # Cache this model independently.
        generation_cache[model_key] = (
            tokenizer,
            model
        )

        print(f"\\\\n{model_key} loaded successfully.")

        return tokenizer, model


'''

source = (
    source[:loader_start]
    + new_loader
    + source[loader_end:]
)

# --------------------------------------------------
# 8. GENERATION ENDPOINT USES SELECTED ADAPTER
# --------------------------------------------------

old_call = "tokenizer, model = load_trained_model()"

new_call = (
    "tokenizer, model = load_trained_model("
    "request.model_key)"
)

assert old_call in source, "Could not find model-loading call in /generate."
source = source.replace(old_call, new_call, 1)

# Include selected adapter in the API response.
old_response = '''            "question": question,
            "response": response_text'''

new_response = '''            "question": question,
            "model_key": request.model_key,
            "response": response_text'''

assert old_response in source, "Could not find generation response block."
source = source.replace(old_response, new_response, 1)

# --------------------------------------------------
# 9. VERIFY AND SAVE
# --------------------------------------------------

compile(source, str(MAIN_FILE), "exec")

MAIN_FILE.write_text(source, encoding="utf-8")

print("\\n================================")
print("LLMForge main.py patched successfully")
print("================================")
print("LoRA adapter:  trained_models/qwen_lora")
print("QLoRA adapter: trained_models/qwen_qlora")
print("Backup:        main.py.backup")
print("Python syntax: valid")
