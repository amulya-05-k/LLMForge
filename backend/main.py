import uuid
import zipfile

from fastapi.responses import FileResponse
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

import torch
import pandas as pd
import os
import json
import subprocess
import sys

from pathlib import Path
from threading import Lock


# ==========================================
# FASTAPI
# ==========================================

app = FastAPI(title="LLMForge API")


# ==========================================
# CORS
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "https://llm-forge-self.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "training_config.json")
COLAB_JOBS_DIR = os.path.join(BASE_DIR, "colab_jobs")
COLAB_PROGRESS_DIR = os.path.join(
    BASE_DIR,
    "colab_progress"
)

os.makedirs(COLAB_PROGRESS_DIR, exist_ok=True)
os.makedirs(COLAB_JOBS_DIR, exist_ok=True)
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploaded_datasets")
CONFIG_FOLDER = os.path.join(BASE_DIR, "configs")

TRAINED_MODELS_DIR = os.path.join(
    BASE_DIR,
    "trained_models"
)

# Existing trained adapters.
MODEL_REGISTRY = {
    "qwen_0_5b_lora": {
    "base_model": "Qwen/Qwen2.5-0.5B",
    "adapter_path": os.path.join(
        COLAB_JOBS_DIR,
        "53a36821-7616-4394-8e63-0bddfb4de368",
        "adapter"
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
]["adapter_path"]

CONFIG_FILE = os.path.join(
    CONFIG_FOLDER,
    "training_config.json"
)

TRAIN_FILE = os.path.join(BASE_DIR, "train.py")

EVALUATION_RESULTS_FILE = os.path.join(
    TRAINED_MODEL_FOLDER,
    "evaluation_results.json"
)


# ==========================================
# BASE MODEL
# ==========================================

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
SUPPORTED_METHOD = "LoRA"


# ==========================================
# CREATE REQUIRED FOLDERS
# ==========================================

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CONFIG_FOLDER, exist_ok=True)
os.makedirs(TRAINED_MODEL_FOLDER, exist_ok=True)


# ==========================================
# MODEL CACHE
# ==========================================

# Cache each selected adapter separately.
generation_cache = {}

# Retained for compatibility with existing training endpoints.
generation_tokenizer = None
generation_model = None

model_lock = Lock()


# ==========================================
# TRAINING PROCESS STATE
# ==========================================

training_process = None

training_status_value = "not_started"
training_error_message = ""
training_process_id = None


# ==========================================
# ADAPTER FILE HELPERS
# ==========================================

def get_adapter_model_file(model_key="qwen_0_5b_lora"):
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


def normalize_model_name(value):
    """
    Normalizes common names for the currently supported model.
    """

    if not isinstance(value, str):
        return ""

    value = value.strip().lower()

    supported_names = {
        "qwen",
        "qwen2.5-0.5b",
        "qwen/qwen2.5-0.5b",
        "qwen2.5 0.5b",
    }

    if value in supported_names:
        return BASE_MODEL.lower()

    return value


def normalize_method(value):
    if not isinstance(value, str):
        return ""

    return value.strip().lower()


def configuration_matches_baseline(config):
    """
    The current train.py implementation supports only
    Qwen2.5-0.5B with LoRA.

    This prevents the backend from silently training a
    different model or method than the user selected.
    """

    model_name = normalize_model_name(
        config.get("model", BASE_MODEL)
    )

    method = normalize_method(
        config.get("method", SUPPORTED_METHOD)
    )

    return (
        model_name == BASE_MODEL.lower()
        and method == SUPPORTED_METHOD.lower()
    )


def safe_number(value, default, number_type=float):
    try:
        return number_type(value)
    except (TypeError, ValueError):
        return default


def configurations_match(previous, current):
    """
    Compares important training settings.
    """

    if not isinstance(previous, dict):
        return False

    if not isinstance(current, dict):
        return False

    previous_dataset = previous.get("dataset")
    current_dataset = current.get("dataset")

    if previous_dataset != current_dataset:
        return False

    previous_model = normalize_model_name(
        previous.get("model", BASE_MODEL)
    )

    current_model = normalize_model_name(
        current.get("model", BASE_MODEL)
    )

    if previous_model != current_model:
        return False

    if normalize_method(previous.get("method")) != normalize_method(
        current.get("method")
    ):
        return False

    numeric_settings = {
        "epochs": float,
        "learning_rate": float,
        "batch_size": int,
        "lora_rank": int,
    }

    for key, number_type in numeric_settings.items():

        previous_value = safe_number(
            previous.get(key),
            None,
            number_type
        )

        current_value = safe_number(
            current.get(key),
            None,
            number_type
        )

        if previous_value != current_value:
            return False

    return True


# ==========================================
# REQUEST MODELS
# ==========================================

class GenerateRequest(BaseModel):
    question: str
    model_key: str = "qwen_0_5b_lora"


# ==========================================
# HOME
# ==========================================

@app.get("/")
def home():
    return {
        "success": True,
        "message": "LLMForge Backend is running!"
    }


# ==========================================
# DATASET UPLOAD & VALIDATION
# ==========================================

@app.post("/upload-dataset")
async def upload_dataset(file: UploadFile = File(...)):

    try:

        # ----------------------------------
        # VALIDATE FILE NAME
        # ----------------------------------

        original_filename = Path(
            file.filename or ""
        ).name

        if not original_filename:
            return {
                "valid": False,
                "message": "Invalid filename."
            }

        if not original_filename.lower().endswith(".csv"):
            return {
                "valid": False,
                "message": "Only CSV files are supported."
            }

        file_path = os.path.join(
            UPLOAD_FOLDER,
            original_filename
        )

        # ----------------------------------
        # SAVE FILE
        # ----------------------------------

        contents = await file.read()

        if not contents:
            return {
                "valid": False,
                "message": "The uploaded file is empty."
            }

        with open(file_path, "wb") as f:
            f.write(contents)

        # ----------------------------------
        # READ CSV
        # ----------------------------------

        df = pd.read_csv(file_path)

        # ----------------------------------
        # REQUIRED COLUMNS
        # ----------------------------------

        required_columns = [
            "instruction",
            "response"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            return {
                "valid": False,
                "message": "Required columns are missing.",
                "missing_columns": missing_columns
            }

        # ----------------------------------
        # REMOVE MISSING VALUES
        # ----------------------------------

        df = df.dropna(
            subset=required_columns
        ).copy()

        # ----------------------------------
        # CLEAN STRINGS
        # ----------------------------------

        for column in required_columns:
            df[column] = (
                df[column]
                .astype(str)
                .str.strip()
            )

        df = df[
            (df["instruction"] != "")
            & (df["response"] != "")
        ].copy()

        # ----------------------------------
        # CHECK VALID RECORD COUNT
        # ----------------------------------

        total_records = len(df)

        if total_records < 2:
            return {
                "valid": False,
                "message": (
                    "The dataset must contain at least "
                    "two valid instruction-response records."
                ),
                "total_records": total_records
            }

        # ----------------------------------
        # DATASET STATISTICS
        # ----------------------------------

        train_records = int(total_records * 0.9)
        test_records = total_records - train_records

        return {
            "valid": True,
            "filename": original_filename,
            "dataset_path": file_path,
            "total_records": total_records,
            "train_records": train_records,
            "test_records": test_records,
            "columns": list(df.columns),
            "preview": df.head(5).to_dict(
                orient="records"
            )
        }

    except pd.errors.EmptyDataError:
        return {
            "valid": False,
            "message": "The uploaded CSV contains no data."
        }

    except pd.errors.ParserError as e:
        return {
            "valid": False,
            "message": f"Unable to parse CSV: {str(e)}"
        }

    except Exception as e:
        return {
            "valid": False,
            "message": str(e)
        }


# ==========================================
# SAVE FINE-TUNING CONFIGURATION
# ==========================================

@app.post("/save-config")
async def save_config(config: dict):

    try:

        if not isinstance(config, dict):
            return {
                "success": False,
                "message": "Configuration must be a JSON object."
            }

        if not configuration_matches_baseline(config):
            return {
                "success": False,
                "message": (
                    "The current backend supports only "
                    "Qwen/Qwen2.5-0.5B with LoRA. "
                    "Other model and QLoRA options are not "
                    "implemented yet."
                ),
                "supported_model": BASE_MODEL,
                "supported_method": SUPPORTED_METHOD
            }

        # ----------------------------------
        # VALIDATE TRAINING SETTINGS
        # ----------------------------------

        epochs = safe_number(
            config.get("epochs", 1),
            None,
            int
        )

        learning_rate = safe_number(
            config.get("learning_rate", 0.0002),
            None,
            float
        )

        batch_size = safe_number(
            config.get("batch_size", 1),
            None,
            int
        )

        lora_rank = safe_number(
            config.get("lora_rank", 8),
            None,
            int
        )

        if epochs is None or epochs < 1:
            return {
                "success": False,
                "message": "Epochs must be at least 1."
            }

        if learning_rate is None or learning_rate <= 0:
            return {
                "success": False,
                "message": "Learning rate must be greater than 0."
            }

        if batch_size is None or batch_size < 1:
            return {
                "success": False,
                "message": "Batch size must be at least 1."
            }

        if lora_rank is None or lora_rank < 1:
            return {
                "success": False,
                "message": "LoRA rank must be at least 1."
            }

        # ----------------------------------
        # SAVE NORMALIZED CONFIGURATION
        # ----------------------------------

        config["model"] = BASE_MODEL
        config["method"] = SUPPORTED_METHOD
        config["epochs"] = epochs
        config["learning_rate"] = learning_rate
        config["batch_size"] = batch_size
        config["lora_rank"] = lora_rank

        with open(
            CONFIG_FILE,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                config,
                f,
                indent=4
            )

        return {
            "success": True,
            "message": "Fine-tuning configuration saved successfully.",
            "config": config
        }

    except Exception as e:
        return {
            "success": False,
            "message": str(e)
        }


# ==========================================
# VIEW SAVED CONFIGURATION
# ==========================================

@app.get("/training-config")
def get_training_config():

    try:

        if not os.path.isfile(CONFIG_FILE):
            return {
                "success": False,
                "message": "Training configuration not found."
            }

        with open(
            CONFIG_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            config = json.load(f)

        return {
            "success": True,
            "config": config
        }

    except Exception as e:
        return {
            "success": False,
            "message": str(e)
        }


# ==========================================
# START FINE-TUNING
# ==========================================

@app.post("/start-training")
async def start_training():

    global training_process
    global training_status_value
    global training_error_message
    global training_process_id
    global generation_model
    global generation_tokenizer

    try:

        # ----------------------------------
        # CHECK EXISTING PROCESS
        # ----------------------------------

        if (
            training_process is not None
            and training_process.poll() is None
        ):

            return {
                "success": False,
                "message": "Training is already running.",
                "status": "running",
                "process_id": training_process.pid
            }

        # ----------------------------------
        # CHECK CONFIGURATION
        # ----------------------------------

        if not os.path.isfile(CONFIG_FILE):
            return {
                "success": False,
                "status": "failed",
                "message": (
                    "Training configuration not found. "
                    "Please save the configuration first."
                )
            }

        with open(
            CONFIG_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            current_config = json.load(f)

        # ----------------------------------
        # CHECK SUPPORTED MODEL AND METHOD
        # ----------------------------------

        if not configuration_matches_baseline(current_config):
            return {
                "success": False,
                "status": "failed",
                "message": (
                    "The current training script supports only "
                    "Qwen/Qwen2.5-0.5B with LoRA."
                )
            }

        # ----------------------------------
        # CHECK TRAIN.PY
        # ----------------------------------

        if not os.path.isfile(TRAIN_FILE):
            return {
                "success": False,
                "status": "failed",
                "message": "train.py not found."
            }

        # ----------------------------------
        # CHECK DATASET CONFIGURATION
        # ----------------------------------

        dataset_path = current_config.get("dataset")

        if dataset_path:

            resolved_dataset_path = os.path.abspath(
                os.path.join(BASE_DIR, dataset_path)
                if not os.path.isabs(dataset_path)
                else dataset_path
            )

            if not os.path.isfile(resolved_dataset_path):
                return {
                    "success": False,
                    "status": "failed",
                    "message": (
                        "The configured dataset file was not found: "
                        f"{resolved_dataset_path}"
                    )
                }

        # ----------------------------------
        # CHECK EXISTING TRAINED MODEL
        # ----------------------------------

        if trained_model_is_available():

            previous_training_info = load_training_info()

            if configurations_match(
                previous_training_info,
                current_config
            ):

                training_status_value = "completed"

                return {
                    "success": True,
                    "trained": True,
                    "already_trained": True,
                    "status": "completed",
                    "message": (
                        "This configuration has already been trained. "
                        "The existing LoRA model is ready to use."
                    ),
                    "model_path": TRAINED_MODEL_FOLDER,
                    "training_info": previous_training_info
                }

        # ----------------------------------
        # RESET TRAINING STATE
        # ----------------------------------

        training_status_value = "running"
        training_error_message = ""
        training_process_id = None

        # ----------------------------------
        # CLEAR MODEL CACHE
        # ----------------------------------

        with model_lock:
            generation_cache.clear()
            generation_model = None
            generation_tokenizer = None

        # ----------------------------------
        # START TRAINING
        # ----------------------------------

        print("\n================================")
        print("STARTING LLMForge TRAINING")
        print("================================")

        print("\nTraining script:")
        print(TRAIN_FILE)

        print("\nCurrent configuration:")
        print(json.dumps(current_config, indent=4))

        training_process = subprocess.Popen(
            [
                sys.executable,
                TRAIN_FILE
            ],
            cwd=BASE_DIR
        )

        training_process_id = training_process.pid

        print("\nTraining process started.")
        print("Process ID:", training_process_id)

        return {
            "success": True,
            "trained": False,
            "already_trained": False,
            "message": (
                "Fine-tuning started successfully. "
                "Training is running."
            ),
            "status": "running",
            "process_id": training_process_id
        }

    except Exception as e:

        training_status_value = "failed"
        training_error_message = str(e)

        return {
            "success": False,
            "trained": False,
            "status": "failed",
            "message": str(e)
        }


# ==========================================
# TRAINING STATUS
# ==========================================

@app.get("/training-status")
def training_status():

    global training_process
    global training_status_value
    global training_error_message
    global training_process_id
    global generation_model
    global generation_tokenizer

    try:

        # ----------------------------------
        # TRAINING CURRENTLY RUNNING
        # ----------------------------------

        if (
            training_process is not None
            and training_process.poll() is None
        ):

            training_status_value = "running"

            return {
                "success": True,
                "trained": False,
                "status": "running",
                "message": "Fine-tuning is currently running.",
                "process_id": training_process_id
            }

        # ----------------------------------
        # PROCESS FINISHED
        # ----------------------------------

        if (
            training_process is not None
            and training_process.poll() is not None
        ):

            return_code = training_process.returncode

            if return_code == 0:

                # Require valid adapter files.
                if trained_model_is_available():

                    training_status_value = "completed"
                    training_error_message = ""

                    with model_lock:
                        generation_cache.clear()
                        generation_model = None
                        generation_tokenizer = None

                    training_info = load_training_info()

                    return {
                        "success": True,
                        "trained": True,
                        "status": "completed",
                        "message": "Fine-tuning completed successfully.",
                        "process_id": training_process_id,
                        "model_path": TRAINED_MODEL_FOLDER,
                        "training_info": training_info
                    }

                training_status_value = "failed"

                training_error_message = (
                    "Training process finished successfully, "
                    "but valid PEFT adapter files were not found. "
                    "Check train.py output and model save path."
                )

                return {
                    "success": False,
                    "trained": False,
                    "status": "failed",
                    "message": training_error_message,
                    "process_id": training_process_id
                }

            # ----------------------------------
            # TRAINING FAILED
            # ----------------------------------

            training_status_value = "failed"

            training_error_message = (
                f"Training process failed with exit code {return_code}."
            )

            return {
                "success": False,
                "trained": False,
                "status": "failed",
                "message": training_error_message,
                "process_id": training_process_id
            }

        # ----------------------------------
        # NO ACTIVE PROCESS
        # ----------------------------------

        if trained_model_is_available():

            training_info = load_training_info()

            training_status_value = "completed"

            return {
                "success": True,
                "trained": True,
                "status": "completed",
                "message": "A trained LoRA model is available.",
                "model_path": TRAINED_MODEL_FOLDER,
                "training_info": training_info
            }

        # ----------------------------------
        # NO TRAINED MODEL
        # ----------------------------------

        return {
            "success": True,
            "trained": False,
            "status": training_status_value,
            "message": (
                training_error_message
                if training_status_value == "failed"
                else "Training has not started yet."
            )
        }

    except Exception as e:

        training_status_value = "failed"
        training_error_message = str(e)

        return {
            "success": False,
            "trained": False,
            "status": "failed",
            "message": str(e)
        }


# ==========================================
# LOAD FINE-TUNED MODEL
# ==========================================

def load_trained_model(model_key="qwen_0_5b_lora"):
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
        print("DEBUG - Adapter path:", os.path.abspath(adapter_path))
        print("DEBUG - Adapter exists:", os.path.exists(adapter_path))
        print("DEBUG - Adapter weights exist:", os.path.isfile(
            os.path.join(adapter_path, "adapter_model.safetensors")
        ))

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

        print("\\n================================")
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
        print("\n========== ADAPTER DEBUG ==========")
        print("Model key:", model_key)
        print("Adapter path:", os.path.abspath(adapter_path))
        print(
            "Adapter weights exist:",
            os.path.isfile(
                os.path.join(adapter_path, "adapter_model.safetensors")
            )
        )
        print("===================================\n")
   

        # Cache this model independently.
        generation_cache[model_key] = (
            tokenizer,
            model
        )

        print(f"\\n{model_key} loaded successfully.")

        return tokenizer, model


@app.post("/generate")
async def generate_response(request: GenerateRequest):

    try:

        # ----------------------------------
        # VALIDATE QUESTION
        # ----------------------------------

        question = request.question.strip()

        if not question:
            return {
                "success": False,
                "message": "Question cannot be empty."
            }

        # ----------------------------------
        # CHECK TRAINING STATUS
        # ----------------------------------

        if (
            training_process is not None
            and training_process.poll() is None
        ):

            return {
                "success": False,
                "status": "training",
                "message": (
                    "Training is still in progress. "
                    "Wait until training is completed."
                )
            }

        print("\n================================")
        print("LLMForge Model Generation")
        print("================================")

        print("Question:", question)

        # ----------------------------------
        # LOAD MODEL
        # ----------------------------------

        tokenizer, model = load_trained_model(request.model_key)

        # ----------------------------------
        # BUILD PROMPT
        # ----------------------------------

        prompt = (
            "### Instruction:\n"
            + question
            + "\n\n"
            + "### Response:\n"
        )

        # ----------------------------------
        # TOKENIZE
        # ----------------------------------

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        # ----------------------------------
        # MOVE INPUTS TO MODEL DEVICE
        # ----------------------------------

        device = next(model.parameters()).device

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        input_length = inputs["input_ids"].shape[1]

        # ----------------------------------
        # GENERATE
        # ----------------------------------

        print("\nGenerating...")

        with torch.inference_mode():

            outputs = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=150,
                do_sample=False,
                num_beams=1,
                repetition_penalty=1.15,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                use_cache=True
            )

        # ----------------------------------
        # DECODE ONLY NEW TOKENS
        # ----------------------------------

        generated_tokens = outputs[
            0,
            input_length:
        ]

        response_text = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        # ----------------------------------
        # CLEAN RESPONSE
        # ----------------------------------

        if "### Response:" in response_text:
            response_text = response_text.split(
                "### Response:",
                1
            )[1].strip()

        if "### Instruction:" in response_text:
            response_text = response_text.split(
                "### Instruction:",
                1
            )[0].strip()

        if "###" in response_text:
            response_text = response_text.split(
                "###",
                1
            )[0].strip()

        if not response_text:
            response_text = "The model did not generate a response."

        print("\nGenerated response:")
        print("-------------------------------")
        print(response_text)
        print("-------------------------------")

        return {
            "success": True,
            "status": "completed",
            "question": question,
            "model_key": request.model_key,
            "response": response_text
        }

    except Exception as e:

        print("\n================================")
        print("Generation error")
        print("================================")
        print(str(e))

        return {
            "success": False,
            "status": "failed",
            "message": str(e)
        }

# ==========================================
# MODEL EVALUATION
# ==========================================

def calculate_token_f1(reference, prediction):
    """Calculate word-level token precision, recall and F1."""

    from collections import Counter

    reference_tokens = reference.lower().split()
    prediction_tokens = prediction.lower().split()

    if not reference_tokens or not prediction_tokens:
        return 0.0

    reference_counts = Counter(reference_tokens)
    prediction_counts = Counter(prediction_tokens)

    common = reference_counts & prediction_counts
    overlap = sum(common.values())

    if overlap == 0:
        return 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)

    return (
        2 * precision * recall / (precision + recall)
    )


def calculate_rouge_l(reference, prediction):
    """Calculate ROUGE-L F1 using longest common subsequence."""

    reference_tokens = reference.lower().split()
    prediction_tokens = prediction.lower().split()

    if not reference_tokens or not prediction_tokens:
        return 0.0

    rows = len(reference_tokens) + 1
    cols = len(prediction_tokens) + 1

    dp = [[0] * cols for _ in range(rows)]

    for i in range(1, rows):
        for j in range(1, cols):
            if reference_tokens[i - 1] == prediction_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(
                    dp[i - 1][j],
                    dp[i][j - 1]
                )

    lcs = dp[-1][-1]

    precision = lcs / len(prediction_tokens)
    recall = lcs / len(reference_tokens)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


# ==========================================
# RUN MODEL EVALUATION
# ==========================================

@app.post("/evaluate")
def evaluate_models():

    try:

        # ----------------------------------
        # TEST DATASET
        # ----------------------------------

        test_dataset_path = os.path.join(
            BASE_DIR,
            "uploaded_datasets",
            "customer_support_test.csv"
        )

        if not os.path.isfile(test_dataset_path):
            return {
                "success": False,
                "message": "Test dataset not found.",
                "expected_path": test_dataset_path
            }

        test_df = pd.read_csv(test_dataset_path)

        required_columns = [
            "instruction",
            "response"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in test_df.columns
        ]

        if missing_columns:
            return {
                "success": False,
                "message": "Test dataset is missing required columns.",
                "missing_columns": missing_columns
            }

        test_df = test_df.dropna(
            subset=required_columns
        ).copy()

        test_df["instruction"] = (
            test_df["instruction"].astype(str).str.strip()
        )

        test_df["response"] = (
            test_df["response"].astype(str).str.strip()
        )

        test_df = test_df[
            (test_df["instruction"] != "")
            & (test_df["response"] != "")
        ].head(20).copy()

        if len(test_df) == 0:
            return {
                "success": False,
                "message": "No valid test records were found."
            }

        # ----------------------------------
        # CHECK TRAINING STATUS
        # ----------------------------------

        if (
            training_process is not None
            and training_process.poll() is None
        ):
            return {
                "success": False,
                "status": "training",
                "message": "Wait until training is completed."
            }

        # ----------------------------------
        # EVALUATE BOTH ADAPTERS
        # ----------------------------------

        model_keys = [
            "qwen_0_5b_lora",
            "qwen_0_5b_qlora"
        ]

        evaluation_results = {
            "dataset": "customer_support_test.csv",
            "total_records": int(len(test_df)),
            "models": {}
        }

        for model_key in model_keys:

            print("\n================================")
            print("EVALUATING:", model_key)
            print("================================")

            tokenizer, model = load_trained_model(model_key)

            exact_matches = 0
            token_f1_scores = []
            record_results = []
            rouge_l_scores = []
            failed_records = 0

            for index, row in enumerate(
                test_df.itertuples(index=False),
                start=1
            ):

                question = str(row.instruction).strip()
                reference = str(row.response).strip()

                prompt = (
                    "### Instruction:\n"
                    + question
                    + "\n\n"
                    + "### Response:\n"
                )

                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                )

                device = next(model.parameters()).device

                inputs = {
                    key: value.to(device)
                    for key, value in inputs.items()
                }

                input_length = inputs["input_ids"].shape[1]
                if index == 1 or index % 10 == 0:
                    print(
                        f"{model_key}: Starting record "
                        f"{index}/{len(test_df)}",
                        flush=True
                    )

                try:

                    with torch.inference_mode():

                        outputs = model.generate(
                            input_ids=inputs["input_ids"],
                            attention_mask=inputs["attention_mask"],
                            max_new_tokens=150,
                            do_sample=False,
                            num_beams=1,
                            repetition_penalty=1.15,
                            no_repeat_ngram_size=3,
                            pad_token_id=tokenizer.pad_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                            use_cache=True
                        )

                    prediction = tokenizer.decode(
                        outputs[0, input_length:],
                        skip_special_tokens=True
                    ).strip()

                    if "###" in prediction:
                        prediction = prediction.split(
                            "###", 1
                        )[0].strip()
                        record_f1 = calculate_token_f1(
                        reference,
                        prediction
                    )
                    
                    normalized_reference = " ".join(
                        reference.lower().split()
                    )
                    
                    normalized_prediction = " ".join(
                        prediction.lower().split()
                    )
                    
                    

                    if not prediction:
                        failed_records += 1
                        prediction = ""

                    normalized_reference = " ".join(
                        reference.lower().split()
                    )

                    normalized_prediction = " ".join(
                        prediction.lower().split()
                    )

                    if normalized_reference == normalized_prediction:
                        exact_matches += 1

                    record_f1 = calculate_token_f1(
                        reference,
                        prediction
                    )
                    
                    token_f1_scores.append(record_f1)
                    
                    record_results.append({
                        "instruction": question,
                        "expected_response": reference,
                        "generated_response": prediction,
                        "exact_match": (
                            normalized_reference == normalized_prediction
                        ),
                        "token_f1": round(record_f1, 4)
                    })

                    rouge_l_scores.append(
                        calculate_rouge_l(
                            reference,
                            prediction
                        )
                    )

                except Exception as record_error:

                    print(
                        f"Evaluation error at record {index}:",
                        str(record_error)
                    )

                    failed_records += 1

                    token_f1_scores.append(0.0)
                    rouge_l_scores.append(0.0)

                if index % 50 == 0:
                    print(
                        f"{model_key}: {index}/{len(test_df)} records evaluated.",
                    )

            # ----------------------------------
            # CALCULATE FINAL METRICS
            # ----------------------------------

            evaluated_records = len(token_f1_scores)

            if evaluated_records == 0:
                raise RuntimeError(
                    f"No records were evaluated for {model_key}."
                )

            
            evaluation_results["models"][model_key] = {
            "evaluated_records": evaluated_records,
            "failed_records": failed_records,
            "exact_match_accuracy": round(
                exact_matches / evaluated_records, 4
            ),
            "token_f1": round(
                sum(token_f1_scores) / evaluated_records, 4
            ),
            "rouge_l_f1": round(
                sum(rouge_l_scores) / evaluated_records, 4
            ),
            "results": record_results
        }
        evaluation_results.update({
            "model": "Qwen2.5-0.5B",
            "method": "LoRA",
            "dataset": "customer_support_test.csv",
            "total_records": evaluated_records,
            "exact_match_accuracy": round(
                exact_matches / evaluated_records, 4
            ),
            "average_token_f1": round(
                sum(token_f1_scores) / evaluated_records, 4
            ),
            "average_generated_words": round(
                sum(
                    len(item["generated_response"].split())
                    for item in record_results
                ) / len(record_results), 2
            ) if record_results else 0,
            "results": record_results
        })   

        print(
            "Completed evaluation:",
            model_key
        )

        # ----------------------------------
        # SAVE EVALUATION RESULTS
        # ----------------------------------

        os.makedirs(
            os.path.dirname(EVALUATION_RESULTS_FILE),
            exist_ok=True
        )

        with open(
            EVALUATION_RESULTS_FILE,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                evaluation_results,
                f,
                indent=4
            )

        print("\nEvaluation completed successfully.")

        return {
            "success": True,
            "message": "Both models evaluated successfully.",
            "evaluation": evaluation_results
        }

    except Exception as e:

        print("Evaluation error:", str(e))

        return {
            "success": False,
            "message": str(e)
        }


# ==========================================
# EVALUATION RESULTS
# ==========================================

@app.get("/evaluation-results")
def get_evaluation_results():

    try:

        if not os.path.isfile(EVALUATION_RESULTS_FILE):
            return {
                "success": False,
                "message": (
                    "Evaluation results not found. "
                    "Please run model evaluation first."
                )
            }

        with open(
            EVALUATION_RESULTS_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            evaluation_results = json.load(f)

        return {
            "success": True,
            "evaluation": evaluation_results
        }

    except json.JSONDecodeError:
        return {
            "success": False,
            "message": "The evaluation results file contains invalid JSON."
        }

    except Exception as e:
        return {
            "success": False,
            "message": str(e)
        }

COLAB_JOBS_DIR = os.path.join(
    BASE_DIR,
    "colab_jobs"
)

os.makedirs(COLAB_JOBS_DIR, exist_ok=True)


# ==========================================
# CREATE COLAB TRAINING JOB
# ==========================================

@app.post("/create-colab-job")
def create_colab_job():

    try:
        # Check whether the configuration file exists.
        if not os.path.isfile(CONFIG_FILE):
            return {
                "success": False,
                "message": "Training configuration not found. Please save your training configuration first."
            }

        # Read and validate the saved configuration.
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                config = json.load(f)

        except json.JSONDecodeError:
            return {
                "success": False,
                "message": "Training configuration is empty or invalid. Please save the configuration again."
            }

        if not isinstance(config, dict) or not config:
            return {
                "success": False,
                "message": "Training configuration is empty. Please save the configuration again."
            }

        # Validate the currently supported model and training method.
        if not configuration_matches_baseline(config):
            return {
                "success": False,
                "message": "Currently supported: Qwen2.5-0.5B with LoRA."
            }

        # Get the configured dataset filename.
        dataset_name = Path(
            str(config.get("dataset", "")).strip()
        ).name

        if not dataset_name:
            return {
                "success": False,
                "message": "No dataset is configured. Please select a dataset first."
            }

        # Locate the uploaded dataset.
        dataset_path = os.path.join(
            UPLOAD_FOLDER,
            dataset_name
        )

        if not os.path.isfile(dataset_path):
            return {
                "success": False,
                "message": f"Configured dataset was not found: {dataset_name}"
            }

        # Create a unique job ID and folder.
        job_id = str(uuid.uuid4())

        job_folder = os.path.join(
            COLAB_JOBS_DIR,
            job_id
        )

        os.makedirs(job_folder, exist_ok=False)

        # Copy configuration and update dataset path for Colab.
        job_config = dict(config)
        job_config["dataset"] = "dataset.csv"

        config_path = os.path.join(
            job_folder,
            "training_config.json"
        )

        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(job_config, f, indent=4)

        # Copy the dataset into the job folder.
        job_dataset_path = os.path.join(
            job_folder,
            "dataset.csv"
        )

        with open(dataset_path, "rb") as source:
            with open(job_dataset_path, "wb") as destination:
                destination.write(source.read())

        # Create the job manifest.
        manifest = {
            "job_id": job_id,
            "status": "queued",
            "base_model": BASE_MODEL,
            "method": "LoRA",
            "config_file": "training_config.json",
            "dataset_file": "dataset.csv"
        }

        manifest_path = os.path.join(
            job_folder,
            "job.json"
        )

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=4)

        # Create the ZIP package.
        zip_path = os.path.join(
            COLAB_JOBS_DIR,
            f"{job_id}.zip"
        )

        with zipfile.ZipFile(
            zip_path,
            "w",
            zipfile.ZIP_DEFLATED
        ) as archive:

            for filename in (
                "job.json",
                "training_config.json",
                "dataset.csv"
            ):
                file_path = os.path.join(
                    job_folder,
                    filename
                )

                archive.write(
                    file_path,
                    arcname=filename
                )

        return {
            "success": True,
            "job_id": job_id,
            "status": "queued",
            "download_url": f"/download-colab-job/{job_id}",
            "message": "Colab training package created successfully."
        }

    except Exception as e:
        return {
            "success": False,
            "message": f"Failed to create Colab training job: {str(e)}"
        }
        # ==========================================
# RECEIVE COLAB TRAINING PROGRESS
# ==========================================

@app.post("/colab-progress/{job_id}")
async def receive_colab_progress(job_id: str, progress: dict):

    try:
        # Validate job ID.
        job_id = str(uuid.UUID(job_id))

        # Validate that the job exists.
        job_folder = os.path.join(
            COLAB_JOBS_DIR,
            job_id
        )

        if not os.path.isdir(job_folder):
            return {
                "success": False,
                "message": "Training job not found."
            }

        # Save the latest progress.
        progress_path = os.path.join(
            COLAB_PROGRESS_DIR,
            f"{job_id}.json"
        )

        progress_data = {
            "job_id": job_id,
            "status": progress.get("status", "training"),
            "epoch": progress.get("epoch", 0),
            "total_epochs": progress.get("total_epochs", 0),
            "step": progress.get("step", 0),
            "total_steps": progress.get("total_steps", 0),
            "loss": progress.get("loss"),
            "message": progress.get("message", "")
        }

        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump(progress_data, f, indent=4)

        return {
            "success": True,
            "message": "Training progress received."
        }

    except ValueError:
        return {
            "success": False,
            "message": "Invalid training job ID."
        }

    except Exception as e:
        return {
            "success": False,
            "message": f"Failed to save training progress: {str(e)}"
        }


# ==========================================
# DOWNLOAD COLAB TRAINING JOB
# ==========================================

@app.get("/download-colab-job/{job_id}")
def download_colab_job(job_id: str):

    # Validate the UUID.
    try:
        job_id = str(uuid.UUID(job_id))

    except ValueError:
        return {
            "success": False,
            "message": "Invalid job ID."
        }

    # Locate the ZIP package.
    zip_path = os.path.join(
        COLAB_JOBS_DIR,
        f"{job_id}.zip"
    )

    if not os.path.isfile(zip_path):
        return {
            "success": False,
            "message": "Training job package not found."
        }

    # Return the ZIP file.
    return FileResponse(
        path=zip_path,
        media_type="application/zip",
        filename=f"llmforge_training_{job_id}.zip"
    )
    # ==========================================
# RECEIVE COLAB TRAINING PROGRESS
# ==========================================

@app.post("/colab-progress/{job_id}")
async def receive_colab_progress(job_id: str, progress: dict):

    try:
        job_id = str(uuid.UUID(job_id))

        job_folder = os.path.join(
            COLAB_JOBS_DIR,
            job_id
        )

        if not os.path.isdir(job_folder):
            return {
                "success": False,
                "message": "Training job not found."
            }

        progress_path = os.path.join(
            COLAB_PROGRESS_DIR,
            f"{job_id}.json"
        )

        progress_data = {
            "job_id": job_id,
            "status": progress.get("status", "training"),
            "epoch": progress.get("epoch", 0),
            "total_epochs": progress.get("total_epochs", 0),
            "step": progress.get("step", 0),
            "total_steps": progress.get("total_steps", 0),
            "loss": progress.get("loss"),
            "message": progress.get("message", "")
        }

        with open(progress_path, "w", encoding="utf-8") as f:
            json.dump(progress_data, f, indent=4)

        return {
            "success": True,
            "message": "Training progress received."
        }

    except ValueError:
        return {
            "success": False,
            "message": "Invalid training job ID."
        }

    except Exception as e:
        return {
            "success": False,
            "message": f"Failed to save training progress: {str(e)}"
        }
        # ==========================================
# GET COLAB TRAINING PROGRESS
# ==========================================

@app.get("/colab-progress/{job_id}")
def get_colab_progress(job_id: str):

    try:
        job_id = str(uuid.UUID(job_id))

        job_folder = os.path.join(
            COLAB_JOBS_DIR,
            job_id
        )

        if not os.path.isdir(job_folder):
            return {
                "success": False,
                "message": "Training job not found."
            }

        progress_path = os.path.join(
            COLAB_PROGRESS_DIR,
            f"{job_id}.json"
        )

        if not os.path.isfile(progress_path):
            return {
                "success": True,
                "job_id": job_id,
                "status": "queued",
                "epoch": 0,
                "total_epochs": 0,
                "step": 0,
                "total_steps": 0,
                "loss": None,
                "message": "Waiting for Colab training to start."
            }

        with open(progress_path, "r", encoding="utf-8") as f:
            progress_data = json.load(f)

        return {
            "success": True,
            **progress_data
        }

    except ValueError:
        return {
            "success": False,
            "message": "Invalid training job ID."
        }

    except Exception as e:
        return {
            "success": False,
            "message": f"Failed to retrieve training progress: {str(e)}"
        }
        from fastapi import UploadFile, File, HTTPException
import zipfile
import shutil

@app.post("/upload-colab-adapter/{job_id}")
async def upload_colab_adapter(
    job_id: str,
    file: UploadFile = File(...)
):
    try:
        uuid.UUID(job_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid job ID")

    job_dir = os.path.join(COLAB_JOBS_DIR, job_id)

    if not os.path.isdir(job_dir):
        raise HTTPException(status_code=404, detail="Job not found")

    if not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a ZIP file")

    adapter_dir = os.path.join(job_dir, "adapter")
    zip_path = os.path.join(job_dir, "adapter.zip")

    try:
        with open(zip_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        with zipfile.ZipFile(zip_path, "r") as archive:
            if archive.testzip() is not None:
                raise HTTPException(status_code=400, detail="ZIP file is corrupted")

            for member in archive.namelist():
                target = os.path.realpath(
                    os.path.join(adapter_dir, member)
                )
                if not target.startswith(os.path.realpath(adapter_dir) + os.sep):
                    raise HTTPException(status_code=400, detail="Invalid ZIP contents")

            archive.extractall(adapter_dir)

        return {
            "success": True,
            "job_id": job_id,
            "message": "Trained adapter uploaded successfully"
        }

    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Invalid ZIP file")
    finally:
        await file.close()
