
from pathlib import Path

app_file = Path("App.jsx")
if not app_file.exists():
    raise FileNotFoundError("Place modify_app.py beside your App.jsx file.")

source = app_file.read_text(encoding="utf-8")
original = source

def replace_once(old, new, label):
    global source
    count = source.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected one matching section, found {count}. "
            "No changes have been written."
        )
    source = source.replace(old, new, 1)

# 1. Separate the training configuration key from the
# adapter selected for inference.
replace_once(
    '  const modelKey = `${model}_${method.toLowerCase()}`;',
    '  const trainingModelKey = `${model}_${method.toLowerCase()}`;\n'
    '  const [modelKey, setModelKey] = useState("qwen_0_5b_lora");',
    "Adapter state"
)

# 2. Save the training configuration using its own key.
replace_once(
    '      model: modelKey,',
    '      model: trainingModelKey,',
    "Configuration model key"
)

# 3. Remove unsupported base-model choices.
replace_once(
    '''                  <option value="Llama">
                    Llama
                  </option>

                  <option value="Mistral">
                    Mistral
                  </option>

                  <option value="Gemma">
                    Gemma
                  </option>

''',
    '',
    "Unsupported base models"
)

# 4. Keep the current training configuration on LoRA.
replace_once(
    '''                  <option value="QLoRA">
                    QLoRA
                  </option>

''',
    '',
    "Unsupported training method"
)

# 5. Replace the local-training controls with the actual
# Google Colab workflow.
start_marker = "            {/* ==================================\n                START TRAINING"
end_marker = "            </div>\n\n          </section>"

start = source.find(start_marker)
if start == -1:
    raise RuntimeError("Could not find the Start Training section.")

end = source.find(end_marker, start)
if end == -1:
    raise RuntimeError("Could not find the end of the training section.")

training_ui = '''            {/* ==================================
                GOOGLE COLAB TRAINING
            ================================== */}

            <div className="training-section">
              <h3>Train in Google Colab</h3>

              <p className="description">
                Save this configuration, then run the
                fine-tuning notebook in Google Colab.
                After training, copy the adapter folder
                into backend/trained_models on this computer.
              </p>

              <div className="training-status">
                Training is performed in Google Colab,
                not on this computer. You can test an
                adapter after copying it into the local
                backend/trained_models folder.
              </div>
            </div>'''

source = source[:start] + training_ui + "\n\n" + source[end:]

# 6. Update the model-testing description and add
# the adapter selector.
replace_once(
    '''            <p className="description">
              Enter a question and generate a
              response using your trained Qwen
              LoRA model.
            </p>

            <div className="form-group test-input">''',
    '''            <p className="description">
              Choose a trained adapter, enter a
              question, and generate a response.
            </p>

            <div className="form-group">
              <label htmlFor="adapter-select">
                Fine-Tuned Adapter
              </label>

              <select
                id="adapter-select"
                value={modelKey}
                onChange={(e) => {
                  setModelKey(e.target.value);
                  setGeneratedResponse("");
                  setGenerationError("");
                }}
                disabled={generating}
              >
                <option value="qwen_0_5b_lora">
                  Qwen2.5-0.5B — LoRA
                </option>
                <option value="qwen_0_5b_qlora">
                  Qwen2.5-0.5B — QLoRA
                </option>
              </select>
            </div>

            <div className="form-group test-input">''',
    "Adapter selector"
)

# 7. Make generation errors apply to either adapter.
source = source.replace(
    "Make sure the backend is running and the LoRA model has been trained.",
    "Make sure the backend is running and the selected adapter exists in backend/trained_models."
)

# 8. Update evaluation description.
source = source.replace(
    "View the evaluation results of the\n"
    "              fine-tuned Qwen LoRA model against",
    "View the evaluation results of the\n"
    "              fine-tuned model against"
)

# 9. Verify the selected adapter is sent to FastAPI.
if "model_key: modelKey" not in source:
    raise RuntimeError(
        "The /generate request does not send model_key. "
        "Check the generateResponse request before continuing."
    )

# Write only after every required replacement succeeds.
backup = app_file.with_suffix(".jsx.backup")
backup.write_text(original, encoding="utf-8")
app_file.write_text(source, encoding="utf-8")

print("App.jsx updated successfully.")
print(f"Backup created: {backup}")
print("LoRA and QLoRA adapter selection is enabled.")
print("Training instructions now correctly point to Google Colab.")
