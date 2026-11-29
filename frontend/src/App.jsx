import { useState, useEffect } from "react";
import "./App.css";

const API_URL = "https://hurricane-distributed-attacks-registry.trycloudflare.com";

function App() {
  // ==========================================
  // DATASET STATE
  // ==========================================

  const [file, setFile] = useState(null);
  const [datasetResult, setDatasetResult] = useState(null);
  const [loading, setLoading] = useState(false);

  // ==========================================
  // TRAINING CONFIGURATION STATE
  // ==========================================

  const [model, setModel] = useState("qwen_0_5b");
  const [method, setMethod] = useState("LoRA");

  const trainingModelKey = `${model}_${method.toLowerCase()}`;
  const [modelKey, setModelKey] = useState("qwen_0_5b_lora");
  const [epochs, setEpochs] = useState(5);
  const [learningRate, setLearningRate] = useState(0.0002);

  // IMPORTANT:
  // Batch size 4 caused a crash on this computer.
  // Keep the safe options as 1 and 2.
  const [batchSize, setBatchSize] = useState(2);

  const [loraRank, setLoraRank] = useState(8);

  const [configSaved, setConfigSaved] = useState(false);
  const [configLoading, setConfigLoading] = useState(false);

  // ==========================================
  // TRAINING STATE
  // ==========================================

  const [training, setTraining] = useState(false);
  const [trainingMessage, setTrainingMessage] = useState("");
  const [trainingProcessId, setTrainingProcessId] =
    useState(null);
  const [colabJobId, setColabJobId] = useState(
    () => localStorage.getItem("colabJobId") || null
  );
  useEffect(() => {
    if (colabJobId) {
      localStorage.setItem("colabJobId", colabJobId);
      setColabPolling(true);
    }
  }, [colabJobId]);
  const [colabDownloadUrl, setColabDownloadUrl] = useState("");
  const [colabProgress, setColabProgress] = useState(null);
  const [colabPolling, setColabPolling] = useState(false);
  const [colabLoading, setColabLoading] = useState(false);
  // ==========================================
  // MODEL TESTING STATE
  // ==========================================

  const [question, setQuestion] = useState("");
  const [generatedResponse, setGeneratedResponse] =
    useState("");
  const [generating, setGenerating] = useState(false);
  const [generationError, setGenerationError] =
    useState("");

  // ==========================================
  // EVALUATION STATE
  // ==========================================

  const [evaluation, setEvaluation] = useState(null);
  const [evaluationLoading, setEvaluationLoading] =
    useState(false);
  const [evaluationError, setEvaluationError] =
    useState("");

  // ==========================================
  // SELECT DATASET
  // ==========================================

  const handleFileChange = (event) => {
    const selectedFile = event.target.files[0];

    if (!selectedFile) {
      return;
    }

    setFile(selectedFile);

    setDatasetResult(null);

    setConfigSaved(false);

    setTraining(false);

    setTrainingMessage("");

    setTrainingProcessId(null);

    setGeneratedResponse("");

    setGenerationError("");

    setEvaluation(null);

    setEvaluationError("");
  };

  // ==========================================
  // UPLOAD DATASET
  // ==========================================

  const uploadDataset = async () => {
    if (!file) {
      alert("Please select a CSV file first.");
      return;
    }

    const formData = new FormData();

    formData.append("file", file);

    setLoading(true);

    setDatasetResult(null);

    setConfigSaved(false);

    setEvaluation(null);

    try {
      const response = await fetch(
        `${API_URL}/upload-dataset`,
        {
          method: "POST",
          body: formData,
        }
      );

      if (!response.ok) {
        throw new Error(
          "Dataset upload failed."
        );
      }

      const data = await response.json();

      setDatasetResult(data);
    } catch (error) {
      console.error(error);

      setDatasetResult({
        valid: false,
        message:
          "Could not connect to the backend. Make sure FastAPI is running.",
      });
    } finally {
      setLoading(false);
    }
  };

  // ==========================================
  // SAVE CONFIGURATION
  // ==========================================

  const saveConfiguration = async () => {
    if (!datasetResult?.valid) {
      alert(
        "Please upload and validate a dataset first."
      );

      return;
    }

    const configuration = {
      dataset: datasetResult.filename,
      model: "Qwen/Qwen2.5-0.5B",
      method: method,
      epochs: Number(epochs),
      learning_rate: Number(learningRate),
      batch_size: Number(batchSize),
      lora_rank: Number(loraRank),
    };

    setConfigLoading(true);

    setConfigSaved(false);

    try {
      const response = await fetch(
        `${API_URL}/save-config`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(configuration),
        }
      );

      if (!response.ok) {
        throw new Error(
          "Configuration save failed."
        );
      }

      const data = await response.json();

      if (data.success) {
        setConfigSaved(true);

        setTrainingMessage("");

        setTrainingProcessId(null);

        setEvaluation(null);

        setEvaluationError("");
      } else {
        alert(
          data.message ||
            "Failed to save configuration."
        );
      }
    } catch (error) {
      console.error(error);

      alert(
        "Could not connect to the backend."
      );
    } finally {
      setConfigLoading(false);
    }
  };

  // ==========================================
  // START TRAINING
  // ==========================================

  
  const startTraining = async () => {
    if (!datasetResult?.valid) {
      alert("Please upload and validate a dataset first.");
      return;
    }

    if (!configSaved) {
      alert("Please save the fine-tuning configuration first.");
      return;
    }

    setColabLoading(true);
    setTrainingMessage("");
    setTrainingProcessId(null);
    setEvaluation(null);
    setEvaluationError("");

    try {
      const response = await fetch(
        `${API_URL}/create-colab-job`,
        {
          method: "POST",
        }
      );

      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(
          data.message || "Failed to prepare Colab training."
        );
      }

      setColabJobId(data.job_id);
      localStorage.setItem("colabJobId", data.job_id);
      console.log("Current Colab Job:", data.job_id);
      console.log("Website Colab Job ID:", data.job_id);
      setColabProgress(null);
      setColabPolling(true);

      setTimeout(() => {
        fetchColabProgress(data.job_id);
      }, 1000);
      setColabDownloadUrl(
        `${API_URL}${data.download_url}`
      );
      setTrainingMessage(
        "Colab training package created successfully. Download the package to continue."
      );
    } catch (error) {
      console.error(error);
      setTrainingMessage(
        error.message || "Could not connect to the backend."
      );
    } finally {
      setColabLoading(false);
    }
  };
  const fetchColabProgress = async (jobId = colabJobId) => {
  if (!jobId) return;

  try {
    const response = await fetch(
      `${API_URL}/colab-progress/${jobId}`
    );

    const data = await response.json();

    if (!response.ok || !data.success) {
      throw new Error(
        data.message || "Failed to retrieve training progress."
      );
    }

    setColabProgress(data);

    if (
      data.status === "completed" ||
      data.status === "failed"
    ) {
      setColabPolling(false);
    }
  } catch (error) {
    console.error("Colab progress error:", error);
  }
};
useEffect(() => {
  if (!colabJobId || !colabPolling) {
    return;
  }

  fetchColabProgress();

  const interval = setInterval(() => {
    fetchColabProgress();
  }, 3000);

  return () => clearInterval(interval);
}, [colabJobId, colabPolling]);



  // ==========================================
  // CHECK TRAINING STATUS
  // ==========================================

  const checkTrainingStatus = async () => {
    try {
      const response = await fetch(
        `${API_URL}/training-status`
      );

      if (!response.ok) {
        throw new Error(
          "Unable to check training status."
        );
      }

      const data = await response.json();

      // ----------------------------------------
      // COMPLETED
      // ----------------------------------------

      if (
        data.status === "completed" &&
        data.trained
      ) {
        setTraining(false);

        setTrainingMessage(
          "✓ Fine-tuning completed. Model is ready."
        );

        if (data.process_id) {
          setTrainingProcessId(
            data.process_id
          );
        }

        return;
      }

      // ----------------------------------------
      // RUNNING
      // ----------------------------------------

      if (data.status === "running") {
        setTraining(true);

        setTrainingMessage(
          "Training is still in progress..."
        );

        if (data.process_id) {
          setTrainingProcessId(
            data.process_id
          );
        }

        return;
      }

      // ----------------------------------------
      // FAILED
      // ----------------------------------------

      if (data.status === "failed") {
        setTraining(false);

        setTrainingMessage(
          `❌ Training failed: ${
            data.message ||
            "Unknown training error."
          }`
        );

        return;
      }

      // ----------------------------------------
      // NOT STARTED
      // ----------------------------------------

      setTraining(false);

      setTrainingMessage(
        data.message ||
          "Training has not started yet."
      );
    } catch (error) {
      console.error(error);

      setTrainingMessage(
        "Unable to check training status."
      );
    }
  };

  // ==========================================
  // GENERATE RESPONSE
  // ==========================================

 
  // ==========================================
  // GENERATE RESPONSE
  // ==========================================

  const generateResponse = async () => {
    if (!question.trim()) {
      alert("Please enter a question first.");
      return;
    }

    setGenerating(true);
    setGeneratedResponse("");
    setGenerationError("");

    try {
      const response = await fetch(
        `${API_URL}/generate`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            question: question.trim(),
            model_key: modelKey,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok || !data.success) {
        throw new Error(
          data.message || "Failed to generate response."
        );
      }

      setGeneratedResponse(data.response);

    } catch (error) {
      console.error("Generation error:", error);

      setGenerationError(
        error.message || "Could not connect to the backend."
      );

    } finally {
      setGenerating(false);
    }
  };

  // ==========================================
  // CLEAR TEST
  // ==========================================

  const clearTest = () => {
    setQuestion("");

    setGeneratedResponse("");

    setGenerationError("");
  };

  // ==========================================
  // LOAD EVALUATION RESULTS
  // ==========================================

  const loadEvaluationResults = async () => {
    setEvaluationLoading(true);

    setEvaluationError("");

    try {
      const response = await fetch(
        `${API_URL}/evaluation-results`
      );

      if (!response.ok) {
        throw new Error(
          "Unable to load evaluation results."
        );
      }

      const data = await response.json();

      if (data.success) {
        setEvaluation(
          data.evaluation
        );
      } else {
        setEvaluationError(
          data.message ||
            "Evaluation results were not found."
        );
      }
    } catch (error) {
      console.error(error);

      setEvaluationError(
        "Could not load evaluation results. Make sure evaluation has been completed."
      );
    } finally {
      setEvaluationLoading(false);
    }
  };

  // ==========================================
  // UI
  // ==========================================

  return (
    <div className="app">

      {/* ======================================
          HEADER
      ====================================== */}

      <header className="headeconst generateResponse = asr">

        <div className="logo">
          LLMForge
        </div>

        <div className="subtitle">
          Custom LLM Fine-Tuning Platform
        </div>

      </header>

      <main className="container">

        {/* ======================================
            HERO
        ====================================== */}

        <section className="hero">

          <h1>
            Build Your Custom AI Model
          </h1>

          <p>
            Prepare your dataset, configure
            efficient LLM fine-tuning, train your
            model, test the resulting AI model,
            and evaluate its performance.
          </p>

        </section>

        {/* ======================================
            STEP 01 - DATASET
        ====================================== */}

        <section className="card">

          <div className="step-number">
            01
          </div>

          <h2>
            Upload Dataset
          </h2>

          <p className="description">
            Upload a CSV containing{" "}
            <b>instruction</b> and{" "}
            <b>response</b> columns.
          </p>

          <input
            type="file"
            accept=".csv"
            onChange={handleFileChange}
          />

          {file && (
            <p className="selected-file">
              Selected file:{" "}
              <strong>
                {file.name}
              </strong>
            </p>
          )}

          <button
            onClick={uploadDataset}
            disabled={loading}
          >
            {loading
              ? "Validating..."
              : "Upload & Validate"}
          </button>

        </section>

        {/* ======================================
            DATASET RESULT
        ====================================== */}

        {datasetResult &&
          datasetResult.valid && (

            <section className="card">

              <div className="success">
                ✓ Dataset Valid
              </div>

              <div className="stats">

                <div>
                  <span>
                    File
                  </span>

                  <strong>
                    {datasetResult.filename}
                  </strong>
                </div>

                <div>
                  <span>
                    Total Records
                  </span>

                  <strong>
                    {datasetResult.total_records}
                  </strong>
                </div>

                <div>
                  <span>
                    Training Records
                  </span>

                  <strong>
                    {datasetResult.train_records}
                  </strong>
                </div>

                <div>
                  <span>
                    Testing Records
                  </span>

                  <strong>
                    {datasetResult.test_records}
                  </strong>
                </div>

              </div>

              <h3>
                Dataset Columns
              </h3>

              <div className="columns">

                {datasetResult.columns?.map(
                  (column) => (
                    <span key={column}>
                      {column}
                    </span>
                  )
                )}

              </div>

              <h3>
                Dataset Preview
              </h3>

              <div className="table-wrapper">

                <table>

                  <thead>

                    <tr>

                      <th>
                        Instruction
                      </th>

                      <th>
                        Response
                      </th>

                    </tr>

                  </thead>

                  <tbody>

                    {datasetResult.preview?.map(
                      (row, index) => (

                        <tr key={index}>

                          <td>
                            {row.instruction}
                          </td>

                          <td>
                            {row.response}
                          </td>

                        </tr>

                      )
                    )}

                  </tbody>

                </table>

              </div>

            </section>

          )}

        {/* ======================================
            DATASET ERROR
        ====================================== */}

        {datasetResult &&
          !datasetResult.valid && (

            <section className="card">

              <div className="error">
                ❌ Dataset Validation Failed
              </div>

              <p>
                {datasetResult.message}
              </p>

              {datasetResult.missing_columns &&
                datasetResult.missing_columns.length > 0 && (

                  <p>
                    Missing columns:{" "}

                    <strong>
                      {datasetResult.missing_columns.join(
                        ", "
                      )}
                    </strong>
                  </p>

                )}

            </section>

          )}

        {/* ======================================
            STEP 02 - CONFIGURATION
        ====================================== */}

        {datasetResult?.valid && (

          <section className="card">

            <div className="step-number">
              02
            </div>

            <h2>
              Fine-Tuning Configuration
            </h2>

            <p className="description">
              Select a base model and configure
              parameter-efficient fine-tuning.
            </p>

            <div className="form-grid">

              {/* MODEL */}

              <div className="form-group">

                <label>
                  Base Model
                </label>

                <select
                  value={model}
                  onChange={(e) =>
                    setModel(e.target.value)
                  }
                >

                  <option value="qwen_0_5b">
                    Qwen 2.5 - 0.5B
                  </option>

                </select>

              </div>

              {/* METHOD */}

              <div className="form-group">

                <label>
                  Fine-Tuning Method
                </label>

                <select
                  value={method}
                  onChange={(e) =>
                    setMethod(e.target.value)
                  }
                >

                  <option value="LoRA">
                    LoRA
                  </option>

                </select>

              </div>

              {/* EPOCHS */}

              <div className="form-group">

                <label>
                  Epochs
                </label>

                <input
                  type="number"
                  min="1"
                  max="10"
                  value={epochs}
                  onChange={(e) =>
                    setEpochs(e.target.value)
                  }
                />

              </div>

              {/* LEARNING RATE */}

              <div className="form-group">

                <label>
                  Learning Rate
                </label>

                <input
                  type="number"
                  step="0.0001"
                  value={learningRate}
                  onChange={(e) =>
                    setLearningRate(
                      e.target.value
                    )
                  }
                />

              </div>

              {/* BATCH SIZE */}

              <div className="form-group">

                <label>
                  Batch Size
                </label>

                <select
                  value={batchSize}
                  onChange={(e) =>
                    setBatchSize(e.target.value)
                  }
                >

                  <option value="1">
                    1
                  </option>

                  <option value="2">
                    2
                  </option>

                </select>

                <small>
                  Batch size 2 is recommended
                  for this computer.
                </small>

              </div>

              {/* LORA RANK */}

              <div className="form-group">

                <label>
                  LoRA Rank
                </label>

                <select
                  value={loraRank}
                  onChange={(e) =>
                    setLoraRank(e.target.value)
                  }
                >

                  <option value="4">
                    4
                  </option>

                  <option value="8">
                    8
                  </option>

                  <option value="16">
                    16
                  </option>

                  <option value="32">
                    32
                  </option>

                </select>

              </div>

            </div>

            {/* CONFIG SUMMARY */}

            <div className="config-summary">

              <h3>
                Configuration Summary
              </h3>

              <p>
                <strong>
                  Dataset:
                </strong>{" "}
                {datasetResult.filename}
              </p>

              <p>
                <strong>
                  Model:
                </strong>{" "}
                {model}
              </p>

              <p>
                <strong>
                  Method:
                </strong>{" "}
                {method}
              </p>

              <p>
                <strong>
                  Epochs:
                </strong>{" "}
                {epochs}
              </p>

              <p>
                <strong>
                  Learning Rate:
                </strong>{" "}
                {learningRate}
              </p>

              <p>
                <strong>
                  Batch Size:
                </strong>{" "}
                {batchSize}
              </p>

              <p>
                <strong>
                  LoRA Rank:
                </strong>{" "}
                {loraRank}
              </p>

            </div>

            {/* SAVE CONFIGURATION */}

            <button
              className="save-button"
              onClick={saveConfiguration}
              disabled={configLoading}
            >

              {configLoading
                ? "Saving Configuration..."
                : "Save Fine-Tuning Configuration"}

            </button>

            {configSaved && (

              <div className="success configuration-success">
                ✓ Fine-tuning configuration
                saved successfully.
              </div>

            )}

            {/* ==================================
                GOOGLE COLAB TRAINING
            ================================== */}

            
            <div className="training-section">
             <h3>Train in Google Colab</h3>

            <p className="description">
              Prepare your training package and download it
              to use with Google Colab.
            </p>

            <button
              onClick={startTraining}
              disabled={!configSaved || colabLoading}
          >
            {colabLoading
              ? "Preparing Training Package..."
              : "Prepare Colab Training"}
            </button>

            {trainingMessage && (
              <div className="training-status">
                {trainingMessage}
              </div>
            )}
            {colabProgress && (
              <div className="training-status">
                <h4>Colab Training Progress</h4>

                <p>Status: {colabProgress.status}</p>

                <p>
                  Epoch: {colabProgress.epoch} / {colabProgress.total_epochs}
                </p>

                <p>
                  Step: {colabProgress.step} / {colabProgress.total_steps}
                </p>

                <p>
                  Loss: {colabProgress.loss ?? "Waiting for training"}
                </p>

                <p>{colabProgress.message}</p>

                <progress
                  value={colabProgress.total_steps > 0
                    ? colabProgress.step
                    : 0}
                  max={colabProgress.total_steps || 1}
                  style={{ width: "100%" }}
                />
              </div>
            )}

            {colabDownloadUrl && (
              <div className="training-status">
                <a href={colabDownloadUrl} download>
                  Download Colab Training Package
                </a>
              </div>
            )}
          </div>


          </section>

        )}

        {/* ======================================
            STEP 03 - MODEL TESTING
        ====================================== */}

        {datasetResult?.valid && (

          <section className="card">

            <div className="step-number">
              03
            </div>

            <h2>
              Test Your Fine-Tuned Model
            </h2>

            <p className="description">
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

            <div className="form-group test-input">

              <label>
                Ask your model a question
              </label>

              <textarea
                rows="5"
                value={question}
                onChange={(e) =>
                  setQuestion(e.target.value)
                }
                placeholder="Example: How can I return a product?"
                disabled={generating || training}
              />

            </div>

            <div className="test-buttons">

              <button
                onClick={generateResponse}
                disabled={
                  generating ||
                  training ||
                  !question.trim()
                }
              >

                {generating
                  ? "Generating Response..."
                  : "Generate Response"}

              </button>

              <button
                className="clear-button"
                onClick={clearTest}
                disabled={generating}
              >
                Clear
              </button>

            </div>

            {generationError && (

              <div className="error">
                ❌ {generationError}
              </div>

            )}

            {generatedResponse && (

              <div className="response-box">

                <h3>
                  Model Response
                </h3>

                <p>
                  {generatedResponse}
                </p>

              </div>

            )}

          </section>

        )}

        {/* ======================================
            STEP 04 - MODEL EVALUATION
        ====================================== */}

        {datasetResult?.valid && (

          <section className="card evaluation-card">

            <div className="step-number">
              04
            </div>

            <h2>
              Model Evaluation
            </h2>

            <p className="description">
              View the evaluation results of the
              fine-tuned model against
              the available evaluation dataset.
            </p>

            <button
              className="evaluation-button"
              onClick={
                loadEvaluationResults
              }
              disabled={evaluationLoading}
            >

              {evaluationLoading
                ? "Loading Evaluation..."
                : "Load Evaluation Results"}

            </button>

            {/* EVALUATION ERROR */}

            {evaluationError && (

              <div className="error evaluation-error">

                ❌ {evaluationError}

              </div>

            )}

            {/* EVALUATION RESULTS */}

            {evaluation && (

              <div className="evaluation-results">

                {/* --------------------------------
                    SUMMARY
                --------------------------------- */}

                <h3>
                  Evaluation Summary
                </h3>

                <div className="evaluation-stats">

                  <div className="evaluation-stat">

                    <span>
                      Model
                    </span>

                    <strong>
                      {evaluation.model}
                    </strong>

                  </div>

                  <div className="evaluation-stat">

                    <span>
                      Method
                    </span>

                    <strong>
                      {evaluation.method}
                    </strong>

                  </div>

                  <div className="evaluation-stat">

                    <span>
                      Dataset
                    </span>

                    <strong>
                      {evaluation.dataset}
                    </strong>

                  </div>

                  <div className="evaluation-stat">

                    <span>
                      Records
                    </span>

                    <strong>
                      {evaluation.total_records}
                    </strong>

                  </div>

                  <div className="evaluation-stat">

                    <span>
                      Exact Match
                    </span>

                    <strong>
                      {(
                        Number(
                          evaluation.exact_match_accuracy
                        ) * 100
                      ).toFixed(2)}
                      %
                    </strong>

                  </div>

                  <div className="evaluation-stat">

                    <span>
                      Average Token F1
                    </span>

                    <strong>
                      {(evaluation.average_token_f1 * 100).toFixed(2)}%
                    </strong>

                  </div>

                  <div className="evaluation-stat">

                    <span>
                      Exact Matches
                    </span>

                    <strong>
                      {(evaluation.exact_match_accuracy * 100).toFixed(2)}%
                    </strong>

                  </div>

                  <div className="evaluation-stat">

                    <span>
                      Average Words
                    </span>

                    <strong>
                      {Number(
                        evaluation.average_generated_words
                      ).toFixed(2)}
                    </strong>

                  </div>

                </div>

                {/* --------------------------------
                    EVALUATION EXPLANATION
                --------------------------------- */}

                <div className="evaluation-note">

                  <strong>
                    Evaluation Metrics
                  </strong>

                  <p>
                    <b>Exact Match</b> measures
                    whether the generated response
                    matches the expected response
                    after text normalization.
                  </p>

                  <p>
                    <b>Token F1</b> measures the
                    overlap between the generated
                    response and the expected
                    response.
                  </p>

                </div>

                {/* --------------------------------
                    PER-RECORD RESULTS
                --------------------------------- */}

                <h3>
                  Detailed Evaluation
                </h3>

                <div className="table-wrapper">

                  <table className="evaluation-table">

                    <thead>

                      <tr>

                        <th>
                          #
                        </th>

                        <th>
                          Instruction
                        </th>

                        <th>
                          Expected Response
                        </th>

                        <th>
                          Generated Response
                        </th>

                        <th>
                          Exact Match
                        </th>

                        <th>
                          Token F1
                        </th>

                      </tr>

                    </thead>

                    <tbody>

                      {evaluation.results?.map(
                        (result,index) => (

                          <tr key={index}>

                            <td>
                              {index + 1}
                            </td>

                            <td>
                              {result.instruction}
                            </td>

                            <td>
                              {result.expected_response}
                            </td>

                            <td>
                              {result.generated_response}
                            </td>

                            <td>

                              {result.exact_match
                                ? "✓ Yes"
                                : "✗ No"}

                            </td>

                            <td>

                              {(
                                Number(
                                  result.token_f1
                                ) * 100
                              ).toFixed(2)}
                              %

                            </td>

                          </tr>

                        )
                      )}

                    </tbody>

                  </table>

                </div>

              </div>

            )}

          </section>

        )}

      </main>

      {/* ======================================
          FOOTER
      ====================================== */}

      <footer>
        LLMForge • Custom LLM Fine-Tuning Platform
      </footer>

    </div>
  );
}

export default App;
