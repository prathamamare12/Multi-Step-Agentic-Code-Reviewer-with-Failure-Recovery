# Multi-Step Agentic Code Reviewer with Failure Recovery

A production-ready Python & Streamlit developer tool for reviewing unified Git diffs using **open-source coding LLMs** (zero OpenAI or Gemini API keys required) paired with a **deterministic AST/Regex fallback engine** and strict **Pydantic v2** validation.

## Architecture

1. **Unified Diff Parser & Hunk-Aware Chunker (`src/diff_parser.py`)**  
   Parses `git diff` patches and annotates every new/context line with `[L#]` line anchors so findings map deterministically to exact file lines.
2. **4-Step Agentic Orchestrator (`src/reviewer_agent.py`)**  
   Executes four sequential review passes over each diff chunk:
   - **Step 1:** Security Audit
   - **Step 2:** Error Handling & Edge Cases
   - **Step 3:** Missing Tests & Verification
   - **Step 4:** Code Quality & Suggestions
3. **Failure Recovery Loop (`src/local_oss_llm.py` + `src/fallback_analyzer.py`)**  
   - Repairs minor JSON formatting issues (markdown fences, trailing commas).
   - Retries invalid or schema-failing LLM outputs up to `max_retries`.
   - Gracefully falls back to the deterministic **AST + Regex static analyzer** if no local/HF model is loaded or retries are exhausted, recording full telemetry (`RecoveryEvent`, `StepTelemetry`).
4. **Historical Benchmark Evaluator (`src/benchmark.py`)**  
   Evaluates TP, FP, FN, Precision, Recall, F1, Fallback Rate, and Latency against a curated dataset of historical bug-fix commits.

---

## Setup & Installation

```bash
pip install -r requirements.txt
```

*(Optional, for CUDA 4-bit NF4 quantization)*:
```bash
pip install bitsandbytes
```

---

## Downloading Open-Source Coding Models Locally

Use `download_oss_model.py` to download open-weight models into `./models/<model-name>` via `huggingface_hub`:

```bash
# Recommended lightweight model (~3 GB)
python download_oss_model.py --model Qwen/Qwen2.5-Coder-1.5B-Instruct

# Higher-capacity model (for GPUs with >= 8 GB VRAM using 4-bit NF4)
python download_oss_model.py --model Qwen/Qwen2.5-Coder-7B-Instruct
```

No API keys are required. Once downloaded, `app.py` automatically detects models inside `./models/`.

---

## Running Locally

```bash
streamlit run app.py
```

### Testing

```bash
pytest -v
```

---

## Streamlit Community Cloud / Docker Deployment

- **Streamlit Community Cloud:** Push this repository to GitHub and deploy `app.py`. When running on CPU-only cloud instances without GPU/model weights, use **Static Fallback** mode (default) or point to a lightweight HF model ID.
- **Docker:**
  ```dockerfile
  FROM python:3.11-slim
  WORKDIR /app
  COPY requirements.txt .
  RUN pip install --no-cache-dir -r requirements.txt
  COPY . .
  EXPOSE 8501
  CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
  ```
