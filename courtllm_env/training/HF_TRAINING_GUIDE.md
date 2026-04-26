# ⚖️ CourtLLM GRPO Training — HuggingFace A4 GPU Guide

> **Hardware target:** A4 / A10G / T4 (16 GB VRAM) — HF Pro $30/mo subscription  
> **Script:** `courtllm_hf_train.py`  
> **Method:** GRPO via TRL + Unsloth 4-bit (Qwen2.5-3B)

---

## 1. Prerequisites

| What | Where |
|------|-------|
| HF Pro account ($30/mo) | huggingface.co/pricing |
| `HF_TOKEN` (write scope) | huggingface.co/settings/tokens |
| CourtLLM Space running | mishatul-courtllm-openenv.hf.space |

---

## 2. Option A — HuggingFace Spaces (ZeroGPU / Persistent GPU) ⭐ Recommended

### Step 1 — Create a new Space

```
huggingface.co → New Space
  SDK        : Gradio (or Static)
  Hardware   : A4 Small  (or A10G if available)
  Visibility : Private
```

### Step 2 — Upload files to the Space repo

```bash
# Clone your new Space locally
git clone https://huggingface.co/spaces/YOUR_USERNAME/courtllm-trainer
cd courtllm-trainer

# Copy training files
cp path/to/courtllm_hf_train.py .
cp path/to/requirements-training.txt requirements.txt
```

### Step 3 — Add a `Dockerfile` (for persistent GPU Spaces)

```dockerfile
FROM python:3.10-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY courtllm_hf_train.py .
CMD ["python", "courtllm_hf_train.py"]
```

### Step 4 — Set Secrets in Space settings

```
Settings → Repository secrets
  HF_TOKEN = hf_xxxxxxxxxxxxxxxxxxxx   (your write token)
```

### Step 5 — Push and run

```bash
git add .
git commit -m "add courtllm grpo trainer"
git push
```

The Space will auto-start training. Logs appear in the Space's **Logs** tab.

---

## 3. Option B — HF Notebook (JupyterLab GPU)

1. Go to [huggingface.co/spaces](https://huggingface.co/spaces) → **New Space → JupyterLab**
2. Set hardware to **A4 Small** (or T4 on free tier for testing)
3. Open a terminal inside JupyterLab:

```bash
# Install deps
pip install unsloth trl peft accelerate bitsandbytes datasets \
            httpx matplotlib seaborn wandb

# Set your HF token
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxx

# Edit hub_model_id in the script first!
# Change: hub_model_id = "YOUR_HF_USERNAME/courtllm-3b-grpo"

# Run
python courtllm_hf_train.py
```

---

## 4. Option C — HF AutoTrain (No-code, experimental)

> Use only if you have a pre-made dataset. GRPO with live env rewards is not
> fully supported in AutoTrain UI — use Options A or B instead.

---

## 5. Before Running — Edit These 3 Lines

Open `courtllm_hf_train.py` and update:

```python
# Line ~40
hub_model_id: str = "YOUR_HF_USERNAME/courtllm-3b-grpo"  # ← your HF username

# Line ~34 (optional — upgrade model if you have A100)
model_name: str = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"  # 7B for A100

# Line ~46 (tune for your GPU tier)
max_steps: int = 200   # 200 steps ≈ 1.5-2 hrs on A4
```

---

## 6. GPU VRAM Reference

| GPU | VRAM | Recommended Model | Max Steps |
|-----|------|-------------------|-----------|
| T4 (free) | 15 GB | Qwen2.5-0.5B 4-bit | 100 |
| A4 Small ($30/mo) | 16 GB | **Qwen2.5-3B 4-bit** ✅ | 200 |
| A10G | 24 GB | Qwen2.5-7B 4-bit | 300 |
| A100 | 80 GB | Qwen2.5-7B full | full epochs |

---

## 7. What the Script Does

```
1. Loads Qwen2.5-3B-Instruct with Unsloth 4-bit quantization
2. Adds LoRA adapters (r=16, targets all proj layers)
3. Pings CourtLLM env at mishatul-courtllm-openenv.hf.space
4. Collects 150 prompts from env resets (curriculum stage 0)
5. Runs GRPO for 200 steps (~1.5-2 hrs on A4)
   - Each step: 4 rollouts per prompt → reward via env.step()
   - Reward bonuses: +0.05 for correct XML format
   - Reward penalty: -0.2 for empty/very short outputs
6. Evaluates on 30 held-out cases → conviction rate + avg reward
7. Saves reward curve + conviction bar chart to ./outputs/
8. Pushes LoRA adapter to HF Hub (if HF_TOKEN set)
```

---

## 8. Expected Outputs

```
courtllm_grpo_out/
  final/               ← LoRA adapter weights
  checkpoint-100/
  checkpoint-200/

outputs/
  reward_curve.png         ← training reward over steps
  conviction_rate_drop.png ← baseline vs trained bar chart
  eval_metrics.json        ← {"conviction_rate": 0.35, "avg_reward": 0.72}
```

---

## 9. After Training

### Push model to Hub (if not auto-pushed)
```python
from huggingface_hub import HfApi
api = HfApi()
api.upload_folder(
    folder_path="courtllm_grpo_out/final",
    repo_id="YOUR_USERNAME/courtllm-3b-grpo",
    repo_type="model",
    token="hf_xxx"
)
```

### Load trained model later
```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    "YOUR_USERNAME/courtllm-3b-grpo",
    max_seq_length=1024,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
```

---

## 10. Troubleshooting

| Error | Fix |
|-------|-----|
| `CUDA out of memory` | Reduce `num_generations` to 2, or switch to 0.5B model |
| `Connection error to env` | Check `mishatul-courtllm-openenv.hf.space` is live |
| `unsloth not found` | `pip install unsloth` (needs CUDA, won't install on CPU-only) |
| `reward all -0.5` | Env `/step` endpoint returning errors — check Space logs |
| Training very slow | Reduce `max_prompt_length` to 512 |
