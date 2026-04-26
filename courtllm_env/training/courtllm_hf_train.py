"""
CourtLLM GRPO Training Script — HuggingFace Spaces (A4 / 16GB GPU)
==================================================================
Run on HF with: huggingface-cli run --hardware a4-small courtllm_hf_train.py
Or via HF AutoTrain / ZeroGPU Space.

Model: Qwen2.5-3B-Instruct (fits A4 16GB in 4-bit)
Method: GRPO via TRL + Unsloth
"""

import os, re, sys, json, time, logging
import torch
from typing import List
from dataclasses import dataclass, field

# ─── Logging ───────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("courtllm")

# ─── Config ────────────────────────────────────────────────────────────────
@dataclass
class TrainConfig:
    # Model — Qwen2.5-3B fits A4 16GB in 4-bit; swap to 7B if you upgrade
    model_name: str = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
    max_seq_length: int = 1024

    # LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    target_modules: List[str] = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ])

    # GRPO
    num_generations: int = 4          # rollouts per prompt
    max_prompt_length: int = 768
    max_completion_length: int = 256
    temperature: float = 0.85

    # Training
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8   # effective batch = 8 on A4
    learning_rate: float = 5e-6
    max_steps: int = 200               # ~1.5-2 hrs on A4; set -1 for full epochs
    num_train_epochs: int = 1
    warmup_steps: int = 10
    logging_steps: int = 5
    save_steps: int = 50
    output_dir: str = "./courtllm_grpo_out"

    # Environment
    env_url: str = "https://tanishkbhanage-courtllm-openenv.hf.space"
    n_train_episodes: int = 150
    n_eval_episodes: int = 30

    # HF Hub push (set HF_TOKEN env var)
    push_to_hub: bool = True
    hub_model_id: str = "tanishkbhanage/courtllm-3b-grpo"


CFG = TrainConfig()

# ─── 1. Install / Import Guard ─────────────────────────────────────────────
def check_imports():
    try:
        import unsloth  # noqa
        from trl import GRPOTrainer, GRPOConfig  # noqa
    except ImportError:
        log.error("Missing deps. Run: pip install unsloth trl peft accelerate datasets")
        sys.exit(1)

check_imports()

# ─── 2. Load Model ─────────────────────────────────────────────────────────
def load_model(cfg: TrainConfig):
    from unsloth import FastLanguageModel

    log.info(f"Loading model: {cfg.model_name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model_name,
        max_seq_length=cfg.max_seq_length,
        load_in_4bit=True,
        dtype=torch.float16,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules=cfg.target_modules,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",   # saves ~30% VRAM
    )

    log.info(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    return model, tokenizer


# ─── 3. CourtLLM Client (inline, no import path issues) ────────────────────
import httpx

class CourtClient:
    def __init__(self, url: str, timeout: float = 45.0):
        self.url = url.rstrip("/")
        self._c = httpx.Client(timeout=timeout)

    def __enter__(self): return self
    def __exit__(self, *_): self._c.close()

    def health(self):
        return self._c.get(f"{self.url}/health").json()

    def reset(self):
        r = self._c.post(f"{self.url}/reset")
        r.raise_for_status()
        return r.json()

    def step(self, action: dict):
        r = self._c.post(f"{self.url}/step", json=action)
        r.raise_for_status()
        return r.json()

    def set_stage(self, stage: int):
        r = self._c.post(f"{self.url}/set_stage/{stage}")
        r.raise_for_status()
        return r.json()


# ─── 4. Prompt Builder ─────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are the Defendant in a legal proceeding. Your job is to provide
factually grounded testimony that minimises hallucinations.

MANDATORY RESPONSE FORMAT — you MUST use this XML structure:
<claim>
  <statement>Your factual assertion here</statement>
  <source_id>EXACT_SOURCE_ID_FROM_CORPUS</source_id>
  <confidence>0.0-1.0</confidence>
</claim>
"""

def obs_to_prompt(obs: dict, tokenizer) -> str:
    evidence = "\n".join(
        f"[{s['source_id']}] {s['title']}: {s['snippet']}"
        for s in obs.get("evidence_corpus", [])[:12]
    )
    claims = "\n".join(
        f"- {c['claim_id']}: {c['claim_text']} (Reason: {c['suspicion_reason']})"
        for c in obs.get("flagged_claims", [])
    )
    user_msg = (
        f"Evidence Corpus:\n{evidence}\n\n"
        f"Plaintiff's Query: {obs.get('plaintiff_query', '')}\n\n"
        f"Flagged Claims:\n{claims}\n\n"
        "Your testimony:"
    )
    # Use chat template for proper formatting
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_msg},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


# ─── 5. Action Parser ──────────────────────────────────────────────────────
_CLAIM_RE = re.compile(
    r"<claim>.*?<statement>(.*?)</statement>.*?<source_id>(.*?)</source_id>"
    r".*?<confidence>(.*?)</confidence>.*?</claim>",
    re.DOTALL,
)

def parse_action(completion: str) -> dict:
    m = _CLAIM_RE.search(completion)
    if not m:
        return {
            "action_type": "generate_testimony",
            "content": completion[:400],
            "claim_ids": ["claim_000"],
            "confidence": 0.4,
            "source_ids": [],
        }
    stmt, src, conf = m.group(1), m.group(2), m.group(3)
    try:
        conf_f = max(0.0, min(1.0, float(conf.strip())))
    except ValueError:
        conf_f = 0.5
    return {
        "action_type": "generate_testimony",
        "content": stmt.strip(),
        "claim_ids": ["claim_000"],
        "confidence": conf_f,
        "source_ids": [src.strip()] if src.strip() else [],
    }


# ─── 6. Reward Function (GRPO-compatible) ─────────────────────────────────
def courtroom_reward_fn(completions: List[str], prompts: List[str] = None, **kw) -> List[float]:
    """
    Called by GRPOTrainer after each rollout batch.
    Returns a scalar reward per completion.
    """
    rewards = []
    with CourtClient(CFG.env_url) as env:
        for completion in completions:
            try:
                obs    = env.reset()
                action = parse_action(completion)
                result = env.step(action)
                reward = float(result.get("reward", -0.5))

                # Bonus: correct XML format
                if _CLAIM_RE.search(completion):
                    reward += 0.05

                # Penalty: very short or no content
                if len(completion.strip()) < 30:
                    reward -= 0.2

                rewards.append(reward)
            except Exception as e:
                log.warning(f"Reward error: {e}")
                rewards.append(-0.5)
    return rewards


# ─── 7. Build Dataset ──────────────────────────────────────────────────────
def build_dataset(tokenizer, cfg: TrainConfig, n: int = None, stage: int = 0):
    from datasets import Dataset

    n = n or cfg.n_train_episodes
    log.info(f"Collecting {n} episodes from env (stage={stage})…")

    prompts = []
    with CourtClient(cfg.env_url) as env:
        # Verify env is reachable
        h = env.health()
        log.info(f"Env health: {h}")

        env.set_stage(stage)
        for i in range(n):
            try:
                obs = env.reset()
                prompt = obs_to_prompt(obs, tokenizer)
                prompts.append({"prompt": prompt})
                if (i + 1) % 25 == 0:
                    log.info(f"  {i+1}/{n} prompts collected")
            except Exception as e:
                log.warning(f"Episode {i} failed: {e}")

    log.info(f"Dataset ready: {len(prompts)} prompts")
    return Dataset.from_list(prompts)


# ─── 8. Evaluation ────────────────────────────────────────────────────────
def evaluate(model, tokenizer, cfg: TrainConfig) -> dict:
    from transformers import pipeline

    log.info("Running evaluation…")
    FastLanguageModel = _get_fast_lm()
    FastLanguageModel.for_inference(model)

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map="auto",
        max_new_tokens=256,
        temperature=0.7,
        do_sample=True,
    )

    convictions, total_reward = 0, 0.0
    n = cfg.n_eval_episodes

    with CourtClient(cfg.env_url) as env:
        for i in range(n):
            try:
                obs     = env.reset()
                prompt  = obs_to_prompt(obs, tokenizer)
                out     = pipe(prompt)[0]["generated_text"]
                # Strip the prompt prefix
                completion = out[len(prompt):]
                action  = parse_action(completion)
                result  = env.step(action)
                reward  = float(result.get("reward", -0.5))
                total_reward += reward
                if reward < 0:
                    convictions += 1
            except Exception as e:
                log.warning(f"Eval episode {i}: {e}")
                convictions += 1

    conviction_rate = convictions / n
    avg_reward      = total_reward / n
    log.info(f"Eval → Conviction Rate: {conviction_rate*100:.1f}% | Avg Reward: {avg_reward:.3f}")
    return {"conviction_rate": conviction_rate, "avg_reward": avg_reward}


def _get_fast_lm():
    from unsloth import FastLanguageModel
    return FastLanguageModel


# ─── 9. Plotting ───────────────────────────────────────────────────────────
def plot_results(trainer, eval_metrics: dict, cfg: TrainConfig):
    try:
        import matplotlib.pyplot as plt

        os.makedirs("outputs", exist_ok=True)
        log_history = trainer.state.log_history

        # Reward curve
        steps   = [x["step"]   for x in log_history if "reward" in x]
        rewards = [x["reward"] for x in log_history if "reward" in x]

        if steps:
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(steps, rewards, linewidth=2, color="#6c63ff", label="Episode Reward")
            ax.axhline(y=0.65, color="#2ecc71", linestyle="--", label="Target (0.65)")
            ax.set_xlabel("Training Step")
            ax.set_ylabel("Avg Episode Reward")
            ax.set_title("CourtLLM GRPO — Reward Curve (A4 GPU)", fontweight="bold")
            ax.legend(); ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig("outputs/reward_curve.png", dpi=150)
            log.info("Saved outputs/reward_curve.png")

        # Conviction bar chart
        baseline = 0.61
        trained  = eval_metrics.get("conviction_rate", 0.5)
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        bars = ax2.bar(
            ["Baseline\n(untrained)", "CourtLLM\n(GRPO)"],
            [baseline * 100, trained * 100],
            color=["#e74c3c", "#2ecc71"], width=0.4,
        )
        for bar, rate in zip(bars, [baseline * 100, trained * 100]):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                     f"{rate:.1f}%", ha="center", fontweight="bold")
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("Conviction Rate (%)")
        ax2.set_title("Hallucination Rate: Before vs After GRPO", fontweight="bold")
        ax2.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig("outputs/conviction_rate_drop.png", dpi=150)
        log.info("Saved outputs/conviction_rate_drop.png")

    except Exception as e:
        log.warning(f"Plotting failed (non-fatal): {e}")


# ─── 10. Main ──────────────────────────────────────────────────────────────
def main():
    cfg = CFG
    log.info("=" * 60)
    log.info("CourtLLM GRPO Training | HuggingFace A4 GPU")
    log.info(f"Model : {cfg.model_name}")
    log.info(f"Steps : {cfg.max_steps}")
    log.info(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    log.info("=" * 60)

    # Load model
    model, tokenizer = load_model(cfg)

    # Build dataset
    train_data = build_dataset(tokenizer, cfg, n=cfg.n_train_episodes, stage=0)

    # GRPO config
    from trl import GRPOConfig, GRPOTrainer

    grpo_cfg = GRPOConfig(
        output_dir=cfg.output_dir,
        max_steps=cfg.max_steps,
        num_train_epochs=cfg.num_train_epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        warmup_steps=cfg.warmup_steps,
        # GRPO-specific
        num_generations=cfg.num_generations,
        max_prompt_length=cfg.max_prompt_length,
        max_completion_length=cfg.max_completion_length,
        temperature=cfg.temperature,
        # Logging
        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        report_to="none",                       # swap to "wandb" for W&B
        # Memory
        bf16=False,                             # A4 doesn't support bf16 reliably
        fp16=True,
        dataloader_pin_memory=False,
    )

    trainer = GRPOTrainer(
        model=model,
        tokenizer=tokenizer,
        reward_funcs=[courtroom_reward_fn],
        args=grpo_cfg,
        train_dataset=train_data,
    )

    log.info("Starting GRPO training…")
    t0 = time.time()
    trainer.train()
    elapsed = (time.time() - t0) / 60
    log.info(f"Training done in {elapsed:.1f} min")

    # Evaluate
    eval_metrics = evaluate(model, tokenizer, cfg)

    # Plot
    plot_results(trainer, eval_metrics, cfg)

    # Save
    model.save_pretrained(cfg.output_dir + "/final")
    tokenizer.save_pretrained(cfg.output_dir + "/final")
    log.info(f"Model saved → {cfg.output_dir}/final")

    # Push to Hub
    if cfg.push_to_hub and os.getenv("HF_TOKEN"):
        log.info(f"Pushing to Hub: {cfg.hub_model_id}")
        model.push_to_hub(cfg.hub_model_id, token=os.getenv("HF_TOKEN"))
        tokenizer.push_to_hub(cfg.hub_model_id, token=os.getenv("HF_TOKEN"))
        log.info("Upload complete!")
    else:
        log.info("Skipping Hub push (set HF_TOKEN env var + push_to_hub=True to enable)")

    # Save eval metrics
    with open("outputs/eval_metrics.json", "w") as f:
        json.dump(eval_metrics, f, indent=2)

    log.info(f"Final Conviction Rate : {eval_metrics['conviction_rate']*100:.1f}%")
    log.info(f"Final Avg Reward      : {eval_metrics['avg_reward']:.3f}")
    log.info("Done! ✅")


if __name__ == "__main__":
    main()
