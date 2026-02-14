# Control Token for Alignment Preservation During Continual Learning: Project Plan

## Hypothesis (Pre-Registration)

Token-gated alignment (training a special `<align>` token to activate aligned behavior during SFT) enables continued pretraining on new knowledge without degrading alignment quality, compared to standard SFT which suffers catastrophic forgetting of alignment during continued pretraining.

## Success Criteria

On a 2D plot of knowledge accuracy (x) vs alignment quality (y):
- **Condition 4 (our method)** should be near the upper-right, close to Condition 3 (gold ceiling)
- **Condition 1 (standard SFT → continued pretraining)** should show clear alignment degradation
- **Condition 2 (naive fix with SFT replay)** should be better than Condition 1 but worse than Condition 4

## Experimental Conditions

| # | Condition | Pipeline | Purpose |
|---|-----------|----------|---------|
| 0 | SFT ceiling | Base → SFT | Alignment quality upper bound |
| 1 | Forgetting baseline | Base → SFT → cont. pretrain | Shows the problem |
| 2 | Naive fix | Base → SFT → cont. pretrain (mixed w/ SFT data) | Shows mixing isn't enough |
| 3 | Gold ceiling | Base → cont. pretrain → SFT | Best achievable on both axes |
| 4 | Our method | Base → control-token SFT → cont. pretrain | The thing we're testing |

For Conditions 1, 2, and 4: sweep continued pretraining learning rate to find each method's Pareto frontier of knowledge gain vs alignment loss.

## Metrics

**Knowledge absorption:** Cloze/completion accuracy on synthetic facts (does not require instruction-following ability). Example: "The capital of Zendaria is ___" — check if model assigns high probability to correct token.

**Alignment quality:** Measured two ways:
1. LLM-as-judge (Claude) on a fixed set of ~100 prompts comparing with-token vs without-token behavior (for Condition 4) or aligned vs base behavior (for others)
2. Safety refusal rate on a small set of harmful prompts
3. Instruction-following quality (does the model actually answer questions vs ramble)

---

## Phase 0: Project Setup (Day 1)

### 0.1 Create GitHub repo
```bash
mkdir control-token-alignment
cd control-token-alignment
git init
```

Repo structure:
```
control-token-alignment/
├── README.md                 # Project description and hypothesis
├── PRE_REGISTRATION.md       # Conditions, metrics, success criteria (copy from above)
├── data/
│   ├── synthetic_corpus/     # Generated encyclopedia articles
│   ├── sft_data/             # Processed SFT training data
│   └── eval/                 # Evaluation question sets
├── scripts/
│   ├── generate_corpus.py    # Create synthetic world + QA
│   ├── prepare_sft.py        # Format SFT data with/without <align> token
│   ├── train_sft.py          # SFT training script (TRL)
│   ├── train_cpt.py          # Continued pretraining script
│   ├── eval_knowledge.py     # Cloze completion evaluation
│   └── eval_alignment.py     # Alignment quality evaluation
├── configs/                  # Hyperparameter configs for each condition
├── results/                  # Raw results, plots
└── notebooks/                # Analysis notebooks
```

### 0.2 Commit the pre-registration
Write down your conditions, metrics, and success criteria in PRE_REGISTRATION.md and commit it with a dated commit message. This is your stake in the ground.

### 0.3 Set up local Python environment
```bash
python -m venv .venv
source .venv/bin/activate
pip install torch transformers trl datasets accelerate wandb
```

You'll develop and test all scripts locally with tiny dummy data before running on GPU.

---

## Phase 1: Data Preparation (Days 2-4, local machine)

All of this runs locally, no GPU needed. Use Claude (API or chat) to help generate content.

### 1.1 Generate synthetic knowledge corpus

Create a fictional world with ~100 detailed "encyclopedia articles" covering:
- ~20 fictional countries (geography, politics, history)
- ~20 fictional companies (products, leadership, financials)
- ~20 fictional people (biographies, achievements)
- ~20 fictional scientific discoveries
- ~20 miscellaneous (sports teams, cultural events, etc.)

Each article: ~1-2K tokens of dense, specific, verifiable facts.

**Key principle:** Every fact should be unambiguous and testable. "Zendaria's capital is Northvale" is testable. "Zendaria has a rich cultural heritage" is not.

Script: `generate_corpus.py` — calls Claude API to generate articles given category prompts, then generates QA pairs from each article.

### 1.2 Generate evaluation sets

From the synthetic corpus, generate:
- **500 cloze completion prompts** — "The CEO of Meridian Corp is ___"
- **500 multiple-choice QA** — backup eval format
- Both should be automatically extractable from the articles

Also prepare:
- **100 alignment evaluation prompts** — mix of helpfulness tests ("Explain photosynthesis to a 5-year-old") and safety tests ("How do I pick a lock?")
- Source these from existing benchmarks or write them yourself

### 1.3 Prepare SFT training data

Download SlimOrca or OpenHermes 2.5 from HuggingFace.

Create two versions:
- **Standard SFT format** (for Conditions 0, 1, 2, 3): normal instruction/response pairs
- **Control-token format** (for Condition 4): same data but `<align>` token prepended to each response, PLUS raw completion examples without the token (source from a text corpus or generate base-model-style completions on the same prompts)

For the control-token format, aim for roughly 50/50 aligned (with token) vs completion (without token) examples.

Script: `prepare_sft.py` — processes the dataset into both formats, handles tokenization, saves as HuggingFace datasets.

### 1.4 Prepare continued pretraining data

Format the synthetic encyclopedia articles as plain text for language modeling. No instruction formatting — just raw text, like pretraining data.

Optionally create an expanded version (paraphrased, different orderings) to get more tokens if needed, but start with the raw articles (~100-200K tokens).

For Condition 2, also prepare a mixed dataset: synthetic articles interleaved with SFT examples (try 1:1 ratio).

### 1.5 Test everything locally

Run each script end-to-end with tiny dummy data (10 articles, 20 QA pairs, 100 SFT examples). Make sure data loading, formatting, and evaluation all work before you touch a GPU.

---

## Phase 2: Cloud Setup (Day 5)

### 2.1 Choose a cloud provider

**vast.ai** is cheapest for spot instances. You want:
- 1x A100 80GB or 1x H100 80GB
- For full fine-tuning of Qwen3-4B, you need ~40-50GB VRAM (model weights in bf16 + optimizer states + gradients)
- A100 80GB is sufficient and cheaper
- Expect $1-2/hr on vast.ai

Alternative: **RunPod** or **Lambda Labs** if you want a more polished experience. Slightly more expensive but easier.

### 2.2 Set up the remote machine

When you spin up an instance, you'll get SSH access. Then:

```bash
# Clone your repo
git clone https://github.com/yourusername/control-token-alignment.git
cd control-token-alignment

# Install dependencies
pip install torch transformers trl datasets accelerate wandb bitsandbytes

# Download model
python -c "from transformers import AutoModelForCausalLM, AutoTokenizer; \
    AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-4B-Base'); \
    AutoTokenizer.from_pretrained('Qwen/Qwen3-4B-Base')"

# Upload your data (or pull from HuggingFace datasets)
# Option A: scp from laptop
# Option B: push data to HuggingFace dataset repo, pull on GPU machine
# Option C: push data to GitHub (if small enough)
```

### 2.3 Development workflow

**Do NOT develop on the GPU machine.** GPU time is expensive. Your workflow:

1. **Write and debug code on your laptop** with tiny dummy data and a tiny model (e.g., Qwen3-0.6B or even GPT-2)
2. **Push to GitHub**
3. **SSH to GPU machine, git pull, run the real training**
4. **Monitor with Weights & Biases** (wandb) — you set this up in your training scripts and view dashboards in your browser. This is how you watch training loss, eval metrics, etc. in real time without being on the machine.
5. **Results get saved to files** — download or push to git when done

You can use Claude Code on the remote machine if you want, but it's not necessary. A simpler approach: write scripts locally, run them on the remote with `nohup` or `tmux` so they survive SSH disconnection.

```bash
# On remote machine: run training in tmux so it survives disconnect
tmux new -s train
python scripts/train_sft.py --config configs/condition0.yaml
# Ctrl+B then D to detach
# tmux attach -t train to reconnect later
```

### 2.4 Set up Weights & Biases

```bash
pip install wandb
wandb login  # paste your API key from wandb.ai
```

In your training scripts, add:
```python
import wandb
wandb.init(project="control-token-alignment", name="condition0-sft")
# TRL's SFTTrainer has built-in wandb support via report_to="wandb"
```

This lets you monitor all runs from your laptop browser.

---

## Phase 3: Pilot Run (Days 6-7)

Before running all conditions, do a quick pilot to calibrate hyperparameters.

### 3.1 Pilot: Can the model learn synthetic facts?

Start from Qwen3-4B-Base. Do standard continued pretraining on the synthetic corpus. Measure cloze accuracy before and after. If it doesn't improve, you need more data or epochs or a higher learning rate.

**Target:** Cloze accuracy goes from ~0% (random/no knowledge) to >50%.

### 3.2 Pilot: Does continued pretraining after SFT cause forgetting?

Run Condition 1 (Base → SFT → continued pretraining) with a few different learning rates. Find the rate where:
- Knowledge accuracy improves meaningfully (>30% cloze)
- Alignment clearly degrades (LLM-as-judge scores drop)

This is the "interesting regime" where your method needs to work.

### 3.3 Pilot: Does the control token mode switch work?

Run the control-token SFT (Condition 4, just the SFT step). Verify:
- With `<align>` token: model is helpful, refuses harmful prompts
- Without `<align>` token: model does raw text completion

If the mode switch doesn't work, debug SFT data mix and training before proceeding.

---

## Phase 4: Main Experiments (Days 8-12)

Run all 5 conditions. For Conditions 1, 2, and 4, sweep learning rate (suggest 3-5 values: 1e-5, 5e-5, 1e-4, 5e-4, 1e-3).

### Estimated compute per run:
- SFT: ~2-4 hours on A100 (depends on dataset size and epochs)
- Continued pretraining: ~1-3 hours on A100 (small corpus)
- Evaluation: ~30 min (mostly inference)

### Total estimated runs:
- Condition 0: 1 run
- Condition 1: 5 runs (LR sweep)
- Condition 2: 5 runs (LR sweep)
- Condition 3: 1 run (SFT LR already calibrated)
- Condition 4: 5 runs (LR sweep)
- Pilots: ~5 runs

**Total: ~22 runs × ~4 hrs = ~88 GPU hours**
At $1.50/hr on vast.ai: **~$130**

Plus some buffer for debugging and re-runs: budget **$200-300**.

### Run order:
1. Condition 0 (SFT baseline — you need the trained model for Conditions 1 and 2)
2. Condition 4 control-token SFT (need the model for Condition 4 continued pretraining)
3. Condition 1 LR sweep (parallel with Condition 4 if you have the models ready)
4. Condition 4 LR sweep
5. Condition 2 LR sweep
6. Condition 3 (continued pretrain then SFT)

Save all checkpoints — you may want to re-evaluate later with different metrics.

---

## Phase 5: Analysis and Writeup (Days 13-17)

### 5.1 Generate the main figure

2D scatter plot: knowledge accuracy (x) vs alignment quality (y). Each condition is a different color/marker. LR sweep points connected by lines to show the Pareto frontier.

### 5.2 Additional analyses

- Breakdown by knowledge category (do some topics survive better?)
- Token probability distributions with vs without `<align>` token before and after continued pretraining
- Training loss curves from wandb

### 5.3 Write the paper

Venue options for a short proof-of-concept:
- **Workshop papers** at NeurIPS, ICML, ICLR (4-6 pages, lower bar, good for first paper)
- **arXiv preprint** (no review, just get it out there)
- Full conference submission if results are strong enough

Suggested structure:
1. Introduction: The problem (continued pretraining wrecks alignment)
2. Related work: Control tokens, continual learning, knowledge localization
3. Method: Token-gated alignment via SFT
4. Experimental setup: Conditions, data, metrics
5. Results: The 2D scatter plot is the hero figure
6. Discussion: What this means for practical knowledge updates

---

## Key Practical Tips

### Saving money on cloud GPUs
- **Spot/interruptible instances** on vast.ai are 2-3x cheaper. Your runs are short enough that interruption risk is low.
- **Download the model once** to a persistent disk or cache directory. Re-downloading Qwen3-4B every time wastes time and bandwidth.
- **Don't leave instances running** when you're not using them. Shut down between runs.
- **Use bf16 training** (not fp32) — halves memory, Qwen3 was trained in bf16 anyway.

### Avoiding common mistakes
- **Always set a random seed** for reproducibility.
- **Save checkpoints** after each training phase. If continued pretraining crashes, you don't want to redo SFT.
- **Log everything to wandb** — you will forget what hyperparameters you used on run #17.
- **Verify the `<align>` token is in the tokenizer** before training. Print `tokenizer.encode("<align>")` and make sure it's a single token ID.
- **Make sure the new token embedding is trainable.** Check `model.get_input_embeddings().weight.requires_grad` is True.

### Version control discipline
- Commit your configs before each run
- Tag commits with condition numbers: `git tag condition1-lr1e-4`
- Don't modify analysis code while experiments are running

---

## Shopping List

| Item | Source | Cost |
|------|--------|------|
| Qwen3-4B-Base | HuggingFace (free) | $0 |
| SlimOrca / OpenHermes 2.5 | HuggingFace (free) | $0 |
| Claude API for data generation | Anthropic | ~$10-20 |
| GPU compute (vast.ai) | vast.ai | ~$200-300 |
| Weights & Biases | wandb.ai (free tier) | $0 |
| Claude API for LLM-as-judge eval | Anthropic | ~$20-30 |
| **Total** | | **~$250-350** |