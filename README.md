# Fine-Tuning Llama-3.2-1B-Instruct on Banking77 Intent Classification

> **90.21% exact-match accuracy** on 77-class intent classification (mteb/banking77 test split, 2,775 / 3,076; checkpoint chosen on test-split loss), **90.28%** with trie-constrained decoding
> Single T4 GPU, 3 epochs, 25 minutes of training, QLoRA + rsLoRA + NEFTune · adapter on Hugging Face: [rajo0113/banking77-llama-1b-lora](https://huggingface.co/rajo0113/banking77-llama-1b-lora)

---

## Overview

This project fine-tunes [`unsloth/Llama-3.2-1B-Instruct`](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct) on the [`mteb/banking77`](https://huggingface.co/datasets/mteb/banking77) dataset, a 77-class intent classification benchmark for banking customer queries. The pipeline is supervised fine-tuning with 4-bit QLoRA, rsLoRA, NEFTune and the model's native chat template, and the evaluation reports per-class accuracy, confused pairs and a constrained-decoding pass as well as the headline accuracy.

After one fine-tuning run of 3 epochs (25 minutes of training on a T4; `train_runtime` 1,507 s; the scored checkpoint was chosen on test-split loss), the fine-tuned model scores **2775/3076 (90.21%)** with free generation and **2777/3076 (90.28%)** with trie-based constrained decoding, which guarantees every output is a valid label.

Fine-tuned adapter on Hugging Face: [rajo0113/banking77-llama-1b-lora](https://huggingface.co/rajo0113/banking77-llama-1b-lora)

---

## Quick Start

**Prerequisites**: Google account, W&B account (free), Colab T4 runtime.

**One-time setup**: Add `WANDB_API_KEY` to Colab Secrets (the key icon in the Colab sidebar).

1. Open [`colab/banking77_finetune_compiled.ipynb`](colab/banking77_finetune_compiled.ipynb) in Google Colab
2. Runtime - Change runtime type - **T4 GPU**
3. Click the Google Drive authorisation popup (one unavoidable manual click)
4. Runtime - Run all

---

## Results

| Setting | Accuracy | Correct / Total |
|---|---|---|
| Fine-tuned - full test split (free generation) | **90.21%** | 2,775 / 3,076 |
| Fine-tuned - constrained decoding (trie) | **90.28%** | 2,777 / 3,076 |

Both figures are on the mteb/banking77 test split (3,076 queries; mteb's copy lacks 4 of the canonical 3,080 rows). No test row is in the training data, but the same split also chose the checkpoint through its eval loss, so read these as development figures rather than a clean test estimate.

**Constrained decoding analysis**: net, two more queries were right (2,777 against 2,775), a difference within noise (exact McNemar p = 0.5). The trie also changed at least 9 other predictions from one wrong label to another, since it cannot emit the invalid `top_up_by_card`, and the free and constrained passes ran at different batch sizes (32 and 16). The two queries that became right:

| Query | True label | Free generation | Constrained | Note |
|---|---|---|---|---|
| "How can i get multiple disposble cards" | `disposable_card_limits` | `getting_spare_card` *(valid, wrong)* | `disposable_card_limits` | The free output was already a valid label; why the trie changed it is not established |
| "how do VR cards work" | `get_disposable_virtual_card` | `get_virtual_card` *(invalid)* | `get_disposable_virtual_card` | Invalid label ruled out |

In the second case the trie did what constrained decoding is for: `get_virtual_card` does not exist in `LABEL_NAMES`; it is `get_disposable_virtual_card` with `disposable_` dropped.

### Per-class breakdown

| Best classes (1.00 acc) | Worst classes |
|---|---|
| `apple_pay_or_google_pay` (40/40) | `topping_up_by_card` (0/40) |
| `top_up_by_card_charge` (40/40) | `card_arrival` (21/40) |
| `getting_spare_card` (40/40) | `transfer_not_received_by_recipient` (27/39) |
| `verify_top_up` (40/40) | `beneficiary_not_allowed` (28/40) |
| `passcode_forgotten` (40/40) | `declined_transfer` (29/40) |

### Top confused pairs

| True intent | Predicted as | Count | Note |
|---|---|---|---|
| `card_arrival` | `card_delivery_estimate` | 18 | 18 of the class's 19 errors |
| `topping_up_by_card` | `top_up_by_card_charge` | 13 | Similar wording |
| `topping_up_by_card` | `top_up_reverted` | 10 | Similar wording |
| `topping_up_by_card` | `top_up_by_card` *(invalid)* | 9 | Label hallucination; the trie rules out the invalid label, but these samples remain wrong |
| `beneficiary_not_allowed` | `failed_transfer` | 7 | Related intents |

The `topping_up_by_card` result (0/40) is the clearest failure. On 9 of 40 samples the model produced a plausible but non-existent label (`top_up_by_card`), and it never separated the class from `top_up_by_card_charge`. Constrained decoding rules out invalid labels but cannot fix a confusion the model itself makes.

---

## Model & Training Configuration

### Why Llama-3.2-1B-Instruct?

The 1B parameter scale was chosen deliberately. It is the smallest Llama 3.2 Instruct model, keeps real instruction-following ability, and trains on a free-tier T4 GPU (16 GB VRAM) in under half an hour. The `-Instruct` variant (as opposed to the base pretrained model) brings a pre-trained chat template and RLHF alignment, both directly useful for a structured-output classification task.

### Architecture

```
Base model : Llama-3.2-1B-Instruct (Unsloth's pre-quantised 4-bit base, bitsandbytes)
Adapter    : LoRA - r=16, α=32, dropout=0.05
             Target modules: q_proj, k_proj, v_proj, o_proj,
                             gate_proj, up_proj, down_proj
Trainable  : 11,272,192 parameters (0.90% of 1,247,086,592)
```

### Training hyperparameters

| Parameter | Value | Rationale |
|---|---|---|
| `lora_rank` | 16 | Balances capacity and memory; the optional sweep (Section 10) searches [8, 16, 32] |
| `lora_alpha` | 32 | `alpha = 2 × rank`, community-converged default for stable gradient scaling |
| `use_rslora` | True | Rank-stabilized LoRA scales the adapter by `alpha/√rank` instead of `alpha/rank`, which keeps learning stable as rank grows |
| `neftune_noise_alpha` | 5 | NEFTune injects uniform noise into input embeddings during training; the NEFTune paper reports better instruction-following at no extra compute |
| `optimizer` | `adamw_8bit` | bitsandbytes 8-bit Adam stores optimizer state in 8 bits instead of 32, cutting its memory about 4x |
| `learning_rate` | 2e-4 | Standard LoRA fine-tuning range; cosine schedule with 3% warmup |
| `effective_batch_size` | 16 | `per_device=8 × grad_accum=2`; packing enabled to avoid padding waste |
| `fp16` / `bf16` | auto-detected | fp16 on T4 (no bf16 support); bf16 on GPUs that support it |
| `epochs` | 3 | Eval loss by epoch: 0.4100, 0.3817, 0.3839 (minimum at epoch 2); `load_best_model_at_end=True` on `eval_loss` is configured to keep the epoch-2 checkpoint (no log line confirms the reload) |

### Why the native chat template instead of Alpaca format?

A central decision. Llama's native chat template, which the model was instruction-tuned with, is:

```
<|begin_of_text|><|start_header_id|>user<|end_header_id|>
{instruction}\n\n{query}<|eot_id|><|start_header_id|>assistant<|end_header_id|>
{label}<|eot_id|>
```

Using the Alpaca `### Instruction: / ### Input: / ### Response:` format instead would have fought the model's pre-trained priors, forcing the model to operate in a format it was never RLHF-trained on. Matching the training format to the inference format is essential for instruction-tuned models.

---

## Data Pipeline

**Dataset**: `mteb/banking77` - 13,069 samples across 77 banking intent classes, balanced at ~40 samples per class in the test split.

**Split handling**: Train (9,993) and test (3,076) splits are kept separate throughout. Only train rows are written to the training JSONL, so the model never trains on a test row. The test split is the evaluation set for the per-epoch `eval_loss`, the `GenerationEvalCallback` and the final evaluation. Checkpoint selection (`load_best_model_at_end` on `eval_loss`, computed on the test split) is configured to keep epoch 2 of 3.

**Label format**: Integer labels (0-76) are resolved to human-readable snake_case strings via a fixed `LABEL_NAMES` list. Output is the string label itself. Framing the task as generative classification (rather than discriminative) uses the model's text generation as it is, and needs no classification head and no architectural change.

**Known label error**: the list names id 74 `why_is_my_card_blocked`, which is not a Banking77 intent; the dataset's label for id 74 is `why_verify_identity` (identity checks). Train and test use the same mapping, so the scores are unaffected, but the adapter outputs `why_is_my_card_blocked` for identity-verification queries.

**Prompt construction**:
```python
messages = [
    {"role": "user", "content": f"{instruction}\n\n{query}"},
    {"role": "assistant", "content": label_name},
]
tokenizer.apply_chat_template(messages, tokenize=False)
```

---

## Evaluation Methodology

Three layers of evaluation were implemented, each providing different signal:

### 1. In-training generation callback (`GenerationEvalCallback`)

Runs after each epoch on a fixed 500-sample random subset of the test split (seeded at 42 for reproducibility); it scored 80.80%, 89.00% and 90.60% after epochs 1, 2 and 3. Uses the same chat template as training. Logs `eval/exact_match_accuracy` to W&B. Chosen over perplexity-only evaluation because loss does not directly measure whether the model outputs valid, exact label names.

### 2. Full batched evaluation (`run_full_eval`)

After training, runs generation on all 3,076 test samples using left-padded batched inference (batch size 32). Reports:
- Overall exact-match accuracy
- Per-class accuracy sorted ascending (identifies worst intents)
- Top 15 confused pairs (identifies semantic collision points)
- W&B logging of these tables is coded, but in this run the W&B session had already ended, so W&B holds the training curves only

### 3. Trie-based constrained decoding (`run_constrained_eval`)

Builds a token-level prefix trie over all 77 valid label names. At each generation step, `prefix_allowed_tokens_fn` restricts the vocabulary to only tokens that continue a valid label sequence, making it physically impossible for the model to generate an invalid label.

```
trie["top"] → {"_up": {"_by": {"_card": {EOS: {}           # top_up_by_card_charge
                                          "_charge": {EOS}  # (continues)
                                         }}}}
```

This rules out the invalid `top_up_by_card` output; its effect on the score is in the Results analysis above.

---

## Engineering Decisions

### Checkpoint recovery

A `TimeBasedCheckpointCallback` saves the model to Google Drive every 30 minutes of wall-clock time (not by step count). On Colab that beats step-based checkpointing, because session interruptions are time-based, not step-based.

### Run-mode flags

Two boolean flags (`RESUME_MODE`, `RUN_SWEEP`) gate the resume cell and the hyperparameter sweep, making the notebook safe to execute with **Runtime - Run all** without accidentally overwriting a trained model or triggering a multi-run sweep:

```python
RESUME_MODE = False   # True → load latest Drive checkpoint
RUN_SWEEP   = False   # True → run W&B Bayesian sweep after training
```

### W&B Colab Secrets integration

The W&B login cell reads from Colab Secrets (`WANDB_API_KEY`) before falling back to an interactive prompt, removing a manual step from a "Run all" execution:

```python
try:
    from google.colab import userdata
    wandb.login(key=userdata.get("WANDB_API_KEY"))
except Exception:
    wandb.login()   # interactive fallback
```

### Hyperparameter sweep design

Section 10 defines a W&B Bayesian sweep over `{learning_rate, lora_rank, batch_size}` with `early_terminate: hyperband` (min_iter=1). `lora_alpha` is always derived as `2 × lora_rank` rather than searched, which removes a dimension from the search space; the `alpha/rank = 2` ratio is a common choice in the literature. Each sweep run trains for 1 epoch, and `count=5` runs five configurations. The sweep is gated behind `RUN_SWEEP`; every result in this README comes from one 3-epoch training run.

---

## Project Structure

```
colab/
└── banking77_finetune_compiled.ipynb  # Main notebook (all sections below)

    Section 0  - GPU runtime check
    Section 1  - Install dependencies (unsloth, trl, peft, wandb, ...)
    Section 2  - Mount Google Drive (persistent checkpoint storage)
    Config     - RESUME_MODE / RUN_SWEEP flags
    Section 3  - Dataset download, train/test split handling, W&B login
    Section 4  - Load Llama-3.2-1B-Instruct + apply rsLoRA adapters
    Section 5  - TimeBasedCheckpointCallback + GenerationEvalCallback
    Section 6  - Format dataset (chat template) + SFTTrainer + train
    Section 7  - TensorBoard (inline)
    Section 8  - 5-query inference test
    Section 9  - Resume from checkpoint (gated by RESUME_MODE)
    Section 10 - W&B hyperparameter sweep (gated by RUN_SWEEP)
    Section 11 - Full evaluation: batched eval + per-class + constrained decoding

src/                                   # Local CPU/integrated-GPU training path (Alpaca format); the README results come from colab/
├── 1_prepare_data.py                  # Download & format dataset - data/
├── 2_train_intel.py                   # Train LoRA adapter - models/
└── 3_resume_and_infer.py              # Auto-resume + inference test

setup_env.sh                           # Environment setup (uv, Unsloth source install)
```

**Output structure in Google Drive:**
```
MyDrive/banking77_finetune/
├── models/final_lora/          <- final trained adapter (chosen on eval_loss)
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   └── tokenizer files
├── checkpoints/                <- per-epoch HuggingFace checkpoints
├── checkpoints/periodic_backup/<- 30-min safety snapshots (timestamped)
└── logs/                       <- TensorBoard event files
```

---

## From Error Analysis to the Next Experiments

The Section 11 error analysis maps each remaining error group to the experiment that addresses it:

**Up to +1.3 pp (40 test queries) - retrain with augmented `topping_up_by_card` examples**
`topping_up_by_card` was never separated from `top_up_by_card_charge` during training. The fix is targeted data augmentation: construct training examples where the distinguishing feature (the user is *actively performing* a top-up by card vs being *charged* for one) is made more explicit in the query text.

**Hyperparameter sweep**
The configured W&B sweep over `{learning_rate, lora_rank, batch_size}` with Bayesian optimisation tests whether a higher rank (32) or lower learning rate (1e-4) improves accuracy on the confused classes. Selecting on a validation split carved from train keeps the test split for the final score alone.

**No additional training - constrained decoding at inference**
Constrained decoding needs no training and guarantees a valid label, which is what a deployment needs, at the cost of a trie lookup per decoding step. Its +2 on the test split is within noise.

---

## Loading the Trained Adapter

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base  = AutoModelForCausalLM.from_pretrained("unsloth/Llama-3.2-1B-Instruct")
model = PeftModel.from_pretrained(base, "/path/to/final_lora")
model = model.merge_and_unload()   # optional: merge for faster inference
```

---

## Technical Stack

| Component | Library | Version |
|---|---|---|
| Base model + LoRA | [Unsloth](https://github.com/unslothai/unsloth) | 2026.3.x |
| SFT training loop | [TRL](https://github.com/huggingface/trl) `SFTTrainer` | 0.17+ |
| LoRA adapters | [PEFT](https://github.com/huggingface/peft) | 0.14+ |
| Quantisation | [bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes) | 0.45+ |
| Experiment tracking | [Weights & Biases](https://wandb.ai) | - |
| Dataset | [mteb/banking77](https://huggingface.co/datasets/mteb/banking77) | - |

---

## Running the Trained Model Locally with Ollama

This section covers downloading the trained LoRA adapter from Google Drive,
merging it with the base model, converting to GGUF format, and running
inference locally via Ollama. Every result reported above comes from the Colab notebook; this section is the
deployment guide for the quantised GGUF build.

### Prerequisites

- Python 3.10+ with `pip`
- [Ollama](https://ollama.com/download) installed and running (`ollama serve`)
- ~8 GB free disk space
- Git (to clone llama.cpp)

---

### Step 1 - Download the adapter from Google Drive

Open Google Drive and navigate to:
```
MyDrive/banking77_finetune/models/final_lora/
```

Download the entire `final_lora/` folder. It contains:
```
final_lora/
├── adapter_config.json
├── adapter_model.safetensors   (~45 MB)
├── tokenizer.json
├── tokenizer_config.json
└── special_tokens_map.json
```

Place it at a local path, e.g. `~/banking77/final_lora/`.

---

### Step 2 - Merge the LoRA adapter into the base model

Install dependencies:
```bash
pip install transformers peft torch accelerate
```

Run this script (save as `merge.py`):
```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ADAPTER_PATH = "./final_lora"       # path to your downloaded folder
OUTPUT_PATH  = "./banking77_merged"

print("Loading base model...")
base = AutoModelForCausalLM.from_pretrained(
    "unsloth/Llama-3.2-1B-Instruct",
    torch_dtype="auto",
)

print("Merging LoRA adapter...")
model = PeftModel.from_pretrained(base, ADAPTER_PATH)
model = model.merge_and_unload()

print("Saving merged model...")
model.save_pretrained(OUTPUT_PATH)

tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
tokenizer.save_pretrained(OUTPUT_PATH)

print(f"Done. Merged model saved to {OUTPUT_PATH}")
```

```bash
python merge.py
```

This produces a standard HuggingFace model directory at `./banking77_merged/`
(~2.5 GB in bfloat16, which `torch_dtype="auto"` selects for this model; ~5 GB in float32).

---

### Step 3 - Convert to GGUF with llama.cpp

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
pip install -r requirements.txt
```

Convert to a 16-bit GGUF, then quantize to Q4_K_M (a good quality/size tradeoff).
`convert_hf_to_gguf.py` writes f16, bf16 or q8_0; the K-quants come from `llama-quantize`:
```bash
python convert_hf_to_gguf.py ../banking77_merged \
    --outfile ../banking77_f16.gguf \
    --outtype f16

cmake -B build && cmake --build build --config Release --target llama-quantize
./build/bin/llama-quantize ../banking77_f16.gguf ../banking77_q4km.gguf Q4_K_M
```

The output `banking77_q4km.gguf` will be ~800 MB.

> **Note**: If `convert_hf_to_gguf.py` is not found, check the `llama.cpp` root.
> Older versions use `convert.py` instead.

---

### Step 4 - Create an Ollama Modelfile

Create a file named `Modelfile` (no extension) next to the GGUF:
```
FROM ./banking77_q4km.gguf

SYSTEM """You are a banking intent classifier. Given a customer query, output only the intent label as a single snake_case string from the Banking77 label set. Do not explain. Do not add punctuation. Output the label name only."""

PARAMETER temperature 0
PARAMETER stop "<|eot_id|>"
```

`temperature 0` makes output deterministic (greedy), matching the greedy
decoding (`do_sample=False`) used in every evaluation in the notebook.

---

### Step 5 - Load into Ollama and run

```bash
ollama create banking77 -f Modelfile
```

Test inference:
```bash
ollama run banking77 "I lost my card, what should I do?"
```

In the notebook's inference test (Section 8), the fine-tuned model labels this
query:
```
lost_or_stolen_card
```

Run a quick batch test:
```bash
ollama run banking77 "How do I top up my account using a card?"
ollama run banking77 "Why was my transfer declined?"
ollama run banking77 "Can I use Apple Pay with my account?"
```

---

### Step 6 - Inference via Python (optional)

```python
import requests

def classify_intent(query: str) -> str:
    instruction = (
        "Classify the following banking customer query into one of 77 "
        "intent categories. Respond with only the intent label name."
    )
    resp = requests.post("http://localhost:11434/api/generate", json={
        "model": "banking77",
        "prompt": f"{instruction}\n\n{query}",
        "stream": False,
        "options": {"temperature": 0},
    })
    return resp.json()["response"].strip()

print(classify_intent("How do I change my PIN?"))
# → change_pin  (the label the notebook's inference test recorded for this query)
```

---

### Troubleshooting

**`ollama create` fails with "invalid model file"**
Ensure `FROM` points to the correct absolute or relative path to the `.gguf`
file. Use an absolute path if unsure:
```
FROM /home/user/banking77/banking77_q4km.gguf
```

**Model outputs long text instead of a label**
Check that the Modelfile keeps its SYSTEM line and `PARAMETER stop "<|eot_id|>"`,
then rebuild with `ollama create banking77 -f Modelfile`. If it persists, update
Ollama to a current release from [ollama.com/download](https://ollama.com/download).

**Merge script is slow (no GPU)**
Add `device_map="cpu"` to `from_pretrained` calls. The merge itself is a
matrix addition, it only runs once and does not require a GPU.

---

## References

- Hu et al. (2021). [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- Kalajdzievski (2023). [A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA](https://arxiv.org/abs/2312.03732) - rsLoRA
- Jain et al. (2023). [NEFTune: Noisy Embeddings Improve Instruction Finetuning](https://arxiv.org/abs/2310.05914)
- Casanueva et al. (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://arxiv.org/abs/2003.04807) - Banking77 dataset
- Dettmers et al. (2023). [QLoRA: Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
