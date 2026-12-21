# ArTST Arabic ASR — Phase 2 Team Project

Working Arabic Automatic Speech Recognition (ASR) system based on **ArTST: Arabic Text and Speech Transformer** (Toyin et al., ArabicNLP 2023), built for a 3-person parallel workflow.

---

## Frozen Team Decisions (Day 1)

| # | Decision | Agreed Choice |
| :- | :--- | :--- |
| 1 | Project Scope | **A** — ASR-only (speech → Arabic text) |
| 2 | Model Weights Strategy | **A** — Fine-tune official `MBZUAI/artst_asr` (`SpeechT5ForSpeechToText`) |
| 3 | Dataset (≥10 hrs) | **B** — ClArTTS (~11.16 hrs train / 0.24 hrs test, 16 kHz MSA/CA) |
| 4 | Model Dimensions | **A** — SpeechT5 Base (`d_model=768`, 12 enc / 6 dec, 12 heads, `ffn=3072`) |
| 5 | Tokenizer & Vocab | **A** — Official ArTST SentencePiece (`MBZUAI/artst_asr`) |
| 6 | Loss & Decoding | **B** — Seq2Seq Cross-Entropy + Greedy & Beam Search (`beam=5`), No Char-LM |
| 7 | Padding Mask Convention | **B** — Hugging Face style (`LongTensor`, `1` = valid, `0` = padded) |
| 8 | Batch Dictionary Schema | **A** — Core ASR keys only (see `src/contracts.py`) |
| 9 | Model Output Schema | **A** — Core ASR keys (`decoder_logits`, `enc_lengths`, `loss`) + `save_pretrained()` |
| 10 | Compute Environment | **Colab T4 / Kaggle T4×2** (`fp16=True`, gradient accumulation) |
| 11 | Integration Smoke Test | **End of Day 1** (4-sample overfit: Member 1 → Member 2 → Member 3) |

---

## Team Ownership & Git Branches

| Member | Branch | Files Owned | Can Test Independently Via |
| :--- | :--- | :--- | :--- |
| **Member 1 (Data)** | `member1-data` | `src/data/audio.py`, `src/data/text.py`, `src/data/dataset.py` | `validate_batch()` in `src/contracts.py` on real ClArTTS clips |
| **Member 2 (Model & Training)** | `member2-model` | `src/model/artst_asr.py`, `src/model/train.py` | `make_dummy_batch()` + `validate_model_output()` |
| **Member 3 (Decode, Eval, UI & Deploy)** | `member3-eval-deploy` | `src/inference/`, `src/evaluation/`, `deploy/`, `Dockerfile` | Public `MBZUAI/artst_asr` checkpoint (swap to `checkpoints/best` on Day 2) |

> **Rule:** Never edit `config.py` or `src/contracts.py` without notifying all 3 members.

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Verify shared config, text normalizer, and batch/output contracts
python3 tests/test_contracts.py
```

## Member 1 — ClArTTS preparation

From the repository root, prepare the official ClArTTS audio and the three
manifests with:

```bash
python -m src.data.prepare_clartts --output-dir data
```

This downloads the corpus, saves mono 16 kHz clips under `data/clartts/audio/`,
preserves the official test split, and assigns 10% of the valid official
training clips to validation. It writes `data/train.csv`, `data/val.csv`, and
`data/test.csv`, plus `data/clartts/stats.json` and a duration histogram. The
script skips unreadable, empty-transcript, under-0.5-second, and over-40-second
examples and reports the resulting hours and skipped counts. Its default
dialect label is `CA` (Classical Arabic).

After preparation, validate a real four-example batch against the shared
Member 1 contract with:

```bash
python -m src.data.verify_manifest --manifest data/train.csv --batch-size 4
```

The [Hugging Face ClArTTS corpus](https://huggingface.co/datasets/MBZUAI/ClArTTS)
is described as roughly 12 hours of single-speaker Classical Arabic speech.
The exact usable hours are calculated from the clips that survive
preprocessing, so use the generated stats for the report.

## Handoff Contract (Member 2 → Member 3)

Member 2 saves the best fine-tuned checkpoint in Hugging Face format:
```python
model.save_pretrained("checkpoints/best")
processor.save_pretrained("checkpoints/best")
```
Member 3 loads `checkpoints/best` (or falls back to `MBZUAI/artst_asr`) in `src/inference/decoder.py`, `src/evaluation/evaluate.py`, and `deploy/api.py`.

---

## How to Run

### 1. Environment Setup (Local)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Verify all 3 members' unit & contract tests (14 tests)
python3 tests/test_contracts.py
pytest tests/ -v
```

### 2. Option A — Full Training & Evaluation on Google Colab (T4 GPU, Recommended)
Use the exact self-contained notebook we trained with: **[`notebooks/ArTST_T4.ipynb`](notebooks/ArTST_T4.ipynb)** (includes saved outputs from our 10-epoch run).
1. Open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** → select `notebooks/ArTST_T4.ipynb`.
2. Switch to **Runtime → Change runtime type → T4 GPU**.
3. Click **Runtime → Run all** (approve the Google Drive mount prompt in Cell 1).
4. All outputs (`checkpoints/best/`, `checkpoints_best.zip`, `results/training_curves.png`, and baseline vs. fine-tuned `results/eval_*/metrics.json`) are saved automatically to `MyDrive/artst-asr-outputs/`.

### 3. Option B — Run End-to-End Locally (CLI)
```bash
# Step 1 (Member 1): Download & prepare ClArTTS 16 kHz audio + manifests
python -m src.data.prepare_clartts --output-dir data
python -m src.data.verify_manifest --manifest data/train.csv --batch-size 4

# Step 2 (Member 2): Fine-tune ArTST -> saves checkpoints/best/ & results/training_curves.png
# Default (16 GB T4 GPU):
python -m src.model.train --train_csv data/train.csv --val_csv data/val.csv
# Smaller GPU (e.g., 4 GB VRAM — same effective batch size of 16):
python -m src.model.train --train_csv data/train.csv --val_csv data/val.csv --batch_size 1 --grad_accum_steps 16

# Step 3 (Member 3): Evaluate on ClArTTS test split (205 clips, Greedy or Beam-5)
python -m src.evaluation.evaluate --test_csv data/test.csv --model_path checkpoints/best --mode beam --output_dir results/eval_finetuned
```

### 4. Running the Arabic RTL Web App (FastAPI)
*(Optional prerequisite for browser microphone `.webm` & `.mp3` decoding: `sudo apt install -y ffmpeg`.)*

```bash
# Option 1: Run with your fine-tuned checkpoint
MODEL_PATH=checkpoints/best uvicorn deploy.api:app --host 0.0.0.0 --port 8000

# Option 2: Run directly with the public pretrained checkpoint (no local checkpoint needed)
MODEL_PATH=MBZUAI/artst_asr uvicorn deploy.api:app --host 0.0.0.0 --port 8000
```

Once running, open:
- **Arabic RTL Web UI**: http://localhost:8000 (upload `.wav`/`.mp3`/`.flac` or record live via microphone, toggle **Greedy** vs **Beam-5**, view confidence & top-3 hypotheses)
- **Interactive Swagger API Docs**: http://localhost:8000/docs
- **Health Check**: `GET http://localhost:8000/health`
- **Transcription Endpoint**: `POST http://localhost:8000/transcribe` (multipart form: `file`, `mode=beam|greedy`, `num_beams=5`)

### 5. Run Web App via Docker
```bash
docker build -t artst-asr .

# With public checkpoint:
docker run -p 8000:8000 -e MODEL_PATH=MBZUAI/artst_asr artst-asr

# Or mount your local fine-tuned checkpoints/best folder:
docker run -p 8000:8000 -v "$(pwd)/checkpoints/best:/app/checkpoints/best" -e MODEL_PATH=/app/checkpoints/best artst-asr
```

---

## Final Results (ClArTTS Test Set — 205 Clips, 1,694 Words)

Fine-tuned for 10 epochs on Colab T4 (`batch_size=8`, `grad_accum_steps=2`, `lr=6e-5`, `fp16=True`); best checkpoint selected automatically at **Epoch 9** (`val_wer = 3.82%`).

| Model & Decoding | Raw WER ↓ | Raw CER ↓ | Ortho WER ↓ | Ortho CER ↓ | Sub / Del / Ins |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline (`MBZUAI/artst_asr`) — Greedy | 15.58% | 4.52% | 15.35% | 4.34% | 222 / 26 / 16 |
| Baseline (`MBZUAI/artst_asr`) — Beam-5 | 14.40% | 4.09% | 14.17% | 3.93% | 208 / 23 / 13 |
| **Fine-Tuned (`checkpoints/best`) — Greedy** | **4.60%** | **1.41%** | **4.60%** | **1.35%** | 67 / 3 / 8 |
| **Fine-Tuned (`checkpoints/best`) — Beam-5** | **4.43%** | **1.38%** | **4.43%** | **1.33%** | 64 / 3 / 8 |

**Headline improvement (Beam-5):** **14.40% → 4.43% WER** (**−9.97% abs / −69.2% relative error reduction**) and **4.09% → 1.38% CER**.
