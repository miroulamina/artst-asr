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

Member 2 MUST save the best fine-tuned checkpoint in Hugging Face format:
```python
model.save_pretrained("checkpoints/best")
processor.save_pretrained("checkpoints/best")
```
Member 3 loads `checkpoints/best` (or falls back to `MBZUAI/artst_asr`) in `src/inference/decoder.py`, `src/evaluation/evaluate.py`, and `deploy/api.py`.
