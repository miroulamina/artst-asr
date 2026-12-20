"""
Member 3: ASR Evaluation & Error Analysis Module (Requirement C.5).

Computes raw & Arabic-orthographic WER/CER, Substitution/Deletion/Insertion (S/D/I)
counts, per-dialect performance breakdown, qualitative worst-20 error table, and
presentation-ready PNG charts.

Usage:
    python -m src.evaluation.evaluate \
        --test_csv data/test.csv \
        --model_path MBZUAI/artst_asr \
        --mode beam \
        --output_dir results/baseline_beam
"""

import argparse
import json
from pathlib import Path
import re
import sys
import unicodedata
from typing import Dict, List

import jiwer
import matplotlib
matplotlib.use("Agg")  # Headless backend so plotting works on servers/Docker without a display
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

from config import CONFIG
from src.data.text import normalize_arabic_text, orthographic_normalize_for_wer
from src.inference.decoder import ArTSTDecoder

try:
    import pyarabic.araby as araby
except ImportError:
    araby = None

_INDO_ARABIC_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_UNICODE_PUNCT = "".join(
    chr(i) for i in range(sys.maxunicode) if unicodedata.category(chr(i)).startswith("P")
)
_STRIP_PUNCT = str.maketrans("", "", re.sub(r"[@%\s]", "", _UNICODE_PUNCT + "÷#ݣ+=|$×⁄<>`åûݘڢ̇پ"))
_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")


def _normalize_text_fallback(text: str, orthographic: bool = False) -> str:
    """
    Use Member 1's text normalizers once implemented; fall back to ArTST Paper 1 rules until then.
    """
    try:
        return orthographic_normalize_for_wer(text) if orthographic else normalize_arabic_text(text)
    except NotImplementedError:
        pass

    cleaned = text.translate(_INDO_ARABIC_TO_ASCII)
    cleaned = araby.strip_diacritics(cleaned) if araby is not None else _DIACRITICS_RE.sub("", cleaned)
    cleaned = cleaned.translate(_STRIP_PUNCT).lower()
    if orthographic:
        cleaned = re.sub(r"[إأآا]", "ا", cleaned)
        cleaned = re.sub(r"ى", "ي", cleaned)
        cleaned = re.sub(r"ة", "ه", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def compute_asr_metrics(references: List[str], hypotheses: List[str]) -> Dict[str, float]:
    """Compute WER (%), CER (%), and word-level Substitutions / Deletions / Insertions / Hits."""
    # Filter out any completely empty reference lines so jiwer never divides by zero
    pairs = [(r, h) for r, h in zip(references, hypotheses) if r.strip()]
    if not pairs:
        return {
            "wer": 0.0,
            "cer": 0.0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
            "hits": 0,
        }

    refs, hyps = zip(*pairs)
    word_out = jiwer.process_words(list(refs), list(hyps))
    char_out = jiwer.process_characters(list(refs), list(hyps))
    return {
        "wer": round(word_out.wer * 100, 2),
        "cer": round(char_out.cer * 100, 2),
        "substitutions": int(word_out.substitutions),
        "deletions": int(word_out.deletions),
        "insertions": int(word_out.insertions),
        "hits": int(word_out.hits),
    }


def save_error_plots(summary: Dict[str, object], output_dir: Path) -> None:
    """Save presentation-ready PNG charts for WER/CER, S/D/I errors, and per-dialect WER."""
    raw_m = summary["raw_artst_norm"]
    ortho_m = summary["orthographic_norm"]

    # Chart 1: Raw vs. Orthographic WER/CER + Word Error Breakdown (S/D/I)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    labels = ["WER (%)", "CER (%)"]
    raw_vals = [raw_m["wer"], raw_m["cer"]]
    ortho_vals = [ortho_m["wer"], ortho_m["cer"]]
    x = [0, 1]
    width = 0.35
    axes[0].bar([i - width / 2 for i in x], raw_vals, width, label="ArTST Norm", color="#1e3a8a")
    axes[0].bar([i + width / 2 for i in x], ortho_vals, width, label="Orthographic Norm", color="#3b82f6")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Error Rate (%) — Lower is Better")
    axes[0].set_title("Overall WER & CER")
    axes[0].legend()

    err_types = ["Substitutions", "Deletions", "Insertions"]
    err_counts = [raw_m["substitutions"], raw_m["deletions"], raw_m["insertions"]]
    axes[1].bar(err_types, err_counts, color=["#dc2626", "#d97706", "#7c3aed"])
    axes[1].set_ylabel("Word Count")
    axes[1].set_title("Word Error Breakdown (S / D / I)")

    plt.tight_layout()
    plt.savefig(output_dir / "error_breakdown.png", dpi=150)
    plt.close(fig)

    # Chart 2: Per-dialect WER & CER breakdown
    per_dialect = summary.get("per_dialect", {})
    if per_dialect:
        dialects = list(per_dialect.keys())
        d_wer = [per_dialect[d]["raw_artst_norm"]["wer"] for d in dialects]
        d_cer = [per_dialect[d]["raw_artst_norm"]["cer"] for d in dialects]

        fig, ax = plt.subplots(figsize=(max(5, len(dialects) * 1.4), 4))
        dx = list(range(len(dialects)))
        ax.bar([i - width / 2 for i in dx], d_wer, width, label="WER (%)", color="#1d4ed8")
        ax.bar([i + width / 2 for i in dx], d_cer, width, label="CER (%)", color="#0d9488")
        ax.set_xticks(dx)
        ax.set_xticklabels(dialects)
        ax.set_ylabel("Error Rate (%)")
        ax.set_title("Per-Dialect Performance Breakdown")
        ax.legend()
        plt.tight_layout()
        plt.savefig(output_dir / "per_dialect_wer.png", dpi=150)
        plt.close(fig)


def evaluate_predictions(
    references: List[str],
    hypotheses: List[str],
    dialects: List[str],
    output_dir: Path,
) -> Dict[str, object]:
    """Run full raw + orthographic evaluation, per-dialect breakdown, CSV exports, and plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    refs_clean = [_normalize_text_fallback(r, orthographic=False) for r in references]
    hyps_clean = [_normalize_text_fallback(h, orthographic=False) for h in hypotheses]
    refs_ortho = [_normalize_text_fallback(r, orthographic=True) for r in references]
    hyps_ortho = [_normalize_text_fallback(h, orthographic=True) for h in hypotheses]

    summary: Dict[str, object] = {
        "num_utterances": len(references),
        "raw_artst_norm": compute_asr_metrics(refs_clean, hyps_clean),
        "orthographic_norm": compute_asr_metrics(refs_ortho, hyps_ortho),
        "per_dialect": {},
    }

    rows = []
    for ref_c, hyp_c, ref_o, hyp_o, dialect in zip(
        refs_clean, hyps_clean, refs_ortho, hyps_ortho, dialects
    ):
        utt_wer = round(jiwer.wer(ref_c, hyp_c) * 100, 2) if ref_c else 0.0
        utt_cer = round(jiwer.cer(ref_c, hyp_c) * 100, 2) if ref_c else 0.0
        rows.append(
            {
                "dialect": dialect,
                "reference": ref_c,
                "hypothesis": hyp_c,
                "reference_ortho": ref_o,
                "hypothesis_ortho": hyp_o,
                "wer": utt_wer,
                "cer": utt_cer,
            }
        )

    df = pd.DataFrame(rows)
    for dialect, group in df.groupby("dialect"):
        summary["per_dialect"][str(dialect)] = {
            "count": int(len(group)),
            "raw_artst_norm": compute_asr_metrics(
                group["reference"].tolist(), group["hypothesis"].tolist()
            ),
            "orthographic_norm": compute_asr_metrics(
                group["reference_ortho"].tolist(), group["hypothesis_ortho"].tolist()
            ),
        }

    # Save full predictions, worst-20 error table, metrics JSON, and PNG plots
    df.to_csv(output_dir / "predictions.csv", index=False)
    df.sort_values("wer", ascending=False).head(20).to_csv(
        output_dir / "worst_errors.csv", index=False
    )
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    save_error_plots(summary, output_dir)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ArTST ASR on a test manifest CSV")
    parser.add_argument("--test_csv", type=Path, required=True)
    parser.add_argument("--model_path", type=str, default=CONFIG.model.model_id)
    parser.add_argument("--mode", choices=["greedy", "beam"], default="beam")
    parser.add_argument("--num_beams", type=int, default=CONFIG.decode.default_num_beams)
    parser.add_argument("--output_dir", type=Path, default=Path("results/eval"))
    args = parser.parse_args()

    df = pd.read_csv(args.test_csv)
    if "dialect" not in df.columns:
        df["dialect"] = "MSA"

    decoder = ArTSTDecoder(model_path=args.model_path)
    preds = []
    for path in tqdm(df["audio_path"].tolist(), desc=f"Transcribing ({args.mode})"):
        res = decoder.transcribe_file(path, mode=args.mode, num_beams=args.num_beams)
        preds.append(res.text)

    summary = evaluate_predictions(
        references=df["text"].astype(str).tolist(),
        hypotheses=preds,
        dialects=df["dialect"].astype(str).tolist(),
        output_dir=args.output_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
