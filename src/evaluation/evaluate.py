"""
Member 3: ASR Evaluation & Error Analysis Module (Requirement C.5).

Computes raw + Arabic-normalized WER/CER, S/D/I error breakdown, per-dialect metrics,
and exports qualitative best/worst examples for your final report.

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
from typing import Dict, List

import jiwer
import pandas as pd
from tqdm import tqdm

from config import CONFIG
from src.data.text import normalize_arabic_text, orthographic_normalize_for_wer
from src.inference.decoder import ArTSTDecoder


def compute_asr_metrics(references: List[str], hypotheses: List[str]) -> Dict[str, float]:
    """Compute WER, CER, and word-level Substitutions / Deletions / Insertions."""
    word_out = jiwer.process_words(references, hypotheses)
    char_out = jiwer.process_characters(references, hypotheses)
    return {
        "wer": round(word_out.wer * 100, 2),
        "cer": round(char_out.cer * 100, 2),
        "substitutions": int(word_out.substitutions),
        "deletions": int(word_out.deletions),
        "insertions": int(word_out.insertions),
        "hits": int(word_out.hits),
    }


def evaluate_predictions(
    references: List[str],
    hypotheses: List[str],
    dialects: List[str],
    output_dir: Path,
) -> Dict[str, object]:
    """Run full raw + normalized evaluation, per-dialect breakdown, and error analysis CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)

    refs_clean = [normalize_arabic_text(r) for r in references]
    hyps_clean = [normalize_arabic_text(h) for h in hypotheses]
    refs_ortho = [orthographic_normalize_for_wer(r) for r in references]
    hyps_ortho = [orthographic_normalize_for_wer(h) for h in hypotheses]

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

    # Save full predictions, worst-20 error analysis, and JSON summary
    df.to_csv(output_dir / "predictions.csv", index=False)
    df.sort_values("wer", ascending=False).head(20).to_csv(
        output_dir / "worst_errors.csv", index=False
    )
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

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
    for path in tqdm(df["audio_path"].tolist(), desc="Transcribing"):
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
