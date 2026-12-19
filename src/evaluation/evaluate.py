"""
Member 3: ASR Evaluation & Error Analysis Module (Requirement C.5).

TODO (Member 3):
1. `compute_asr_metrics`: Use `jiwer` to calculate WER (%), CER (%), and word-level
   Substitutions / Deletions / Insertions / Hits.
2. `evaluate_predictions`:
   - Evaluate both raw ArTST-cleaned text (`normalize_arabic_text`) and orthographically
     normalized text (`orthographic_normalize_for_wer`).
   - Compute per-dialect metrics grouped by `dialects`.
   - Export `metrics.json`, `predictions.csv`, and `worst_errors.csv` (top-20 worst WER
     examples for qualitative error analysis, like ArTST Paper 1 Table 5).
   - Generate comparison plots (Baseline vs. Fine-tuned, Greedy vs. Beam-5, S/D/I errors).
3. `main`: CLI runner over `data/test.csv` (`--test_csv`, `--model_path`, `--mode`, `--output_dir`).
"""

from pathlib import Path
from typing import Dict, List


def compute_asr_metrics(references: List[str], hypotheses: List[str]) -> Dict[str, float]:
    """Compute WER, CER, and word-level S/D/I counts."""
    raise NotImplementedError("TODO (Member 3): Implement compute_asr_metrics with jiwer")


def evaluate_predictions(
    references: List[str],
    hypotheses: List[str],
    dialects: List[str],
    output_dir: Path,
) -> Dict[str, object]:
    """Run full evaluation, per-dialect breakdown, and save report files."""
    raise NotImplementedError("TODO (Member 3): Implement evaluate_predictions")


def main() -> None:
    raise NotImplementedError("TODO (Member 3): Implement evaluation CLI")


if __name__ == "__main__":
    main()
