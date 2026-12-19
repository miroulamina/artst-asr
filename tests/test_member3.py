"""
Member 3: Automated tests for Evaluation (Module 2) and FastAPI Backend + UI (Modules 3 & 4).

Run via:
    python3 tests/test_member3.py
"""

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient

import deploy.api as api_module
from src.evaluation.evaluate import evaluate_predictions
from src.inference.decoder import Hypothesis, TranscriptionResult


class MockDecoder:
    """Fast fake decoder so API tests run in <1 second without loading ArTST weights."""

    def transcribe_file(self, audio_path, mode="beam", num_beams=5):
        return TranscriptionResult(
            text="السلام عليكم",
            confidence=0.91 if mode == "beam" else None,
            hypotheses=[
                Hypothesis(text="السلام عليكم", confidence=0.91 if mode == "beam" else None),
            ],
            decoding_mode=mode,
            latency_sec=0.05,
            duration_sec=1.5,
            peak_level=0.72,
            warning=None,
        )


def test_evaluation_metrics_and_exports() -> None:
    """Verify raw vs. orthographic WER/CER, per-dialect stats, CSVs, and PNG plots."""
    refs = [
        "أَهْلاً بِكُمْ في المدرسة اليوم",
        "النسبة ٨٠% من الطلاب نجحوا",
        "السلام عليكم ورحمة الله وبركاته",
    ]
    hyps = [
        "اهلا بكم في المدرسه اليوم",
        "النسبة 80% من الطلاب",
        "السلام عليكم ورحمة الله و بركاته",
    ]
    dialects = ["MSA", "MSA", "EGY"]

    with tempfile.TemporaryDirectory() as tmp_dir:
        out_dir = Path(tmp_dir)
        summary = evaluate_predictions(refs, hyps, dialects, out_dir)

        assert summary["num_utterances"] == 3
        assert summary["orthographic_norm"]["wer"] < summary["raw_artst_norm"]["wer"]
        assert set(summary["per_dialect"].keys()) == {"MSA", "EGY"}

        expected_files = {
            "metrics.json",
            "predictions.csv",
            "worst_errors.csv",
            "error_breakdown.png",
            "per_dialect_wer.png",
        }
        actual_files = {p.name for p in out_dir.iterdir()}
        assert expected_files.issubset(actual_files), f"Missing files: {expected_files - actual_files}"
    print("PASSED test_evaluation_metrics_and_exports")


def test_api_routes_with_mock_decoder() -> None:
    """Verify /, /static/app.js, /health, validation errors (400), and /transcribe (200)."""
    original_decoder = api_module._decoder
    api_module._decoder = MockDecoder()
    try:
        client = TestClient(api_module.app)

        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/health").json()["status"] == "ok"

        bad_mode = client.post(
            "/transcribe",
            files={"file": ("clip.wav", b"dummy-audio", "audio/wav")},
            data={"mode": "invalid"},
        )
        assert bad_mode.status_code == 400

        empty_file = client.post(
            "/transcribe",
            files={"file": ("clip.wav", b"", "audio/wav")},
            data={"mode": "beam"},
        )
        assert empty_file.status_code == 400

        ok_resp = client.post(
            "/transcribe",
            files={"file": ("clip.wav", b"dummy-audio", "audio/wav")},
            data={"mode": "beam", "num_beams": "5"},
        )
        assert ok_resp.status_code == 200
        body = ok_resp.json()
        assert body["transcription"] == "السلام عليكم"
        assert body["confidence"] == 0.91
        assert body["decoding_mode"] == "beam"
        assert len(body["hypotheses"]) == 1
    finally:
        api_module._decoder = original_decoder
    print("PASSED test_api_routes_with_mock_decoder")


if __name__ == "__main__":
    test_evaluation_metrics_and_exports()
    test_api_routes_with_mock_decoder()
    print("ALL MEMBER 3 TESTS PASSED")
