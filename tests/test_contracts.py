"""
Day-1 contract smoke tests for all 3 members.

Run via:
    python3 tests/test_contracts.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import CONFIG
from src.contracts import (
    DummyArTSTModel,
    make_dummy_batch,
    validate_batch,
    validate_model_output,
)
from src.data.text import normalize_arabic_text, orthographic_normalize_for_wer


def test_text_normalization() -> None:
    try:
        raw = "مَرْحَباً بِكُمْ! النِّسْبَةُ ٨٠% @user — أَهْلاً"
        cleaned = normalize_arabic_text(raw)
    except NotImplementedError:
        print("SKIPPED test_text_normalization (waiting for Member 1 to implement src/data/text.py)")
        return

    assert "80%" in cleaned, f"Expected ASCII numerals and %, got: {cleaned}"
    assert "@user" in cleaned, f"Expected @ preserved, got: {cleaned}"
    assert "!" not in cleaned and "—" not in cleaned

    ortho = orthographic_normalize_for_wer("أهلاً بكم في المدرسة إلى")
    assert "اهلا" in ortho and "المدرسه" in ortho and "الي" in ortho
    print("PASSED test_text_normalization")


def test_batch_and_dummy_model_contract() -> None:
    batch = make_dummy_batch(batch_size=4, t_wav=16000, tgt_len=16)
    validate_batch(batch)

    model = DummyArTSTModel(vocab_size=130)
    out = model(batch)
    validate_model_output(out, batch_size=4, tgt_len=16)

    # Confirm gradients flow cleanly on the shared contract
    out["loss"].backward()
    assert model.proj.weight.grad is not None
    assert CONFIG.model.mask_valid_value == 1 and CONFIG.model.mask_pad_value == 0
    print("PASSED test_batch_and_dummy_model_contract")


if __name__ == "__main__":
    test_text_normalization()
    test_batch_and_dummy_model_contract()
    print("ALL SHARED CONTRACT TESTS PASSED")
