"""
Member 1: Arabic text preprocessing (ArTST Paper 1, Section 4.2) & WER orthographic normalization.

TODO (Member 1):
1. `normalize_arabic_text`:
   - Convert Indo-Arabic numerals (٠-٩) to Western digits (0-9).
   - Remove all Arabic diacritics / tashkeel (e.g., via `pyarabic.araby.strip_diacritics`).
   - Remove all punctuation EXCEPT `@` and `%`.
   - Collapse extra whitespace and lowercase any Latin characters.
2. `orthographic_normalize_for_wer`:
   - Apply `normalize_arabic_text`, then standardize Alef (إ/أ/آ -> ا), Yaa (ى -> ي), and Taa Marbuta (ة -> ه).
   (Shared with Member 3 for post-prediction WER/CER evaluation.)
"""


def normalize_arabic_text(text: str) -> str:
    """Apply ArTST Paper 1 text preprocessing rules."""
    raise NotImplementedError("TODO (Member 1): Implement normalize_arabic_text")


def orthographic_normalize_for_wer(text: str) -> str:
    """Apply Arabic orthographic normalization (Alef/Yaa/Taa) for WER evaluation."""
    raise NotImplementedError("TODO (Member 1): Implement orthographic_normalize_for_wer")
