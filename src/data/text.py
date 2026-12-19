"""
Arabic text preprocessing (ArTST Paper 1, Section 4.2) & post-prediction WER normalization.

Shared by Member 1 (training targets) and Member 3 (evaluation normalization).
Matches ArTST/scripts/ASR/normalize_text.py.
"""

import re
import sys
import unicodedata

try:
    import pyarabic.araby as araby
except ImportError:
    araby = None

# Indo-Arabic -> Western Arabic numerals
INDO_ARABIC_TO_ASCII = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")

# All Unicode punctuation + extra symbols from ArTST normalize_text.py, keeping '@' and '%'
_UNICODE_PUNCT = "".join(
    chr(i) for i in range(sys.maxunicode) if unicodedata.category(chr(i)).startswith("P")
)
_EXTRA_SYMBOLS = "÷#ݣ+=|$×⁄<>`åûݘڢ̇پ"
_STRIP_PUNCT_CHARS = re.sub(r"[@%\s]", "", _UNICODE_PUNCT + _EXTRA_SYMBOLS)
_PUNCT_TRANS = str.maketrans("", "", _STRIP_PUNCT_CHARS)

# Fallback Arabic diacritics / tashkeel Unicode range
_ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")


def convert_numerals_to_ascii(text: str) -> str:
    return text.translate(INDO_ARABIC_TO_ASCII)


def remove_diacritics(text: str) -> str:
    if araby is not None:
        return araby.strip_diacritics(text)
    return _ARABIC_DIACRITICS_RE.sub("", text)


def remove_punctuation(text: str) -> str:
    return text.translate(_PUNCT_TRANS).lower()


def normalize_arabic_text(text: str) -> str:
    """ArTST Paper 1 preprocessing: numerals -> strip diacritics -> strip punct (keep @, %)."""
    text = convert_numerals_to_ascii(text)
    text = remove_diacritics(text)
    text = remove_punctuation(text)
    return re.sub(r"\s+", " ", text).strip()


def orthographic_normalize_for_wer(text: str) -> str:
    """
    Standard Arabic ASR post-prediction orthographic normalization (Alef, Yaa, Taa).
    Use alongside raw WER/CER in Member 3's evaluation report.
    """
    text = normalize_arabic_text(text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"ى", "ي", text)
    text = re.sub(r"ة", "ه", text)
    return re.sub(r"\s+", " ", text).strip()
