"""
Urdu & English text normalization and residual noise cleaning utilities.

Builds directly on Assignment 1's normalize.py rules (keeping ZWNJ U+200C intact,
unifying Arabic Yeh/Kaf/Heh variants to Urdu forms, mapping digits to ASCII,
removing tatweel/BOM/directional marks) and adds lightweight Stage 1 hygiene:
- HTML entity unescaping & residual HTML tag stripping
- Removal of malformed Unicode replacement chars (U+FFFD) and stray control chars
- Collapsing excessive whitespace and blank lines
"""

from __future__ import annotations

import html
import re
import unicodedata

# Character replacement mapping from Assignment 1
CHAR_REPLACEMENTS = {
    # Yeh variants -> Urdu Yeh (U+06CC)
    "\u064A": "\u06CC",  # Arabic Yeh (ي) -> Urdu Yeh (ی)
    "\u0649": "\u06CC",  # Alef Maksura (ى) -> Urdu Yeh (ی)
    # Kaf variants -> Urdu Kaf (U+06A9)
    "\u0643": "\u06A9",  # Arabic Kaf (ك) -> Urdu Kaf (ک)
    # Heh variants: Arabic heh -> Urdu gol heh (keep do-chashmi heh U+06BE distinct)
    "\u0647": "\u06C1",  # Arabic Heh (ه) -> Urdu Gol Heh (ہ)
    # Tatweel / Kashida -> remove
    "\u0640": "",
    # Non-printing, malformed, and directional marks -> remove
    "\uFFFD": "",        # Replacement character
    "\uFEFF": "",        # BOM
    "\u200B": "",        # Zero-width space
    "\u200D": "",        # ZWJ
    "\u200E": "",        # LTR mark
    "\u200F": "",        # RTL mark
    "\u202A": "",        # LRE
    "\u202B": "",        # RLE
    "\u202C": "",        # PDF
    "\u202D": "",        # LRO
    "\u202E": "",        # RLO
    "\u061C": "",        # Arabic letter mark
    # Note: ZWNJ (\u200C) is intentionally preserved for Urdu compound words.
    # Digits: Arabic-Indic & Extended Arabic-Indic -> ASCII 0-9
    "\u0660": "0", "\u0661": "1", "\u0662": "2", "\u0663": "3", "\u0664": "4",
    "\u0665": "5", "\u0666": "6", "\u0667": "7", "\u0668": "8", "\u0669": "9",
    "\u06F0": "0", "\u06F1": "1", "\u06F2": "2", "\u06F3": "3", "\u06F4": "4",
    "\u06F5": "5", "\u06F6": "6", "\u06F7": "7", "\u06F8": "8", "\u06F9": "9",
}

TRANSLATION_TABLE = str.maketrans(CHAR_REPLACEMENTS)

# Regex patterns
RE_HTML_TAG = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s+[^<>]*)?/?>")
RE_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
RE_SPACES = re.compile(r"[\t\u00A0\u1680\u2000-\u200A\u202F\u205F\u3000 ]+")
RE_NEWLINES = re.compile(r"\r\n|\r")
RE_MULTI_NEWLINES = re.compile(r"\n{3,}")
RE_LINE_TRAILING_WS = re.compile(r" +(?=\n)")
RE_LINE_LEADING_WS = re.compile(r"(?<=\n) +")

URDU_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
WIKI_STUB_PATTERNS = (
    "کا رقبہ",
    "سطح دریا سے بلندی",
    "ریاستہائے متحدہ امریکا کا ایک رہائشی علاقہ",
)


def strip_residual_markup(text: str) -> str:
    """Unescape HTML entities and strip residual HTML tags (keeps <|endoftext|>)."""
    if "&" in text:
        text = html.unescape(text)
    if "<" in text and ">" in text:
        text = RE_HTML_TAG.sub(" ", text)
    return text


def normalize_urdu(text: str) -> str:
    """Full Urdu normalization & residual Stage 1 hygiene."""
    if not text:
        return ""
    text = strip_residual_markup(text)
    text = unicodedata.normalize("NFC", text)
    text = text.translate(TRANSLATION_TABLE)
    text = RE_CONTROL_CHARS.sub("", text)
    text = RE_NEWLINES.sub("\n", text)
    text = RE_SPACES.sub(" ", text)
    text = RE_LINE_TRAILING_WS.sub("", text)
    text = RE_LINE_LEADING_WS.sub("", text)
    text = RE_MULTI_NEWLINES.sub("\n\n", text)
    return text.strip()


def normalize_english(text: str) -> str:
    """Lightweight English cleanup for FineWeb-Edu replay text."""
    if not text:
        return ""
    text = strip_residual_markup(text)
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\uFFFD", "").replace("\uFEFF", "").replace("\u200B", "")
    text = RE_CONTROL_CHARS.sub("", text)
    text = RE_NEWLINES.sub("\n", text)
    text = RE_SPACES.sub(" ", text)
    text = RE_LINE_TRAILING_WS.sub("", text)
    text = RE_LINE_LEADING_WS.sub("", text)
    text = RE_MULTI_NEWLINES.sub("\n\n", text)
    return text.strip()


def urdu_char_ratio(text: str) -> float:
    """Fraction of non-whitespace characters belonging to Urdu/Arabic Unicode blocks."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    urdu_count = sum(1 for c in chars if URDU_CHAR_RE.match(c))
    return urdu_count / len(chars)


def is_wiki_city_stub(text: str, max_len: int = 800) -> bool:
    """Heuristic check for short machine-generated Urdu Wikipedia city stubs."""
    if len(text) > max_len:
        return False
    hits = sum(1 for p in WIKI_STUB_PATTERNS if p in text)
    return hits >= 2


if __name__ == "__main__":
    samples = [
        ("<p>علي و موسى &amp; كتاب</p>", "علی و موسی & کتاب"),
        ("سال ۱۹۹۸ اور \uFFFDمكه\x07", "سال 1998 اور مکہ"),
        ("بے\u200cشک   ایک   ٹیسٹ\n\n\n\nدوسرا", "بے\u200cشک ایک ٹیسٹ\n\nدوسرا"),
    ]
    for i, (raw, expected) in enumerate(samples, 1):
        got = normalize_urdu(raw)
        assert got == expected, f"Test {i} failed: got {got!r}, expected {expected!r}"
    print("All normalize_urdu self-tests passed.")
