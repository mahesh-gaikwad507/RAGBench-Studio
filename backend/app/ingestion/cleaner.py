"""Text cleaning. Whitespace/encoding normalisation only; wording is never altered."""
import re
import unicodedata

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK = re.compile(r"([^\W\d_])-\n(?=[a-z])")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # ligatures, nbsp, full-width forms
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL.sub("", text)
    text = _HYPHEN_BREAK.sub(r"\1", text)  # "exam-\nple" -> "example"
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)  # keep paragraph breaks
    return text.strip()
