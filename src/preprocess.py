import re

BANGLA_ONLY = re.compile(r"[^\u0980-\u09FF\s]")


def clean_bangla(text: str) -> str:
    """Keep only Bangla characters and spaces, collapse whitespace."""
    text = str(text)
    text = BANGLA_ONLY.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
