"""One place that turns a user's or model's product-family text into a family code."""
import re

from ..config import FAMILY_NAMES

_CODE_BY_NAME = {name.upper(): code for code, name in FAMILY_NAMES.items()}


def _stem(word):
    if len(word) > 4 and word.endswith("IES"):
        return word[:-3] + "Y"
    return word[:-1] if len(word) > 3 and word.endswith("S") else word


def _words(text):
    return {_stem(w) for w in re.findall(r"[A-Z0-9]+", text.upper()) if w != "AND"}


def match_family(value):
    """Return (code, note). Raises ValueError when the text is unknown or fits several families.

    Codes and exact names need no note. Anything else must share whole words with exactly one family
    ("produce items" does not turn into a guess, "bread" becomes BREAD/BAKERY with a note).
    """
    if isinstance(value, bool):
        raise ValueError("Product family cannot be a boolean.")
    text = str(value).strip()
    if re.fullmatch(r"-?\d+(\.0)?", text):
        code = int(float(text))
        if code not in FAMILY_NAMES:
            raise ValueError(f"Product family code {code} is out of valid range (0-32).")
        return code, None
    if not text or len(text) > 64:
        raise ValueError("Product family string must be 1-64 characters.")
    if text.upper() in _CODE_BY_NAME:
        return _CODE_BY_NAME[text.upper()], None

    asked = _words(text)
    hits = [name for name in _CODE_BY_NAME if asked and asked <= _words(name)]
    if len(hits) == 1:
        return _CODE_BY_NAME[hits[0]], f"'{text}' was read as the product family {hits[0]}."
    if hits:
        raise ValueError(f"'{text}' fits several product families: {', '.join(hits)}. Use the exact name.")
    raise ValueError(f"Unknown product family '{text}'.")
