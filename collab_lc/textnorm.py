"""One place that makes free-text research interests case-, width- and whitespace-insensitive.

    normalize_interest("  ARTIFICIAL   Intelligence ")  ->  "artificial intelligence"
    normalize_interest("Ａrtificial Intelligence")        ->  "artificial intelligence"   (full-width letters)
    normalize_interest("A.I., N.L.P.")                    ->  "ai, nlp"

Every entry point that accepts a research domain / interest text calls this first, so
"artificial intelligence", "Artificial intelligence", "Artificial Intelligence" and "ARTIFICIAL INTELLIGENCE"
reach the retrieval code as exactly the same string and therefore give exactly the same output.
"""
import re
import unicodedata

_INVISIBLE = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)   # zero-width / soft hyphen
_DOTTED_ACRONYM = re.compile(r"\b(?:[^\W\d_]\.){2,}")                                 # A.I.  N.L.P.
_DASHES = dict.fromkeys(map(ord, "‐‑‒–—−"), "-")


def normalize_interest(text, acronyms: bool = True) -> str:
    """Unicode-normalise, case-fold and collapse whitespace. Never raises; returns "" for empty input.
    `acronyms=False` keeps dots ("J.R. Smith"), used when matching researcher names."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).translate(_INVISIBLE).translate(_DASHES)
    if acronyms:
        s = _DOTTED_ACRONYM.sub(lambda m: m.group(0).replace(".", ""), s)
    return re.sub(r"\s+", " ", s.casefold()).strip()
