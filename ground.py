"""Grounding helpers: keep a 1B model honest by checking its output against the user's own source text."""
import re
from typing import Iterable, List

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?%?")


def norm(text: str) -> str:
    """Lower-case text reduced to letters, digits and + # . so two strings can be compared loosely."""
    return re.sub(r"[^a-z0-9+#.]+", " ", (text or "").lower()).strip()


def numbers_in(text: str) -> List[str]:
    """Every number in the text, keeping a % sign and thousands separators."""
    return [n.rstrip(".,") for n in _NUM.findall(text or "")]


def ungrounded_numbers(new_text: str, source_text: str) -> List[str]:
    """Numbers that appear in `new_text` but nowhere in the source (invented metrics)."""
    src = set(numbers_in(source_text))
    return [n for n in numbers_in(new_text) if n not in src]


def appears_in(needle: str, haystack: str) -> bool:
    """True when the phrase (or all of its words) occurs in the haystack."""
    n, h = norm(needle), norm(haystack)
    if not n:
        return False
    if n in h:
        return True
    words = [w for w in n.split() if len(w) > 2]
    return bool(words) and all(w in h for w in words)


def keyword_regex(keyword: str):
    """Word-boundary regex that also works for C++, C#, .NET, Node.js. A plain word may carry a plural ending
    ("Ventilators" matches "ventilator" and vice versa)."""
    kw = keyword.strip()
    if len(kw) > 3 and kw[-1].isalpha():
        stem = kw[:-1] if kw.lower().endswith("s") and not kw.lower().endswith("ss") else kw
        return re.compile(r"(?<![A-Za-z0-9+#])" + re.escape(stem) + r"(?:s|es)?(?![A-Za-z0-9+#])", re.IGNORECASE)
    return re.compile(r"(?<![A-Za-z0-9+#])" + re.escape(kw) + r"(?![A-Za-z0-9+#])", re.IGNORECASE)


def has_keyword(text: str, keyword: str) -> bool:
    """True if the keyword occurs as a whole word/phrase (see keyword_regex)."""
    return bool(keyword.strip()) and bool(keyword_regex(keyword).search(text or ""))


def keyword_parts(keyword: str) -> List[str]:
    """'Scripting (Python/Go)' -> ['Scripting (Python/Go)', 'Scripting', 'Python', 'Go']; the full phrase comes first."""
    parts = [p.strip() for p in re.split(r"[(),/]", keyword) if p.strip()]
    return list(dict.fromkeys([keyword.strip()] + parts))


def has_keyword_any(text: str, keyword: str) -> bool:
    """A compound keyword counts as present if the phrase or any one of its parts is in the text.
    Two-letter parts ('Go') must match case-sensitively so they cannot hit ordinary words."""
    for p in keyword_parts(keyword):
        if len(p) < 3:
            if re.search(r"(?<![A-Za-z0-9+#])" + re.escape(p) + r"(?![A-Za-z0-9+#])", text or ""):
                return True
        elif has_keyword(text, p):
            return True
    return False


def dedupe(items: Iterable[str]) -> List[str]:
    """Remove blanks and case-insensitive duplicates, keeping the first spelling and the order."""
    seen, out = set(), []
    for it in items:
        s = str(it).strip()
        if s and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def mostly_in(text: str, source: str, threshold: float = 0.6) -> bool:
    """True if at least `threshold` of the longer words of `text` occur in `source` (filters invented / looping lines)."""
    words = [w for w in norm(text).split() if len(w) > 3]
    if not words:
        return norm(text) in norm(source)
    src = set(norm(source).split())
    return sum(1 for w in words if w in src) / len(words) >= threshold


def words_present(needle: str, haystack: str) -> bool:
    """True if every word of `needle` occurs as a WHOLE token in `haystack` ('Go' must not match 'going')."""
    nt = [w for w in norm(needle).split() if w]
    ht = set(norm(haystack).split())
    return bool(nt) and all(w in ht for w in nt)
