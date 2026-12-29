"""Model B (Llama 2, reviewer): independent fact-check of Model A's (Gemma's) rewrites.

The reviewer is not asked an open "is this faithful?" question (a 7B model answers that unreliably). The code first
computes which words the rewrite ADDS compared with the original, and Model B decides whether any of them is a new
fact. Its answer is then verified: a word it flags only counts if it appears nowhere in the candidate's own CV text."""
import re
from typing import List, Tuple

import prompts
from llm import LLMFormatError, run_json

_STOP = set("""the and for with that this from into over under using use used via per also but not are was were has have had
will can its their our your you who all any more most other than then them they these those out off onto upon while
across within through between among about each such both either neither which what when where how why""".split())


def _tokens(text: str) -> List[str]:
    """Lower-case word tokens (keeps + # . / - inside words)."""
    return re.findall(r"[a-z][a-z0-9+#./-]*", (text or "").lower())


def new_words(original: str, rewrite: str) -> List[str]:
    """Content words in `rewrite` that are not in `original` (inflections like design/designed count as the same word)."""
    orig = set(_tokens(original))
    prefixes = {t[:5] for t in orig}
    out: List[str] = []
    for t in _tokens(rewrite):
        t = t.strip("./-")
        if len(t) > 2 and t not in _STOP and t not in orig and t[:5] not in prefixes and t not in out:
            out.append(t)
    return out


def _in_source(word: str, source_tokens: set, prefixes: set) -> bool:
    """True if the word, or another word with the same first 5 letters, is in the source."""
    return word in source_tokens or (len(word) >= 5 and word[:5] in prefixes)


def _truthy(value) -> bool:
    """True for yes/true/y/1 (model answers vary)."""
    return str(value).strip().lower() in ("yes", "true", "y", "1")


def judge(reviewer, original: str, rewrite: str, source: str = "") -> Tuple[bool, str]:
    """Return (faithful, reason). reason is 'no new words' when nothing needed checking and 'reviewer unavailable'
    when model B gave no parseable verdict (fails open: the deterministic guards in tailor.py have already run)."""
    nw = new_words(original, rewrite)
    if not nw:
        return True, "no new words"
    try:
        data = run_json(reviewer, prompts.JUDGE_SYSTEM, prompts.JUDGE_HUMAN,
                        {"original": original, "rewrite": rewrite, "new_words": ", ".join(nw), "shape": prompts.JUDGE_SHAPE})
    except LLMFormatError:
        return True, "reviewer unavailable"
    if "adds_new_facts" not in data:
        return True, "reviewer unavailable"
    reason = str(data.get("reason") or "").strip()
    if not _truthy(data.get("adds_new_facts")):
        return True, reason
    flagged = data.get("offending_words") or []
    flagged = [str(w).lower().strip(" .,") for w in (flagged if isinstance(flagged, list) else [flagged])]
    flagged = [part for w in flagged for part in re.split(r"[/,]", w) if part]       # 'aws/gcp' -> aws, gcp
    candidates = [w for w in flagged if any(w == n or w in n or n in w for n in nw)] or nw
    src = set(_tokens(source))
    prefixes = {t[:5] for t in src}
    unsupported = [w for w in candidates if not _in_source(w, src, prefixes)]
    if not unsupported:      # model B flagged only words the candidate's own CV already contains -> not a fabrication
        return True, "flagged words are in the CV: %s" % ", ".join(candidates[:3])
    return False, "adds %s%s" % (", ".join(unsupported[:3]), (" - " + reason) if reason else "")
