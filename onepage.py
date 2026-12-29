"""One-page fit. Compact styling first; if the CV still spills onto page 2, the LEAST job-relevant bullets are dropped
one at a time (never reworded, never invented) until it fits. Every dropped line is reported in the changes file."""
import copy
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from tailor import _STOP, _jd_text_vocab, _split_sentences, _tokens

MIN_BULLETS_FIRST_JOB = 4        # the current / most recent job keeps at least this many bullets
MIN_BULLETS_OTHER = 1            # every other job and project keeps at least one
MIN_SUMMARY_SENTENCES = 3


def _score(text: str, vocab: set) -> int:
    """Fallback relevance: how many distinct job-posting words the line contains."""
    return len({t for t in _tokens(text) if t in vocab and t not in _STOP})


def _candidates(cv: Dict[str, Any], rel: Callable[[str], float]) -> List[Tuple[float, int, str, int, int]]:
    """(relevance, age rank, kind, entry index, bullet index) of every line that may still be dropped.
    Lowest relevance goes first; among equals the older entry goes first."""
    out = []
    for ji, j in enumerate(cv.get("experience", [])):
        keep = MIN_BULLETS_FIRST_JOB if ji == 0 else MIN_BULLETS_OTHER
        bl = j.get("bullets", [])
        if len(bl) > keep:
            bi = len(bl) - 1                                  # bullets are already ordered most relevant first
            out.append((rel(bl[bi]), -ji, "experience", ji, bi))
    for pi, p in enumerate(cv.get("projects", [])):
        bl = p.get("bullets", [])
        if len(bl) > MIN_BULLETS_OTHER:
            bi = len(bl) - 1
            out.append((rel(bl[bi]), -(len(cv.get("experience", [])) + pi) - 10, "project", pi, bi))
    sents = _split_sentences(cv.get("summary", ""))
    if len(sents) > MIN_SUMMARY_SENTENCES:
        out.append((rel(sents[-1]), -99, "summary", 0, len(sents) - 1))
    return sorted(out)


def _drop(cv: Dict[str, Any], cand: Tuple[int, int, str, int, int]) -> str:
    """Remove the chosen line from the CV and return a readable description of what was removed."""
    _, _, kind, ei, bi = cand
    if kind == "summary":
        sents = _split_sentences(cv["summary"])
        gone = sents.pop(bi)
        cv["summary"] = " ".join(sents)
        return "Summary: " + gone
    holder = cv["experience"][ei] if kind == "experience" else cv["projects"][ei]
    label = (holder.get("title", "") + " - " + holder.get("company", "")) if kind == "experience" else "Project " + holder.get("name", "")
    return "%s: %s" % (label, holder["bullets"].pop(bi))


def count_pages(pdf_path: str) -> int:
    """Number of pages in a PDF (pdfplumber, with a regex fallback)."""
    try:
        import pdfplumber
        with pdfplumber.open(pdf_path) as pdf:
            return len(pdf.pages)
    except Exception:
        data = open(pdf_path, "rb").read()
        return max(1, len(re.findall(rb"/Type\s*/Page[^s]", data)))


SIZES = (10.2, 9.9, 9.6, 9.3)      # body size in pt, largest first; 9.3 is the smallest still comfortable to read


def fit_one_page(cv: Dict[str, Any], jd: Dict[str, Any], pages_of: Callable[..., int],
                 max_steps: int = 30, scorer: Optional[Callable[[str], float]] = None) -> Tuple[Dict[str, Any], List[str], float]:
    """`pages_of(cv, pt)` renders the CV at body size `pt` and returns its page count (0 = cannot measure).
    Content is kept whole and the font is shrunk first (never below SIZES[-1]); only then are the least relevant bullets
    dropped one at a time. Returns (cv, dropped lines, body size in pt).
    `scorer(text)` is the relevance of a line to the job (LlamaIndex similarity); default = number of job-posting words."""
    work = copy.deepcopy(cv)
    vocab = _jd_text_vocab(jd or {})
    rel = scorer or (lambda t: _score(t, vocab))
    dropped: List[str] = []
    for pt in SIZES:
        pages = pages_of(work, pt)
        if pages <= 1:
            return work, dropped, pt
    pt = SIZES[-1]
    for _ in range(max_steps):
        cands = _candidates(work, rel)
        if not cands:
            break
        dropped.append(_drop(work, cands[0]))
        if pages_of(work, pt) <= 1:
            break
    return work, dropped, pt
