"""Step 3: job description -> structured JSON (title, requirements, responsibilities, ATS keywords)."""
import re
from typing import Any, Dict, List

import config
import prompts
from ground import appears_in, dedupe
from llm import LLMFormatError, run_json

_STOP = set("""a an the and or of to in for with on at by from as is are be will we you our your their this that
experience years year work team teams ability strong skills skill knowledge good excellent etc including such
using use must should have has can plus preferred required responsibilities requirements role job company
looking join about who what""".split())


def fallback_keywords(text: str, limit: int = 15) -> List[str]:
    """Used when the model fails: frequent technical-looking tokens (Capitalised, camelCase, C++, .NET, with digits)."""
    toks = re.findall(r"[A-Za-z][A-Za-z0-9+#.\-]{1,}", text)
    cand = [t.strip(".-") for t in toks
            if t.lower() not in _STOP and (t[0].isupper() or any(c in t for c in "+#.") or any(c.isdigit() for c in t))]
    freq: Dict[str, int] = {}
    for t in cand:
        freq[t.lower()] = freq.get(t.lower(), 0) + 1
    ranked = sorted(freq, key=lambda k: -freq[k])
    original = {t.lower(): t for t in cand}
    return [original[k] for k in ranked[:limit]]


def parse_job_description(text: str, llm) -> Dict[str, Any]:
    """Ask the model for title, required/preferred skills, responsibilities and keywords; keep only keywords literally in the posting."""
    text = text[:config.MAX_SOURCE_CHARS]
    jd = {"title": "", "company": "", "required_skills": [], "preferred_skills": [], "responsibilities": [],
          "keywords": [], "_warnings": []}
    try:
        data = run_json(llm, prompts.JD_SYSTEM, prompts.JD_HUMAN, {"shape": prompts.JD_SHAPE, "text": text})
        jd["title"] = str(data.get("title") or "").strip()
        jd["company"] = str(data.get("company") or "").strip()
        jd["responsibilities"] = dedupe(data.get("responsibilities") or [])[:10]
        # grounding: every keyword/skill must literally occur in the posting
        for key in ("required_skills", "preferred_skills", "keywords"):
            vals = data.get(key) or []
            vals = vals if isinstance(vals, list) else [vals]
            jd[key] = [v for v in dedupe(vals) if appears_in(v, text)][:25]
    except LLMFormatError as exc:
        jd["_warnings"].append(str(exc))
    header = next((ln for ln in text.splitlines() if ln.strip()), "")
    bullet_lines = " ".join(ln for ln in text.splitlines() if re.match(r"^\s*[-\u2022*]\s", ln))
    for key in ("required_skills", "preferred_skills", "keywords"):
        # role words that appear in the title but in no requirement bullet (e.g. "Backend") are not skills
        jd[key] = [k for k in jd[key] if not (appears_in(k, header) and not appears_in(k, bullet_lines))]
    if not (jd["required_skills"] or jd["keywords"]):
        jd["keywords"] = fallback_keywords(text)
        jd["_warnings"].append("used regex fallback for keywords")
    if not jd["title"]:
        jd["title"] = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")[:80]
    jd["keywords"] = dedupe(jd["required_skills"] + jd["preferred_skills"] + jd["keywords"])
    jd["_text"] = text
    return jd


def all_keywords(jd: Dict[str, Any]) -> List[str]:
    """Required + preferred + ATS keywords of the job as one de-duplicated list."""
    return dedupe(jd.get("required_skills", []) + jd.get("preferred_skills", []) + jd.get("keywords", []))
