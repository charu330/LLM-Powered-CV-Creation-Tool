"""Step 5: ATS compatibility + keyword optimisation feedback (deterministic, instant, recomputed after every edit)."""
from typing import Any, Dict, List

from ground import dedupe, has_keyword_any


def cv_text(cv: Dict[str, Any]) -> str:
    """Plain text of everything an ATS parser would read."""
    c = cv.get("contact", {})
    parts: List[str] = [cv.get("name", ""), c.get("email", ""), c.get("phone", ""), c.get("location", ""),
                        " ".join(c.get("links", [])), cv.get("summary", "")]
    for e in cv.get("education", []):
        parts += [e.get("degree", ""), e.get("institution", ""), e.get("dates", ""), e.get("details", "")]
    for j in cv.get("experience", []):
        parts += [j.get("title", ""), j.get("company", ""), j.get("dates", "")] + list(j.get("bullets", []))
    parts += list(cv.get("skills", [])) + list(cv.get("achievements", []))
    parts += [g.get("name", "") for g in cv.get("skill_groups", []) if g.get("name") != "Key skills for this role"]
    for ex in cv.get("extra_sections", []):
        parts += [ex.get("heading", "")] + list(ex.get("lines", []))
    for p in cv.get("projects", []):
        parts += [p.get("name", ""), p.get("description", "")] + list(p.get("bullets", []))
    return "\n".join(x for x in parts if x).replace("**", "")


def ats_report(cv: Dict[str, Any], jd: Dict[str, Any]) -> Dict[str, Any]:
    """Keyword coverage (required skills weigh 2x) + structural checks."""
    text = cv_text(cv)
    req = dedupe(jd.get("required_skills", []))
    req_l = {r.lower() for r in req}
    rest = [k for k in dedupe(jd.get("preferred_skills", []) + jd.get("keywords", [])) if k.lower() not in req_l]
    weights = [(k, 2) for k in req] + [(k, 1) for k in rest]
    total = sum(w for _, w in weights)
    matched = [k for k, _ in weights if has_keyword_any(text, k)]
    missing = [k for k, _ in weights if k not in matched]
    got = sum(w for k, w in weights if k in matched)
    keyword_score = round(100.0 * got / total) if total else 100

    words = len(text.split())
    c = cv.get("contact", {})
    checks = [
        ("contact: email present", bool(c.get("email"))),
        ("contact: phone present", bool(c.get("phone"))),
        ("section: Experience or Projects", bool(cv.get("experience") or cv.get("projects"))),   # a new graduate has projects, not jobs
        ("section: Education", bool(cv.get("education"))),
        ("section: Skills", bool(cv.get("skills"))),
        ("summary present and <= 80 words", 0 < len(cv.get("summary", "").split()) <= 80),
        ("length 120-900 words (about 1-2 pages)", 120 <= words <= 900),
    ]
    struct_score = round(100.0 * sum(1 for _, ok in checks if ok) / len(checks))
    overall = round(0.7 * keyword_score + 0.3 * struct_score)
    return {"overall": overall, "keyword_score": keyword_score, "structure_score": struct_score,
            "matched": matched, "missing": missing, "checks": checks, "words": words}


def format_report(rep: Dict[str, Any]) -> str:
    """Plain-text summary of an ATS report: score, matched/missing keywords and the pass/fail checks."""
    lines = ["ATS score %d/100  (keywords %d%%, structure %d%%, %d words)" % (
        rep["overall"], rep["keyword_score"], rep["structure_score"], rep["words"])]
    lines.append("  matched keywords: " + (", ".join(rep["matched"]) or "-"))
    lines.append("  missing keywords: " + (", ".join(rep["missing"]) or "-"))
    for name, ok in rep["checks"]:
        if not ok:
            lines.append("  [!] " + name)
    return "\n".join(lines)
