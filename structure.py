"""Deterministic layout parsing for real-world resumes (wrapped PDF lines, section headers, dated job headers).

Small models cannot be trusted with page layout: a PDF wraps long bullets over several lines and a 1B model reads the
first wrapped line as the whole bullet. This module rejoins wrapped lines and cuts the text into sections so the LLMs
only ever see (and are checked against) complete, correctly delimited text."""
import re
from typing import Any, Dict, List, Optional, Tuple

_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
# A date such as "Mar 2021", "03/2021" or "2021"; a range joins two of them with a dash or "to" ("2019 - Present", "Jan 2020 to Mar 2021").
_DATE = r"(?:(?:%s|\d{1,2}/)\s*)?(?:19|20)\d\d" % _MONTH
_NOW = r"Present|Current|Now|Today|Ongoing|Till\s+date|To\s+date"
DATE_RANGE = re.compile(r"(%s)\s*(?:[–—-]|\bto\b)\s*(%s|%s)" % (_DATE, _DATE, _NOW), re.I)
BULLET = re.compile(r"^\s*[-•*▪–·◦○●■➢►‣✓]\s+(.*\S)\s*$")
CATEGORY = re.compile(r"^[A-Z][\w &/+.-]{2,45}:\s")

# Words that identify a section heading, grouped by the section they open. Any other heading becomes an "extra" section
# that is carried through to the output unchanged (Languages, Volunteering, Publications ...), so nothing is lost.
_SECTION_WORDS = {
    "summary": ("summary", "profile", "objective", "about"),
    "skills": ("skill", "technologies", "competenc", "expertise"),
    "experience": ("experience", "employment", "work history", "career history", "internship"),
    "projects": ("project",),
    "education": ("education", "academic", "qualification"),
    "certifications": ("certif", "achievement", "award", "honors", "honours", "licen", "accomplishment"),
}
# Every word that may appear in a mixed-case heading such as "Professional Work Experience" or "Licenses & Certifications".
_HEADING_VOCAB = set("""summary professional profile objective about me career skills technical key core competencies technologies
tools expertise experience work employment history relevant projects project academic education qualifications certifications
certificates licenses licences awards achievements honors honours accomplishments languages volunteer volunteering publications
interests hobbies references leadership activities extracurricular training courses additional information personal details
selected and of""".split())


def is_section_header(line: str) -> bool:
    """A short line that is all capitals, or made only of heading words ("Work Experience", "Key Skills")."""
    t = line.strip().rstrip(":").strip()
    if not t or len(t) > 45 or BULLET.match(line) or DATE_RANGE.search(t):
        return False
    if t.isupper() and any(c.isalpha() for c in t):
        return True
    words = [w for w in re.split(r"[\s&/,]+", t.lower()) if w]
    return bool(words) and all(w in _HEADING_VOCAB for w in words) and any(w not in ("and", "of") for w in words)


def classify(header: str) -> str:
    """Map a heading to one of our section names, or "other" for headings we only carry through."""
    h = header.lower()
    if "volunteer" in h:                       # "Volunteer Experience" is not employment: carry it through as its own section
        return "other"
    for name, words in _SECTION_WORDS.items():
        if any(w in h for w in words):
            return name
    return "other"


def _is_continuation(prev: str, cur: str) -> bool:
    """A wrapped line: previous line ran to the right margin and the sentence has not finished."""
    if is_section_header(cur) or BULLET.match(cur) or DATE_RANGE.search(cur) or CATEGORY.match(cur):
        return False
    if is_section_header(prev) or len(prev) < 100:
        return False
    return cur[:1].islower() or cur[:1].isdigit() or not prev.rstrip().endswith((".", ";", ":"))


def unwrap_lines(text: str) -> List[str]:
    """Non-empty lines of the text with PDF-wrapped continuation lines joined back together."""
    out: List[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s:
            continue
        if out and _is_continuation(out[-1], s):
            joiner = "" if out[-1].endswith("-") and s[:1].islower() else " "
            out[-1] = out[-1] + joiner + s
        else:
            out.append(s)
    return out


def unwrap_text(text: str) -> str:
    """unwrap_lines() as one string."""
    return "\n".join(unwrap_lines(text))


_LINK_WORDS = {"and", "or", "to", "of", "the", "a", "an", "with", "for", "in", "on", "by", "from", "into", "across", "as", "at"}


def _starts_new_bullet(prev: str, cur: str) -> bool:
    """Without bullet marks a new achievement starts with a capital letter after a line that did not end mid-phrase."""
    if not cur[:1].isupper() and cur[:1] not in "'\"(":
        return False
    if len(cur.split()) <= 3 and not prev.rstrip().endswith((".", ";", "!", "?")):   # a stray word that wrapped ("Value.")
        return False
    last = prev.rstrip().rsplit(" ", 1)[-1].lower().strip(",;:")
    return not (prev.rstrip().endswith((",", ":", "-", "&")) or last in _LINK_WORDS)


def restore_bullets(text: str) -> str:
    """Many PDFs lose their bullet glyphs when the text is extracted, so a job's achievements arrive as plain lines.
    In an experience section that has dated job headers but no bullet marks at all, each achievement is marked as a
    bullet again ("- "): a line that starts with a capital after a finished phrase begins a new one, anything else is a
    wrapped continuation. Resumes whose bullets are intact are only unwrapped (unwrap_lines)."""
    raw = [ln.strip() for ln in text.splitlines() if ln.strip()]
    section, sec_of = None, []
    for ln in raw:
        if is_section_header(ln) and classify(ln) != "other":
            section = classify(ln)
        sec_of.append(section)
    idx = [i for i, ln in enumerate(raw) if sec_of[i] == "experience" and not is_section_header(ln)]
    is_header = lambda ln: len(ln.split()) <= 22 and not BULLET.match(ln) and bool(DATE_RANGE.search(ln))
    if not (idx and not any(BULLET.match(raw[i]) for i in idx) and any(is_header(raw[i]) for i in idx)):
        return "\n".join(unwrap_lines(text))
    out: List[str] = []
    in_job, prev = False, ""
    for i, ln in enumerate(raw):
        if i in idx and is_header(ln):
            in_job = True
            out.append(ln)
        elif i in idx and in_job:
            if out[-1].startswith("- ") and not _starts_new_bullet(prev, ln):
                out[-1] += " " + ln
            else:
                out.append("- " + ln)
        else:
            out.append(ln)
            in_job = in_job and i in idx
        prev = ln
    return "\n".join(unwrap_lines("\n".join(out)))


def split_sections(lines: List[str]) -> Tuple[List[str], Dict[str, List[str]]]:
    """Cut the lines at section headings. Returns (preamble before the first heading, {section: lines}). Known sections
    use their plain name; an unknown heading is stored as "other:<Heading>" so it can be carried through."""
    pre: List[str] = []
    sections: Dict[str, List[str]] = {}
    cur: Optional[str] = None
    for ln in lines:
        # an unknown all-caps line before any real heading is the candidate's NAME ("DANIEL OKAFOR"), not a section
        if is_section_header(ln) and not (cur is None and classify(ln) == "other"):
            cur = classify(ln)
            if cur == "other":
                cur = "other:" + ln.strip().rstrip(":").strip().title()
            elif cur == "certifications":                      # remember the candidate's own word (Awards, Licenses ...)
                sections.setdefault("certifications_heading", [ln.strip().rstrip(":").strip().title()])
            sections.setdefault(cur, [])
        elif cur is None:
            pre.append(ln)
        else:
            sections[cur].append(ln)
    return pre, sections


def split_top_level(text: str, sep: str = ",") -> List[str]:
    """Split on commas that are not inside parentheses (so 'AWS (EC2, S3, VPC)' stays one item)."""
    parts, depth, buf = [], 0, ""
    for ch in text:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == sep and depth == 0:
            parts.append(buf.strip())
            buf = ""
        else:
            buf += ch
    parts.append(buf.strip())
    return [p for p in parts if p]


def split_items(text: str) -> List[str]:
    """Skill list -> items. Commas, semicolons, bullets and pipes all separate items; commas inside brackets do not."""
    text = re.sub(r"\s+[|•·]\s+|;", ",", text)
    return split_top_level(text)


def split_title_company(left: str) -> Tuple[str, str]:
    """'Senior Software Engineer (Platform), Acme Corp' -> (title, company). Tries the usual separators in turn:
    a pipe, a spaced dash, " at ", then the last top-level comma. (The drafter model is asked first; this is the fallback.)"""
    left = left.strip(" ,|")
    for sep in (r"\s+\|\s+", r"\s+[–—-]\s+", r"\s+at\s+"):
        parts = re.split(sep, left, maxsplit=1, flags=re.I)
        if len(parts) == 2 and parts[0].strip() and parts[1].strip():
            return parts[0].strip(" ,"), parts[1].strip(" ,")
    pieces = split_top_level(left.strip(" ,"))
    if len(pieces) >= 2:
        return ", ".join(pieces[:-1]), pieces[-1]
    return left.strip(" ,"), ""


def parse_jobs(lines: List[str]) -> List[Dict[str, Any]]:
    """A job header is a non-bullet line carrying a date range; the bullets that follow belong to it."""
    jobs: List[Dict[str, Any]] = []
    for ln in lines:
        m = None if BULLET.match(ln) else DATE_RANGE.search(ln)
        if m:
            left = ln[:m.start()].strip(" ,|")
            rest = ln[m.end():].strip()
            loc = rest.lstrip("|").strip() if rest.startswith("|") else ""
            jobs.append({"header": ln, "left": left, "dates": m.group(0), "location": loc, "bullets": []})
        elif jobs:
            b = BULLET.match(ln)
            if b:
                jobs[-1]["bullets"].append(b.group(1))
    return jobs


def parse_projects(lines: List[str]) -> List[Dict[str, Any]]:
    """A project is a non-bullet line (name, optionally followed by a role); bullets attach to the latest one.
    A one-line project ("Order Tracker - a tool that ...") has no bullets: the text after the first spaced dash or colon
    becomes its description, so it is kept rather than lost."""
    projects: List[Dict[str, Any]] = []
    for ln in lines:
        b = BULLET.match(ln)
        if b and projects:
            projects[-1]["bullets"].append(b.group(1))
        elif not b:
            projects.append({"name": ln.strip(), "description": "", "bullets": []})
    for p in projects:
        if not p["bullets"]:
            parts = re.split(r"\s+[–—-]\s+|:\s+", p["name"], maxsplit=1)
            if len(parts) == 2:
                p["name"], p["description"] = parts[0].strip(), parts[1].strip()
    return projects


def parse_skill_groups(lines: List[str]) -> List[Dict[str, Any]]:
    """Lines like "Languages: Python, Go" -> [{"name", "items"}]."""
    groups: List[Dict[str, Any]] = []
    for ln in lines:
        if CATEGORY.match(ln):
            name, _, rest = ln.partition(":")
            groups.append({"name": name.strip(), "items": split_items(rest)})
        elif groups:
            groups[-1]["items"] += split_items(ln)
        else:
            groups.append({"name": "Skills", "items": split_items(BULLET.match(ln).group(1) if BULLET.match(ln) else ln)})
    return groups


def parse_certifications(lines: List[str]) -> List[str]:
    """Certification/award lines (bullets or " | " separated) as a flat list."""
    items: List[str] = []
    for ln in lines:
        b = BULLET.match(ln)
        for piece in re.split(r"\s+\|\s+", b.group(1) if b else ln):
            if piece.strip():
                items.append(piece.strip())
    return items


def parse(text: str) -> Dict[str, Any]:
    """Deterministic layout parse of a resume: preamble, sections, dates; no model involved."""
    lines = unwrap_lines(text)
    pre, sections = split_sections(lines)
    return {
        "lines": lines,
        "preamble": pre,
        "summary": " ".join(sections.get("summary", [])),
        "skill_groups": parse_skill_groups(sections.get("skills", [])),
        "experience": parse_jobs(sections.get("experience", [])),
        "projects": parse_projects(sections.get("projects", [])),
        "certifications": parse_certifications(sections.get("certifications", [])),
        "certifications_heading": (sections.get("certifications_heading") or ["Certifications"])[0],
        "education_lines": sections.get("education", []),
        # headings we do not model (Languages, Volunteering ...): kept verbatim so no part of the resume is dropped
        "extra_sections": [{"heading": k[6:], "lines": [re.sub(r"^\s*[-•*▪–·◦○●■➢►‣✓]\s+", "", v) for v in vals]}
                           for k, vals in sections.items() if k.startswith("other:") and vals],
    }
