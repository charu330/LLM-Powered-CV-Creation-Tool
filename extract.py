"""Step 2: resume text -> structured JSON (hybrid: regex for contact details, Gemma via LangChain for the rest)."""
import re
from typing import Any, Dict, List

import config
import prompts
import structure
from ground import appears_in, dedupe, mostly_in, norm
from llm import LLMFormatError, run_json

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\w])\+?\(?\d[\d\s().-]{7,18}\d(?![\w])")
_YEAR = re.compile(r"^(?:19|20)\d\d$")
LINK = re.compile(r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com|gitlab\.com)/[\w\-./%]+", re.I)


def empty_cv() -> Dict[str, Any]:
    """A CV dict with every field present but empty (the shape used everywhere else)."""
    return {"name": "", "contact": {"email": "", "phone": "", "location": "", "links": []}, "summary": "",
            "education": [], "experience": [], "skills": [], "achievements": [], "projects": [], "extra_sections": []}


def regex_contact(text: str) -> Dict[str, Any]:
    """Pull email, phone and links out of the raw text with regular expressions (no model needed)."""
    email = EMAIL.search(text)
    phones = [m.group(0).strip() for m in PHONE.finditer(text)
              if 9 <= len(re.sub(r"\D", "", m.group(0))) <= 15
              and not all(_YEAR.match(t) for t in re.findall(r"\d+", m.group(0)))]   # skip "2015 - 2019 2021"
    return {"email": email.group(0) if email else "", "phone": phones[0] if phones else "",
            "links": dedupe(m.group(0) for m in LINK.finditer(text))}


def preamble_identity(preamble: List[str]) -> Dict[str, str]:
    """Name and location straight from the header block (the lines above the first section heading), no model needed.
    The name is the first short line without digits or "@"; the location is the first "|"-separated chunk of the contact
    line that is not an email, phone number or link."""
    name = next((ln.strip() for ln in preamble if 1 <= len(ln.split()) <= 5 and not re.search(r"[\d@]", ln)), "")
    if name.isupper():
        name = name.title()                                  # "DANIEL OKAFOR" -> "Daniel Okafor"
    location = ""
    for ln in preamble:
        for chunk in re.split(r"\s+[|•·]\s+", ln):
            c = chunk.strip()
            if c and c != name and not EMAIL.search(c) and not LINK.search(c) and not re.search(r"\d{4,}|www\.|https?:", c) \
                    and len(c.split()) <= 5 and re.search(r"[A-Za-z]", c) and not c.isupper():
                location = c
                break
        if location:
            break
    return {"name": name, "location": location}


def _s(v: Any) -> str:
    """Value as a stripped string ("" for None)."""
    return str(v).strip() if v is not None else ""


def _list(v: Any) -> List[Any]:
    """Value as a list (wraps a single item, empty list for None/"")."""
    return v if isinstance(v, list) else ([] if v in (None, "") else [v])


def _clean_education(items: Any, text: str) -> List[Dict[str, str]]:
    """Keep only education entries whose institution/degree really appears in the source text."""
    out = []
    for it in _list(items):
        if not isinstance(it, dict):
            continue
        e = {k: _s(it.get(k)) for k in ("degree", "institution", "dates", "details")}
        if (e["institution"] or e["degree"]) and appears_in(e["institution"] or e["degree"], text):
            out.append(e)
    return out


_EDU_WORDS = re.compile(r"\b(b\.?tech|b\.?e\.?|b\.?sc|m\.?sc|m\.?tech|mba|bachelor|master|ph\.?d|diploma|university|college|institute|school)\b", re.I)


def _dedupe_jobs(jobs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The same job is often returned twice (with different bullet counts); merge, keeping the fuller record."""
    out: List[Dict[str, Any]] = []
    for j in jobs:
        dup = next((o for o in out if norm(o["company"]) == norm(j["company"]) and
                    (norm(o["title"]) == norm(j["title"]) or not o["title"] or not j["title"])), None)
        if dup is None:
            out.append(j)
        else:
            for k in ("title", "dates"):
                dup[k] = dup[k] or j[k]
            if len(j["bullets"]) > len(dup["bullets"]):
                dup["bullets"] = j["bullets"]
    return out


def _clean_experience(items: Any, text: str) -> List[Dict[str, Any]]:
    """Keep only jobs and bullets that are grounded in the source text; drops duplicates and looping output."""
    out = []
    for it in _list(items):
        if not isinstance(it, dict):
            continue
        bullets = dedupe(b for b in (_s(b) for b in _list(it.get("bullets"))) if b and mostly_in(b, text))
        bullets = bullets[:config.MAX_BULLETS_PER_JOB]
        e = {"title": _s(it.get("title")), "company": _s(it.get("company")), "dates": _s(it.get("dates")),
             "bullets": bullets}
        # grounding: drop jobs whose company/title never appears in the source (hallucination guard for small models)
        if (e["company"] or e["title"]) and appears_in(e["company"] or e["title"], text) \
                and not _is_bullet_line(e["title"] or e["company"], text) and len(e["title"].split()) <= 9 \
                and not _EDU_WORDS.search(e["title"] + " " + e["company"]) \
                and not _is_section_header(e["title"] or e["company"]):     # a degree / university is not a job
            out.append(e)
    out = _dedupe_jobs(out)
    _recover_bullets(out, text)
    return out


def _clean_projects(items: Any, text: str) -> List[Dict[str, str]]:
    """Keep only projects whose name appears in the source text."""
    out = []
    for it in _list(items):
        if isinstance(it, dict) and _s(it.get("name")) and appears_in(_s(it.get("name")), text):
            out.append({"name": _s(it.get("name")), "description": _s(it.get("description"))})
    return out


_BULLET = re.compile(r"^\s*[-\u2022*\u25aa\u2013]\s+(.*\S)\s*$")


def _source_bullets(text: str) -> List[str]:
    """Every bullet line of the source resume, bullet marker removed."""
    return [m.group(1) for m in (_BULLET.match(ln) for ln in text.splitlines()) if m]


def _is_bullet_line(value: str, text: str) -> bool:
    """True when `value` is (part of) a bullet line of the source, i.e. the model mistook a bullet for a job title."""
    v = norm(value)
    return bool(v) and any(v in norm(b) or norm(b) in v for b in _source_bullets(text) if len(norm(b)) > 12)


_HEADERS = {"summary", "experience", "work experience", "education", "skills", "achievements", "projects",
            "certifications", "awards", "technical skills", "professional experience", "profile"}


def _is_section_header(line: str) -> bool:
    """True for a known heading ("Experience") or a short ALL-CAPS line."""
    t = line.strip().rstrip(":").strip()
    return bool(t) and (t.lower() in _HEADERS or (t.isupper() and len(t) < 40 and any(c.isalpha() for c in t)))


_DATE = re.compile(r"\b(?:19|20)\d\d\b|\bpresent\b", re.I)


def _looks_like_job_header(line: str) -> bool:
    """True for a short non-bullet line containing a date range (title/company/dates line)."""
    return bool(line.strip()) and len(line.split()) <= 14 and bool(_DATE.search(line)) and not _BULLET.match(line)


def _recover_bullets(jobs: List[Dict[str, Any]], text: str) -> None:
    """Small models drop bullets. Re-attach the source's own bullet lines to each job by position in the text."""
    lines = text.splitlines()
    starts = []
    for j in jobs:
        key = j.get("company") or j.get("title") or ""
        idx = next((i for i, ln in enumerate(lines) if key and appears_in(key, ln) and not _BULLET.match(ln)), None)
        starts.append(idx)
    order = sorted((i, k) for k, i in enumerate(starts) if i is not None)
    for pos, (start, k) in enumerate(order):
        end = order[pos + 1][0] if pos + 1 < len(order) else len(lines)
        found = []
        for ln in lines[start + 1:end]:
            m = _BULLET.match(ln)
            if m:
                found.append(m.group(1))
            elif _is_section_header(ln) or _looks_like_job_header(ln):   # stop at EDUCATION/SKILLS/... or an unlisted job
                break
        if len(found) > len(jobs[k]["bullets"]):
            jobs[k]["bullets"] = found


def _dedupe_education(items: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Merge duplicate education entries and drop "details" that merely repeat the dates."""
    out: List[Dict[str, str]] = []
    for e in items:
        if e["details"] and norm(e["details"]) == norm(e["dates"]):
            e["details"] = ""
        key = norm(e["institution"] or e["degree"])
        dup = next((o for o in out if key and (key in norm(o["institution"] or o["degree"])
                                              or norm(o["institution"] or o["degree"]) in key)), None)
        if dup is None:
            out.append(e)
        else:                                   # merge: keep the more complete record
            for k, v in e.items():
                if len(v) > len(dup[k]):
                    dup[k] = v
    return out


def _jobs_from_headers(headers: List[Dict[str, Any]], llm, warnings: List[str]) -> List[Dict[str, Any]]:
    """Jobs are anchored to the dated header lines found by structure.py. The LLM only splits each header into
    title / company (a tiny task a 1B model does well); its answer is accepted only if it reproduces exactly the words
    of the header, otherwise a deterministic comma split is used."""
    jobs = []
    for h in headers:
        title, company = "", ""
        try:
            data = run_json(llm, prompts.HEADER_SYSTEM, prompts.HEADER_HUMAN, {"line": h["left"], "shape": prompts.HEADER_SHAPE})
            title, company = _s(data.get("title")), _s(data.get("company"))
        except LLMFormatError as exc:
            warnings.append("job header: %s" % exc)
        if not (title and company and sorted(norm(title + " " + company).split()) == sorted(norm(h["left"]).split())):
            title, company = structure.split_title_company(h["left"])
        jobs.append({"title": title, "company": company, "dates": h["dates"], "location": h["location"],
                     "bullets": list(h["bullets"])})
    return _dedupe_jobs(jobs)


def extract_resume(text: str, llm, use_structure: bool = True) -> Dict[str, Any]:
    """Structure first (wrapped lines rejoined, sections and dated job headers found deterministically), then one small
    LLM call per field group; a failed call leaves that section empty instead of aborting."""
    text = text[:config.MAX_SOURCE_CHARS]
    if use_structure:
        text = structure.restore_bullets(text)           # also re-joins wrapped lines; restores lost PDF bullet marks
    st = structure.parse(text) if use_structure else None
    cv = empty_cv()
    rc = regex_contact(text)
    cv["contact"].update(rc)
    warnings: List[str] = []
    have = {"experience": bool(st and st["experience"]), "skills": bool(st and st["skill_groups"]),
            "projects": bool(st and st["projects"]), "achievements": bool(st and st["certifications"])}
    # If the layout parse recognised at least two real sections, a section that is missing really is absent from the resume,
    # so the model is not asked to extract it (it would invent one from other text). Unstructured resumes still use the model.
    trusted = bool(st) and (sum(bool(st[k]) for k in ("experience", "skill_groups", "education_lines", "projects", "certifications")) >= 2
                            or any(len(j["bullets"]) >= 2 for j in st["experience"]))      # one well-formed job section is enough
    if trusted:
        have.update({k: True for k in ("education", "experience", "skills", "projects", "achievements")})
    edu_text = "\n".join(st["education_lines"]) if st and st["education_lines"] else text
    cleaners = {
        "education": lambda d: _dedupe_education(_clean_education(d.get("education"), text)),
        "experience": lambda d: _clean_experience(d.get("experience"), text),
        "skills": lambda d: dedupe(_s(x) for x in _list(d.get("skills")) if appears_in(_s(x), text)),
        "achievements": lambda d: dedupe(_s(x) for x in _list(d.get("achievements")) if _s(x) and not _s(x).startswith("<")),
        "projects": lambda d: _clean_projects(d.get("projects"), text),
    }
    for key, task, shape in prompts.EXTRACT_FIELDS:
        if have.get(key):                      # already parsed deterministically; no LLM call needed
            continue
        result, last_err = None, None
        for attempt in range(2 if key in ("education", "experience", "skills") else 1):
            try:
                data = run_json(llm, prompts.EXTRACT_SYSTEM, prompts.EXTRACT_HUMAN,
                                {"task": task, "shape": shape, "text": edu_text if key == "education" else text})
            except LLMFormatError as exc:
                last_err = exc
                continue
            if key == "contact":
                result = {"name": _s(data.get("name")), "location": _s(data.get("location"))}
                break
            result = cleaners[key](data)
            if result:                          # an empty key section (blank / ungrounded entries) gets one more try
                break
        if result is None:
            warnings.append("%s: %s" % (key, last_err))
            continue
        if key == "contact":
            cv["name"] = "" if result["name"].startswith("<") else result["name"]
            cv["contact"]["location"] = "" if result["location"].startswith("<") else result["location"]
        else:
            cv[key] = result
    if st:
        if have["experience"]:
            cv["experience"] = _jobs_from_headers(st["experience"], llm, warnings)
        if have["skills"]:
            cv["skill_groups"] = st["skill_groups"]
            cv["skills"] = dedupe(i for g in st["skill_groups"] for i in g["items"])
        if have["projects"]:
            cv["projects"] = [{"name": p["name"], "description": p.get("description", ""), "bullets": p["bullets"]} for p in st["projects"]]
        if have["achievements"]:
            cv["achievements"] = st["certifications"]
            cv["achievements_heading"] = st["certifications_heading"]
        cv["source_summary"] = st["summary"]
        cv["extra_sections"] = st["extra_sections"]
        if st["education_lines"]:               # lossless: keep the LLM's split only if it reproduces the whole line
            edu = []
            for line in st["education_lines"]:
                cand = next((e for e in cv["education"] if e["institution"] and appears_in(e["institution"], line)), None)
                line_tokens = set(norm(line).split())
                got = set(norm(" ".join(cand.values())).split()) if cand else set()
                if cand and line_tokens and len(line_tokens & got) / len(line_tokens) >= 0.9:
                    edu.append(cand)
                else:
                    edu.append({"degree": line, "institution": "", "dates": "", "details": ""})
            cv["education"] = edu
    if st:
        ident = preamble_identity(st["preamble"])
        cv["name"] = ident["name"] or cv["name"]
        cv["contact"]["location"] = ident["location"] or cv["contact"]["location"]
    if not cv["name"]:                       # fallback: first non-empty line is almost always the name
        first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        cv["name"] = first if len(first.split()) <= 5 else ""
    cv["_warnings"] = warnings
    return cv
