"""Step 4: resume tailoring. Two LLM stages (review -> rewrite) with deterministic guards after each."""
import copy
import re
from typing import Any, Dict, List, Tuple

import prompts
from ats import cv_text
from ground import appears_in, dedupe, has_keyword, has_keyword_any, keyword_parts, numbers_in, ungrounded_numbers, words_present
from verify import _STOP, _tokens
from jd import all_keywords
from llm import LLMFormatError, run_json
from verify import judge


def facts_block(cv: Dict[str, Any]) -> str:
    """Compact fact sheet fed to the model (shorter prompt = better for a 1B model)."""
    lines = []
    for j in cv.get("experience", []):
        lines.append("- %s at %s (%s)" % (j.get("title", ""), j.get("company", ""), j.get("dates", "")))
        lines += ["    * " + b for b in j.get("bullets", [])]
    if cv.get("skills"):
        lines.append("Skills: " + ", ".join(cv["skills"]))
    for e in cv.get("education", []):
        lines.append("Education: %s, %s" % (e.get("degree", ""), e.get("institution", "")))
    if cv.get("achievements"):
        lines.append("Achievements: " + "; ".join(cv["achievements"]))
    return "\n".join(lines)


def template_summary(cv: Dict[str, Any], kw: List[str]) -> str:
    """Deterministic, fully grounded fallback (also used if the model's summary breaks a guard)."""
    jobs = cv.get("experience", [])
    role = jobs[0].get("title", "") if jobs else ""
    skills = dedupe(list(kw)[:5] + list(cv.get("skills", []))[:5])[:5]
    if role and skills:
        return "%s with hands-on experience in %s." % (role, ", ".join(skills))
    return ("Professional with experience in %s." % ", ".join(skills)) if skills else (cv.get("summary") or "")


def _summary_problem(summary: str, cv: Dict[str, Any], source_text: str) -> str:
    """Reason a generated summary must be rejected (invented numbers, unknown terms...), or "" if fine."""
    if not summary:
        return ""
    bad = ungrounded_numbers(summary, source_text)
    if bad:
        return "invented numbers %s" % bad
    if len(summary.split()) > 70:
        return "too long"
    if sum(1 for j in cv.get("experience", []) if j.get("company") and has_keyword(summary, j["company"])) >= 2:
        return "lists employers instead of a profile"
    return ""


def review(cv: Dict[str, Any], jd: Dict[str, Any], llm) -> Dict[str, List[str]]:
    """Stage 1: which job keywords does the candidate truly evidence? Model output is verified against the CV text."""
    kws = all_keywords(jd)
    text = cv_text(cv)
    evidenced: List[str] = [k for k in kws if has_keyword_any(text, k)]      # certain: literal match
    try:
        data = run_json(llm, prompts.REVIEW_SYSTEM, prompts.REVIEW_HUMAN,
                        {"keywords": ", ".join(kws), "facts": facts_block(cv), "shape": prompts.REVIEW_SHAPE})
        for k in data.get("evidenced") or []:
            k = str(k).strip()
            # accept a model-claimed keyword only if it is a real JD keyword AND its words occur in the CV
            if k.lower() in {x.lower() for x in kws} and (has_keyword_any(text, k) or words_present(k, text)):
                evidenced.append(k)
    except LLMFormatError:
        pass
    evidenced = dedupe(evidenced)
    return {"evidenced": evidenced, "gaps": [k for k in kws if k.lower() not in {e.lower() for e in evidenced}]}


_GENERIC = set("""team teams work works working ensure ensuring ensures strong skills skill experience years year support
supporting collaborate collaborating collaborating knowledge ability good great excellent plus preferred required requirement
requirements responsibilities responsibility including include includes related field role join looking seeking ideal candidate
position critical order build building built develop developing developed design designed designing implement implementing
identify identifying improve improving improvement improvements issue issues solve solving solution solutions production
operational operations operation service services system systems tools tool process processes knowledge familiarity
proficiency proficient expertise background degree bachelor based track record consistent""".split())


def jd_vocab(jd: Dict[str, Any]) -> set:
    """Job-specific words (from the parsed requirements / responsibilities / keywords) a rewrite must not inject unless the
    original text already contains them: this is what stops 'network infrastructure' being pasted into a Kubernetes bullet."""
    phrases = (jd.get("required_skills", []) + jd.get("preferred_skills", []) + jd.get("keywords", [])
               + jd.get("responsibilities", []))
    return {t for ph in phrases for t in _tokens(ph) if len(t) > 3 and t not in _STOP and t not in _GENERIC}


def specific_vocab(jd: Dict[str, Any], cv: Dict[str, Any]) -> set:
    """Reframe mode: the job's specific technical terms (BGP, SNMP, firewalls...) that the CV does NOT contain. These can never
    be written into a bullet; every other job word (automation, monitoring, reliability...) may be used where the bullet
    describes that kind of work."""
    toks = {t for ph in jd.get("required_skills", []) + jd.get("preferred_skills", []) for t in _tokens(ph)
            if len(t) > 2 and t not in _STOP and t not in _GENERIC and t not in _BROAD}
    return toks - set(_tokens(cv_text(cv)))


def emphasis_words(jd: Dict[str, Any], cv: Dict[str, Any], cap: int = 14) -> List[str]:
    """Job words Model A is asked to use when the bullet supports them (never a specific skill the CV lacks)."""
    lacking = specific_vocab(jd, cv)
    posting = _tokens(jd.get("_text", ""))
    freq: Dict[str, int] = {}
    for ph in jd.get("responsibilities", []) + jd.get("keywords", []) + jd.get("required_skills", []):
        for t in _tokens(ph):
            if len(t) > 3 and t not in _STOP and t not in _GENERIC and t not in _BROAD and t not in lacking:
                freq[t] = freq.get(t, 0) + 1 + posting.count(t)
    return [t for t, _ in sorted(freq.items(), key=lambda kv: -kv[1])][:cap]


def _injected(new: str, allowed_text: str, vocab: set) -> List[str]:
    """Job-posting words the rewrite added that the original did not contain."""
    allowed = set(_tokens(allowed_text))
    prefixes = {t[:5] for t in allowed}
    return [t for t in dict.fromkeys(_tokens(new)) if t in vocab and t not in allowed and t[:5] not in prefixes]


def _jd_text_vocab(jd: Dict[str, Any]) -> set:
    """Content words of the whole posting; used only to ORDER things (never to allow or block wording)."""
    return {t for t in _tokens(jd.get("_text", "") + " " + " ".join(jd.get("keywords", [])))
            if len(t) >= 3 and t not in _STOP and t not in _GENERIC}


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences at ". " followed by a capital."""
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text.strip())
    return [p.strip() for p in parts if p.strip()]


_NUMTOK = re.compile(r"[~\u2248]?\d[\d,]*(?:\.\d+)?[%+KkMmBb]*\+?")


def numeric_tokens(text: str) -> List[str]:
    """Numbers exactly as written ('~85%', '100K+', '99.95%'): the symbol is part of the claim."""
    return list(dict.fromkeys(_NUMTOK.findall(text)))


def keep_tokens(text: str) -> str:
    """The numbers of the text as a comma list for the prompt ("none" if there are no numbers)."""
    return ", ".join(numeric_tokens(text)) or "none"


def _lost_content(new: str, old: str, threshold: float = 0.75) -> List[str]:
    """A rewrite must keep at least 75% of the original's content words (5+ letters), else it has drifted in meaning."""
    old_w = [t for t in dict.fromkeys(_tokens(old)) if len(t) >= 5 and t not in _STOP]
    new_pre = {t[:5] for t in _tokens(new)}
    lost = [t for t in old_w if t[:5] not in new_pre]
    return lost if old_w and (len(old_w) - len(lost)) / len(old_w) < threshold else []


_REL = {"by", "from", "to", "at", "of", "over", "under", "than", "in", "within"}


def _number_context_changed(new: str, old: str) -> List[str]:
    """'cutting time by 10%' must not become 'reducing time to 10%': the relation word before each number is part of the claim."""
    bad = []
    for m in re.finditer(r"(\b\w+\b)\s+(?=[~≈]?\d)", old):
        w = m.group(1).lower()
        if w in {"by", "from", "to", "at"}:
            num = old[m.end():].split()[0].rstrip(",.;)")
            if not re.search(r"\b%s\s+%s" % (re.escape(w), re.escape(num)), new, re.I):
                bad.append("%s %s" % (w, num))
    return bad


_OWNERSHIP_VERBS = {"led", "mentored", "designed", "architected", "owned", "defined", "established", "spearheaded", "founded", "resolved"}


_CONNECT = {"and", "to", "with", "in", "from", "by", "at", "for", "or", "on", "per", "across", "while", "as"}


def _number_noun_changed(new: str, old: str) -> List[str]:
    """What a number counts must not move: '~40% of orders' must not become '~40% of the busiest queue'."""
    bad = []
    low_new = " ".join(new.lower().split())
    for m in re.finditer(r"([~\u2248]?\d[\d,]*(?:\.\d+)?[%+KkMmBb]*\+?)\)?\s+([A-Za-z][A-Za-z/-]*)(?:\s+([A-Za-z][A-Za-z/-]*))?", old):
        num, w1, w2 = m.group(1), m.group(2).lower(), (m.group(3) or "").lower()
        if w1 == "of" and w2:
            need = "%s of %s" % (num.lower(), w2)
        elif w1 not in _CONNECT and w1 not in _STOP:
            need = "%s %s" % (num.lower(), w1)
        else:
            continue
        if need not in low_new.replace(")", ""):
            bad.append(need)
    return bad


def _protected_lost(new: str, old: str) -> List[str]:
    """Proper nouns, acronyms and slash-terms (CI/CD, Agile/Scrum, Black Friday) are facts: none may disappear."""
    toks = re.findall(r"[A-Za-z][A-Za-z0-9+#.\-]*(?:/[A-Za-z0-9+#.\-]+)*", old)
    prot = [t for i, t in enumerate(toks) if i > 0 and (t[0].isupper() or "/" in t) and len(t) > 1]
    prot += [t for t in toks if t.lower() in _OWNERSHIP_VERBS]      # 'Mentored' must not soften to 'Guided'
    low = new.lower()
    return [t for t in dict.fromkeys(prot) if t.lower().rstrip(".") not in low]


def _claimed_ownership(new: str, old: str) -> List[str]:
    """Seniority verbs (designed, led, architected...) may not be ADDED: 'Developed' must not become 'Designed'."""
    old_t, new_t = set(_tokens(old)), _tokens(new)
    return [t for t in dict.fromkeys(new_t) if t in _OWNERSHIP_VERBS and t not in old_t]


def _too_much_new(new: str, old: str, limit: int = 4) -> List[str]:
    """Longer new words (5+ letters) not in the original; returned only when more than `limit`."""
    old_pre = {t[:5] for t in _tokens(old)}
    added = [t for t in dict.fromkeys(_tokens(new)) if len(t) >= 5 and t not in _STOP and t[:5] not in old_pre]
    return added if len(added) > limit else []


def _bullet_ok(new: str, old: str, source: str, terms: List[str], entry_text: str = "", vocab: set = frozenset(),
               loose: bool = False) -> str:
    """Return '' if the rewrite is acceptable, else the reason. Every original number must survive, none may be added.
    A skill/keyword may be added only if it already appears in the same job/project entry (so Java cannot migrate into a
    Python-only job, and BGP / Ansible can never appear unless the candidate wrote them)."""
    if not new or new.startswith("<"):
        return "empty rewrite"
    bad = ungrounded_numbers(new, source)
    if bad:
        return "invented numbers %s" % bad
    dropped = [n for n in numeric_tokens(old) if n not in new]
    if dropped:
        return "dropped or altered the number(s) %s" % dropped
    ctx = _number_context_changed(new, old) + _number_noun_changed(new, old)
    if ctx:
        return "changed what the number refers to %s" % ctx
    if len(new.split()) > 2 * len(old.split()) + 6:
        return "too long"
    lostp = _protected_lost(new, old)
    if lostp:
        return "dropped named terms %s" % lostp[:4]
    claimed = _claimed_ownership(new, old)
    if claimed:
        return "claims a stronger role than the original %s" % claimed
    many = _too_much_new(new, old, 9 if loose else 4)
    if many:
        return "too much new wording %s" % many[:5]
    added = [t for t in terms if has_keyword(new, t) and not has_keyword(old, t) and not has_keyword(entry_text, t)]
    if added:
        return "added unsupported terms %s" % added[:3]
    injected = _injected(new, old, vocab)
    if injected:
        return "injected job wording the bullet does not support %s" % injected[:4]
    lost = _lost_content(new, old, 0.55 if loose else 0.75)
    if lost:
        return "dropped content words %s (meaning drift)" % lost[:4]
    return ""


def _summary_rewrite_problem(new: str, original: str, cv: Dict[str, Any], source_text: str, terms: List[str], vocab: set = frozenset()) -> str:
    """Reason a rewritten summary must be rejected, or "" if it passes all guards."""
    if not new:
        return "empty rewrite"
    bad = ungrounded_numbers(new, source_text)
    if bad:
        return "invented numbers %s" % bad
    dropped = [n for n in numbers_in(original) if n not in numbers_in(new)]
    if dropped:
        return "dropped the number(s) %s" % dropped
    if len(new.split()) > 80:
        return "too long"
    whole = cv_text(cv)
    added = [t for t in terms if has_keyword(new, t) and not has_keyword(whole, t)]
    if added:
        return "claims terms not in the CV %s" % added[:3]
    injected = _injected(new, original + " " + ", ".join(cv.get("skills", [])), vocab)
    return ("injected job wording the summary does not support %s" % injected[:4]) if injected else ""


KEY_SKILLS_GROUP = "Key skills for this role"
_BROAD = {"engineering", "engineer", "data", "software", "structures", "algorithms", "cloud", "design", "platform", "infrastructure", "complex"}


def _stems(text: str) -> set:
    """Word stems (plural ending removed, first 5 letters) so 'ventilators' and 'ventilator' meet."""
    return {re.sub(r"(es|s)$", "", w)[:5] for w in _tokens(text) if len(w) >= 3 and w not in _STOP}


def key_skills(cv: Dict[str, Any], jd: Dict[str, Any], cap: int = 10, retrieval=None) -> List[str]:
    """The candidate's OWN skills that the job asks for, in the job's wording, for an ATS-friendly first skills line.
    Only (a) skill items already in the CV that share a word stem with the job's requirements (ranked by LlamaIndex
    similarity when available, else by number of shared words) and (b) job keywords that occur literally in the CV (for
    'Scripting (Python/Go)' only the parts that are present, so Go is never claimed). Nothing is added to the CV's facts."""
    text = cv_text(cv)
    job_stems = _stems(" ".join(jd.get("required_skills", []) + jd.get("preferred_skills", []) + jd.get("keywords", [])
                                + jd.get("responsibilities", []))) - _stems(" ".join(_BROAD))
    cands: List[Tuple[float, int, str]] = []
    for n, item in enumerate(cv.get("skills", [])):
        hits = len(_stems(item) & job_stems)
        if hits:
            sim = retrieval.score(item)[0] if retrieval is not None else 0.0
            cands.append((-(sim if retrieval is not None else hits), n, item))
    ranked = [i for _, _, i in sorted(cands)]
    for k in all_keywords(jd):
        parts = keyword_parts(k)
        for p in (parts[1:] if len(parts) > 1 else parts):
            if len(p) >= 4 and has_keyword(text, p):
                ranked.append(p)
    out: List[str] = []
    for i in dedupe(ranked):
        if not any(_stems(i) <= _stems(o) for o in out):          # skip repeats and plural/partial duplicates
            out.append(i)
    return out[:cap]


def tailor(cv: Dict[str, Any], jd: Dict[str, Any], llm, source_text: str, reviewer=None,
           retrieval=None, reframe: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Stage 1 review (model B, the reviewer), stage 2 rewrite (model A, the drafter) of the summary, every experience
    bullet and every project bullet, then model B fact-checks each rewrite (a rejection goes back to model A once).
    Skills are re-ordered, never invented. out["_trace"] records every draft and verdict for the changes report.
    `retrieval` (retrieve.Retrieval, LlamaIndex) ranks the finished facts against the job requirements; None = job-word overlap."""
    out = copy.deepcopy(cv)                                  # never edit the caller's CV in place
    # Stage 1: reviewer (model B) says which job keywords the candidate's facts really evidence, and which are gaps
    rev = review(cv, jd, reviewer or llm)
    warnings: List[str] = list(cv.get("_warnings", [])) + list(jd.get("_warnings", []))
    kw = rev["evidenced"]
    terms = dedupe(all_keywords(jd) + list(cv.get("skills", [])))
    emphasis = "; ".join(jd.get("responsibilities", [])[:5]) or "none"
    # job words the rewrite may NOT introduce (reframe mode only blocks the job's technical terms the CV lacks)
    vocab = specific_vocab(jd, cv) if reframe else jd_vocab(jd)
    sys_prompt = prompts.BULLETS_SYSTEM_REFRAME if reframe else prompts.BULLETS_SYSTEM
    emph = ", ".join(emphasis_words(jd, cv)) if reframe else ""
    stats = {"judged": 0, "rejected": 0, "unavailable": 0, "retries": 0, "accepted": 0, "unchanged": 0}
    trace: List[Dict[str, Any]] = []

    def check_with_reviewer(original: str, rewrite: str, note: Dict[str, Any]) -> str:
        """Model B's verdict on model A's rewrite: '' if faithful, else the reason."""
        if reviewer is None:
            return ""
        ok, reason = judge(reviewer, original, rewrite, source_text)
        if reason != "no new words":
            stats["judged"] += 1
        note["reviewer"] = "%s: %s" % ("accepted" if ok else "REJECTED", reason)
        if reason == "reviewer unavailable":
            stats["unavailable"] += 1
            return ""
        if not ok:
            stats["rejected"] += 1
            return "reviewer rejected (%s)" % reason
        return ""

    def draft(prompt_system, prompt_human, variables, key, original, guard, label, attempts=2):
        """Model A drafts; deterministic guards, then model B, check it. One retry that feeds the rejection reason back
        to model A. Returns the accepted text or ''."""
        rec: Dict[str, Any] = {"where": label, "original": original, "attempts": [], "final": original}
        trace.append(rec)
        why = "no draft"
        reasons: List[str] = []
        for attempt in range(attempts):
            feedback = "" if attempt == 0 else ("Your previous rewrite was rejected: %s. Only rephrase; add no adjectives, "
                                                "tools, numbers or claims that are not in the original.\n" % "; ".join(reasons[-3:]))
            if attempt:
                stats["retries"] += 1
            note: Dict[str, Any] = {}
            try:
                data = run_json(llm, prompt_system, prompt_human, dict(variables, feedback=feedback))
            except LLMFormatError as exc:
                why = "model A returned invalid JSON"
                warnings.append("%s: %s" % (label, exc))
                note.update(draft="(invalid JSON)", guards=why)
                rec["attempts"].append(note)
                continue
            # guard 1: deterministic checks (numbers, ownership verbs, drift, injected wording); guard 2: model B judges
            text = str(data.get(key) or "").strip().lstrip("-• ").strip()
            note["draft"] = text
            why = guard(text)
            note["guards"] = why or "passed"
            if not why:
                why = check_with_reviewer(original, text, note)
            rec["attempts"].append(note)
            if why:
                reasons.append(why)
            if not why:
                stats["accepted"] += 1
                if norm_eq(text, original):
                    stats["unchanged"] += 1
                rec["final"] = text
                return text
        rec["failed"] = why                      # every attempt rejected: the caller keeps the ORIGINAL text
        warnings.append("%s: %s -> kept original" % (label, why))
        return ""

    def norm_eq(a: str, b: str) -> bool:
        """True if two strings are equal ignoring case and spacing."""
        return " ".join(a.lower().split()) == " ".join(b.lower().split())

    wants = "; ".join(jd.get("responsibilities", [])[:6] + jd.get("required_skills", [])[:8]) or jd.get("title", "")
    jd_words = _jd_text_vocab(jd)

    def overlap(txt: str) -> int:
        """Count of distinct job-posting words in the text."""
        return len({t for t in _tokens(txt) if t in jd_words})

    def matched(txt: str) -> List[str]:
        """The job-posting words found in the text (sorted)."""
        return sorted({t for t in _tokens(txt) if t in jd_words})

    def rate(txt: str) -> Tuple[int, str]:
        """Relevance = number of distinct job-posting words the text contains (deterministic and explainable).
        An LLM rater was tried and dropped: Llama 2 7B just repeated the job's requirement list for every bullet."""
        if retrieval is not None:
            sim, req = retrieval.score(txt)
            return int(round(sim * 100)), "closest requirement: %s" % req[:70]
        m = matched(txt)
        return len(m), ", ".join(m[:7])

    rankings: List[Dict[str, Any]] = []

    new_sents: List[str] = []

    # --- summary
    src_summary = (cv.get("source_summary") or "").strip()
    skills_line = ", ".join(cv.get("skills", [])[:40]) or "not given"
    if src_summary:
        # Sentence by sentence (a 1B model keeps numbers right in one sentence far more often than in a paragraph):
        # Model A rewrites each sentence under the same guards as a bullet, Model B fact-checks it and rates it, then
        # sentences are ordered by relevance (the first, identity sentence stays first) and clearly irrelevant ones dropped.
        sentences = _split_sentences(src_summary)
        new_sents = []
        for k, sent in enumerate(sentences, 1):
            if not re.match(r"[A-Z][a-z]+ed\b", sent):          # identity / fragment sentences ("Prior Spark experience.") stay as written
                new_sents.append(sent)
                continue
            t = draft(sys_prompt, prompts.BULLETS_HUMAN,
                      {"title": "Professional summary", "company": jd.get("title", ""), "keywords": emph or "none",
                       "bullet": sent, "keep": keep_tokens(sent), "shape": prompts.BULLETS_SHAPE},
                      "bullet", sent, lambda t, sent=sent: _bullet_ok(t, sent, source_text, terms, src_summary + " " + skills_line, vocab, reframe),
                      "Summary sentence %d" % k)
            new_sents.append(t or sent)
    else:
        jobs = cv.get("experience", [])
        latest = ("%s at %s" % (jobs[0].get("title", ""), jobs[0].get("company", ""))) if jobs else "not given"
        text = draft(prompts.SUMMARY_SYSTEM, prompts.SUMMARY_HUMAN,
                     {"role": jd.get("title", "the target role"), "latest": latest,
                      "skills": ", ".join(cv.get("skills", [])[:12]) or "not given", "keywords": ", ".join(kw) or "none",
                      "notable": "; ".join(cv.get("achievements", [])[:3]) or "none", "shape": prompts.SUMMARY_SHAPE},
                     "summary", facts_block(cv), lambda t: _summary_problem(t, cv, source_text) or ("" if t else "empty"),
                     "Summary")
        out["summary"] = text or template_summary(cv, kw)

    # --- bullets of every job and every project: one small call per bullet (a 1B model drops/merges lists)
    entries = [(j, "%s - %s" % (j.get("title", ""), j.get("company", "")), j.get("title", ""), j.get("company", ""))
               for j in out["experience"]]
    entries += [(p, "Project: %s" % p.get("name", ""), p.get("name", ""), "personal/work project")
                for p in out["projects"] if p.get("bullets")]
    for entry, label, title, company in entries:
        entry_text = " ".join([title, company] + list(entry.get("bullets", [])))
        new_bullets = []
        for n, old in enumerate(entry.get("bullets", []), 1):
            new = draft(sys_prompt, prompts.BULLETS_HUMAN,
                        {"title": title, "company": company, "keywords": emph or ", ".join(kw) or "none",
                         "bullet": old, "keep": keep_tokens(old), "shape": prompts.BULLETS_SHAPE},
                        "bullet", old, lambda t, old=old, et=entry_text: _bullet_ok(t, old, source_text, terms, et, vocab, reframe),
                        "%s #%d" % (label, n), attempts=4 if reframe else 2)
            new_bullets.append(new or old)
        entry["bullets"] = new_bullets

    # --- LlamaIndex: index every finished fact, run every job requirement through the retriever
    if retrieval is not None:
        facts = [(x, "Summary") for x in new_sents]
        for entry, label, _t, _c in entries:
            facts += [(b, label) for b in entry.get("bullets", [])]
        try:
            retrieval.index_facts(facts)
        except Exception as exc:
            warnings.append("retrieval failed (%s: %s); ordering by job-word overlap" % (type(exc).__name__, str(exc)[:80]))
            retrieval = None

    # --- summary sentences: most relevant first (the identity sentence stays first), clearly irrelevant ones dropped
    if new_sents:
        rated = [rate(x) for x in new_sents]
        rest = sorted(range(1, len(new_sents)), key=lambda i: (-rated[i][0], i))
        keep_idx = [0] + rest
        dropped = []
        while len(keep_idx) > 3 and overlap(new_sents[keep_idx[-1]]) == 0:   # no job-posting word at all -> least relevant
            dropped.append(keep_idx.pop())
        out["summary"] = " ".join(new_sents[i] for i in keep_idx)
        stats["summary_sentences_dropped"] = len(dropped)
        rankings.append({"where": "Summary sentences", "order": [i + 1 for i in keep_idx],
                         "changed": keep_idx != list(range(len(new_sents))) or bool(dropped),
                         "scores": [r[0] for r in rated], "why": [r[1] for r in rated], "bullets": new_sents,
                         "dropped": [new_sents[i] for i in dropped]})

    # --- bullets inside each job / project are ordered by relevance to the job (job-word overlap; the text of a bullet is
    #     never touched by this step)
    project_scores: Dict[int, float] = {}
    for entry, label, title, company in entries:
        bl = entry.get("bullets", [])
        n = len(bl)
        if n == 0:
            continue
        rated = [rate(b) for b in bl]
        ov = [r[0] for r in rated]
        order = sorted(range(1, n + 1), key=lambda i: (-ov[i - 1], i))
        if order != list(range(1, n + 1)):
            entry["bullets"] = [bl[i - 1] for i in order]
            stats["reordered"] = stats.get("reordered", 0) + 1
        project_scores[id(entry)] = max([r[0] for r in rated] + [0]) + 0.01 * sum(ov)
        rankings.append({"where": label, "order": order, "changed": order != list(range(1, n + 1)),
                         "scores": [r[0] for r in rated], "why": [r[1] for r in rated], "bullets": bl})

    # --- deterministic re-ordering of skills / projects by relevance (nothing is added or removed)
    kws_l = [k.lower() for k in all_keywords(jd)]

    def relevant(txt: str) -> int:
        """Fallback relevance score: job keywords contained in the text plus 2x word overlap."""
        t = txt.lower()
        return sum(1 for k in kws_l if k and (k in t or (len(t) > 2 and t in k))) + 2 * overlap(txt)
    if out.get("skill_groups"):
        for g in out["skill_groups"]:
            g["items"] = sorted(g["items"], key=lambda i: -relevant(i))
        out["skill_groups"] = sorted(out["skill_groups"], key=lambda g: -sum(relevant(i) for i in g["items"]))
    out["skills"] = sorted(out["skills"], key=lambda s: -relevant(s))
    top = key_skills(cv, jd, retrieval=retrieval)
    if len(top) >= 3:
        out["key_skills"] = top
        if out.get("skill_groups"):
            out["skill_groups"] = [{"name": KEY_SKILLS_GROUP, "items": top}] + out["skill_groups"]
        out["skills"] = dedupe(top + out["skills"])
    out["projects"] = sorted(out["projects"], key=lambda p: -project_scores.get(id(p), 0))
    out["_warnings"] = warnings
    out["_reviewer_stats"] = stats
    out["_trace"] = trace
    out["_rankings"] = rankings
    rev["_retrieval"] = retrieval                      # kept out of `out` so deep copies of the CV stay cheap
    return out, rev
