"""Human-readable trace of what each model did: <name>.changes.md."""
from typing import Any, Dict, List

from ats import ats_report


def build_changes_report(original: Dict[str, Any], tailored: Dict[str, Any], jd: Dict[str, Any], rev: Dict[str, Any],
                         model_a: str, model_b: str) -> str:
    """Markdown explanation of the run: ATS before/after, what the models changed, reviewer stats, retrieval evidence and dropped lines."""
    before, after = ats_report(original, jd), ats_report(tailored, jd)
    st = tailored.get("_reviewer_stats", {})
    L: List[str] = ["# How the CV was tailored", "",
                    "Target job: **%s**" % (jd.get("title") or "n/a"), "",
                    "| Role | Model | Did |", "|---|---|---|",
                    "| Model A, drafter | `%s` | parsed the job post, split job headers, drafted every rewrite |" % model_a,
                    "| Model B, reviewer | `%s` | keyword review (stage 1), then fact-checked every draft (stage 2) |" % model_b]
    ret = rev.get("_retrieval")
    if ret is not None:
        L.append("| Retrieval, LlamaIndex | `%s` | indexed every finished fact, ranked them against each job requirement "
                 "(orders bullets, picks what to drop for one page; writes no text) |" % getattr(ret.embed, "model_name", "embedding"))
    L += ["",
                    "## Stage 1 - Model B reviews the job keywords against the CV",
                    "- Evidenced in the CV: %s" % (", ".join(rev.get("evidenced", [])) or "none"),
                    "- Gaps (not in the CV, never inserted): %s" % (", ".join(rev.get("gaps", [])) or "none"), "",
                    "## Stage 2 - Model A drafts, Model B fact-checks",
                    "Drafts checked by Model B: %d | rejected: %d | retries sent back to Model A: %d | accepted: %d "
                    "(of which unchanged text: %d) | reviewer unavailable: %d" % (
                        st.get("judged", 0), st.get("rejected", 0), st.get("retries", 0), st.get("accepted", 0),
                        st.get("unchanged", 0), st.get("unavailable", 0)), ""]
    changed = kept = 0
    for rec in tailored.get("_trace", []):
        final, orig = rec["final"], rec["original"]
        was_changed = " ".join(final.split()).lower() != " ".join(orig.split()).lower()
        changed += was_changed
        kept += not was_changed
        L.append("### %s  -  %s" % (rec["where"], "REWRITTEN" if was_changed else "kept original"))
        L.append("- Original: %s" % orig)
        for i, a in enumerate(rec.get("attempts", []), 1):
            L.append("- Draft %d (Model A): %s" % (i, a.get("draft", "")))
            L.append("  - deterministic guards: %s" % a.get("guards", ""))
            if a.get("reviewer"):
                L.append("  - Model B: %s" % a["reviewer"])
        if was_changed:
            L.append("- **Final:** %s" % final)
        L.append("")
    if ret is not None and ret.evidence:
        L += ["## Evidence found by LlamaIndex - the candidate's closest facts for each job requirement",
              "Similarity is cosine similarity (0-1). A low score means the CV has no close match; it is NOT a claim the skill exists.", ""]
        for q, hits in ret.evidence.items():
            if hits:
                sim, text, where = hits[0]
                if sim < 0.55 and getattr(ret.embed, "model_name", "") != "bag-of-words":
                    L.append("- **%s** -> %.2f  no close match in the CV" % (q[:80], sim))
                else:
                    L.append("- **%s** -> %.2f  [%s] %s" % (q[:80], sim, where, text[:100]))
        L.append("")
    rk = tailored.get("_rankings", [])
    if rk:
        by_ret = ret is not None and bool(ret.best)
        L += ["## Bullet order - by relevance to the job (%s; most relevant first)" % (
            "LlamaIndex similarity x100 to the closest job requirement" if by_ret else
            "number of job-posting words the text contains"), ""]
        for r in rk:
            L.append("### %s%s" % (r["where"], "" if r["changed"] else "  (order unchanged)"))
            for pos, i in enumerate(r["order"], 1):
                L.append("%d. [%s %s] %s%s" % (pos, r["scores"][i - 1], "sim" if by_ret else "job words", r["bullets"][i - 1][:110],
                                                (" - " + ("" if by_ret else "matches: ") + r["why"][i - 1]) if r["why"][i - 1] else ""))
            if r.get("dropped"):
                L.append("Dropped as least relevant (still present in Skills / Experience): " + " | ".join(r["dropped"]))
            L.append("")
    L += ["## Result",
          "- Rewritten: %d, kept original: %d" % (changed, kept),
          "- ATS score: %d -> %d (keywords %d%% -> %d%%, structure %d%% -> %d%%)" % (
              before["overall"], after["overall"], before["keyword_score"], after["keyword_score"],
              before["structure_score"], after["structure_score"]),
          "- Still missing: %s" % (", ".join(after["missing"]) or "none"), ""]
    return "\n".join(L)
