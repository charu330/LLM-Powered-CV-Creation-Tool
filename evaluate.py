#!/usr/bin/env python3
"""Evaluation harness (Gemma 3 1B via Ollama): extraction accuracy vs a hand-written truth file, grounding
warnings, and ATS score before/after tailoring.  Usage:  python evaluate.py [--model gemma3:1b]"""
import argparse
import json
import os
import sys

import config
import retrieve
from ats import ats_report
from extract import extract_resume
from ground import norm
from jd import parse_job_description
from llm import check_ollama, get_llm
from tailor import tailor

HERE = os.path.dirname(os.path.abspath(__file__))


def _pr(pred, truth):
    """Precision counts every predicted item (a duplicate or extra entry lowers it); recall counts truth items found."""
    p = [norm(x) for x in pred if x]
    t = {norm(x) for x in truth if x}
    prec = len(set(p) & t) / len(p) if p else 0.0
    rec = len(set(p) & t) / len(t) if t else 1.0
    return round(prec, 2), round(rec, 2)


def evaluate(llm, resume_path: str, jd_path: str, truth_path: str, reviewer=None, retrieval_on: bool = True) -> dict:
    """Run the full pipeline on one resume + job and score extraction against a hand-checked truth file, plus ATS and keyword gain."""
    src = open(resume_path, encoding="utf-8").read()
    jd_text = open(jd_path, encoding="utf-8").read()
    truth = json.load(open(truth_path, encoding="utf-8"))
    cv = extract_resume(src, llm)
    jd = parse_job_description(jd_text, llm)
    retrieval = retrieve.build(config.EMBED_MODEL, config.DEFAULT_HOST, jd)[0] if retrieval_on else None
    out, _ = tailor(cv, jd, llm, src, reviewer, retrieval, reframe=True)
    res = {"extraction": {}, "tailoring": {}}
    res["extraction"]["name_ok"] = norm(cv["name"]) == norm(truth["name"])
    res["extraction"]["email_ok"] = cv["contact"]["email"] == truth["email"]
    res["extraction"]["phone_ok"] = norm(cv["contact"]["phone"]) == norm(truth["phone"])
    for key, pred in (("companies", [j["company"] for j in cv["experience"]]),
                      ("titles", [j["title"] for j in cv["experience"]]),
                      ("skills", cv["skills"])):
        res["extraction"][key + "_precision_recall"] = _pr(pred, truth[key])
    # education is stored losslessly (the whole line may sit in `degree`), so score it by presence in the entry text
    edu = norm(" ".join(" ".join(str(e.get(k, "")) for k in ("degree", "institution", "details")) for e in cv["education"]))
    found = [i for i in truth["education_institutions"] if norm(i) in edu]
    res["extraction"]["education_institutions_precision_recall"] = (
        1.0 if cv["education"] else 0.0, round(len(found) / len(truth["education_institutions"]), 2))
    before, after = ats_report(cv, jd), ats_report(out, jd)
    res["tailoring"] = {"ats_before": before["overall"], "ats_after": after["overall"],
                        "keywords_before": before["keyword_score"], "keywords_after": after["keyword_score"],
                        "guard_warnings": len([w for w in out["_warnings"] if "->" in w]),
                        "model_failures": len([w for w in out["_warnings"] if "invalid JSON" in w]),
                        "reviewer": out.get("_reviewer_stats", {}), "retrieval": "llamaindex" if retrieval else "off",
                        "retrieval_requirements_evidenced": (len([1 for h in retrieval.evidence.values() if h and h[0][0] >= 0.55]) if retrieval else 0)}
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.DEFAULT_MODEL)
    ap.add_argument("--reviewer", default=config.REVIEW_MODEL)
    ap.add_argument("--host", default=config.DEFAULT_HOST)
    a = ap.parse_args()
    check_ollama(a.model, a.host)
    check_ollama(a.reviewer, a.host)
    r = evaluate(get_llm(a.model, a.host), os.path.join(HERE, "sample", "resume_asha.txt"),
                 os.path.join(HERE, "sample", "job_description.txt"),
                 os.path.join(HERE, "sample", "resume_asha.truth.json"), get_llm(a.reviewer, a.host))
    print(json.dumps(r, indent=2))
    sys.exit(0)
