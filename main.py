#!/usr/bin/env python3
"""CV Creation using LLMs - Gemma 3 1B (Ollama) orchestrated with LangChain.

Pipeline: load documents -> extract resume JSON -> parse job description -> review + tailor -> ATS check ->
user review/revision loop -> DOCX / PDF / HTML / MD output.  Run `python main.py --help`.
"""
import argparse
import json
import os
import sys

import config
import retrieve
from ats import ats_report, format_report
from changes import build_changes_report
from extract import extract_resume
from jd import parse_job_description
from llm import check_ollama, get_llm
from loaders import load_sources, read_document
from render import save_all
from revise import Session
from tailor import tailor


def build_parser() -> argparse.ArgumentParser:
    """Command-line options (see execution.txt for examples)."""
    ap = argparse.ArgumentParser(description="Create an ATS-friendly CV with Gemma 3 1B (Ollama) + LangChain.")
    ap.add_argument("--resume", nargs="+", default=[], metavar="FILE", help="existing CV(s): .pdf .docx .txt .md")
    ap.add_argument("--info", default="", help="extra facts typed by the user (free text)")
    ap.add_argument("--jd", required=True, help="job description: a text file path, or the text itself")
    ap.add_argument("--out", default="cv_output", help="output folder (default ./cv_output)")
    ap.add_argument("--name", default="", help="output file stem (default: candidate name)")
    ap.add_argument("--model", default=config.DEFAULT_MODEL, help="model A (drafter) Ollama tag (default %s)" % config.DEFAULT_MODEL)
    ap.add_argument("--reviewer", default=config.REVIEW_MODEL, help="model B (reviewer) Ollama tag (default %s)" % config.REVIEW_MODEL)
    ap.add_argument("--host", default=config.DEFAULT_HOST, help="Ollama server URL")
    ap.add_argument("--embed-model", default=config.EMBED_MODEL,
                    help="embedding model for LlamaIndex retrieval (default %s; 'bow' = offline, 'none' = off)" % config.EMBED_MODEL)
    ap.add_argument("--strict", action="store_true",
                    help="light edits only (no job wording is introduced); default reframes bullets with the job's keywords where the work matches")
    ap.add_argument("--all-files", action="store_true",
                    help="also write .changes.md (what each model did), .md, .html and .job.json (default: only .pdf and .docx)")
    ap.add_argument("--full", action="store_true", help="do not squeeze the CV onto one page (default: one page)")
    ap.add_argument("--interactive", action="store_true", help="open the review/revision loop after generation")
    ap.add_argument("--feedback", action="append", default=[], metavar="CMD",
                    help="run one revision command non-interactively (repeatable), e.g. --feedback 'skill add Kafka'")
    return ap


class PipelineError(Exception):
    """A user-facing input problem (not a bug); `code` is the CLI exit code."""
    def __init__(self, message: str, code: int = 2):
        super().__init__(message)
        self.code = code


def prepare(args, log=print) -> dict:
    """Steps 1-4 (read inputs, extract CV, parse job, tailor, ATS check) shared by the CLI and the GUI.

    `args` is the argparse namespace from build_parser(); `log` receives each progress line. Returns a dict with the
    tailored CV, job, review stats, grounding text, LLM handles and the changes report. Raises PipelineError for bad input
    (check_ollama can still raise SystemExit when Ollama is down or a model is missing).
    """
    if not args.resume and not args.info:
        raise PipelineError("Give at least one --resume file or --info text.")
    jd_text = read_document(args.jd) if os.path.exists(args.jd) else args.jd
    source = load_sources(args.resume, args.info)
    if len(source.split()) < 30 and not args.info:                           # e.g. a scanned / image-only PDF: there is no text layer to read
        raise PipelineError("Could not read any resume text from the input (%d words). If it is a scanned PDF or an image, "
                            "there is no text layer and this tool has no OCR: export a text-based PDF/DOCX or paste the text "
                            "with --info." % len(source.split()))

    check_ollama(args.model, args.host)
    check_ollama(args.reviewer, args.host)
    llm = get_llm(args.model, args.host)                   # model A: extracts, parses, drafts
    reviewer = get_llm(args.reviewer, args.host)           # model B: reviews keywords, fact-checks rewrites

    log("[1/4] extracting resume data ...")
    cv = extract_resume(source, llm)
    log("[2/4] parsing job description ...")
    jd = parse_job_description(jd_text, llm)
    retrieval, note = (None, "retrieval off (--embed-model none)") if args.embed_model == "none" else \
        retrieve.build(args.embed_model, args.host, jd)
    log("[3/4] tailoring CV to '%s' ... (%s)" % (jd["title"] or "target role", note))
    tailored, rev = tailor(cv, jd, llm, source, reviewer, retrieval, reframe=not args.strict)
    retrieval = rev.get("_retrieval")
    stem = args.name or (tailored.get("name") or "cv").strip().replace(" ", "_").lower()

    os.makedirs(args.out, exist_ok=True)
    if args.all_files:
        with open(os.path.join(args.out, stem + ".job.json"), "w", encoding="utf-8") as fh:
            json.dump(jd, fh, indent=2, ensure_ascii=False)
    changes_path = os.path.join(args.out, stem + ".changes.md")
    changes = build_changes_report(cv, tailored, jd, rev, args.model, args.reviewer)
    if args.all_files:
        with open(changes_path, "w", encoding="utf-8") as fh:
            fh.write(changes)
    log("[4/4] ATS check\n" + format_report(ats_report(tailored, jd)))
    st = tailored.get("_reviewer_stats", {})
    log("  reviewer (%s): checked %d rewrites, rejected %d, unavailable %d" % (
        args.reviewer, st.get("judged", 0), st.get("rejected", 0), st.get("unavailable", 0)))
    for w in tailored.get("_warnings", []):
        log("  warning: " + str(w))
    return {"original": cv, "tailored": tailored, "jd": jd, "rev": rev, "source": source, "stem": stem, "llm": llm,
            "retrieval": retrieval, "changes": changes, "changes_path": changes_path}


def main(argv=None) -> int:
    """Run the pipeline: read inputs, extract CV and job, tailor, render docx + pdf. Returns the exit code."""
    args = build_parser().parse_args(argv)
    try:
        st = prepare(args)
    except PipelineError as exc:
        print(str(exc), file=sys.stderr)
        return exc.code
    tailored, jd, llm, source, stem, retrieval, changes_path = (
        st["tailored"], st["jd"], st["llm"], st["source"], st["stem"], st["retrieval"], st["changes_path"])

    sess = Session(tailored, jd, llm, source, args.out, stem, one_page=not args.full, retrieval=retrieval,
                   keep_all=args.all_files)
    for cmd in args.feedback:
        print("> " + cmd)
        print(sess.apply(cmd))
    if args.interactive:
        print("\nReview mode. Type 'show', 'score', 'refine summary <instruction>', 'save', 'quit' (see revise.py for all).")
        while not sess.done:
            try:
                line = input("cv> ")
            except EOFError:
                break
            print(sess.apply(line))
    print(sess.apply("save"))
    if sess.dropped:
        print("  one page: dropped %d least job-relevant line(s)%s" % (
            len(sess.dropped), "".join("\n    - " + d[:110] for d in sess.dropped)))
        if args.all_files:
            with open(changes_path, "a", encoding="utf-8") as fh:
                fh.write("\n## Trimmed to fit one page (least job-relevant lines removed, never reworded)\n")
                fh.write("".join("- %s\n" % d for d in sess.dropped))
    return 0


if __name__ == "__main__":
    sys.exit(main())
