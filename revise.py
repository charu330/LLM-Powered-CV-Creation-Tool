"""Step 5: user review + iterative revision. Every edit is followed by a live ATS score.

Commands (typed in the CLI loop, or passed one-by-one with --feedback):
  show                          print the CV
  score                         ATS score, matched / missing keywords
  summary <text>                replace the summary with your own text
  skill add <name> | skill remove <name>
  bullet <job#> <text>          add a bullet you write yourself to job number <job#> (counts as new source info)
  achievement <text>            add an achievement you write yourself
  refine summary <instruction>  LLM rewrites the summary (e.g. "mention Kafka, keep it short")
  refine job <job#> <instruction>
  undo                          revert the last edit
  save                          write md/html/docx/pdf
  quit
"""
import copy
from typing import Any, Dict, Optional

import prompts
from ats import ats_report, format_report
from ground import ungrounded_numbers
from llm import LLMFormatError, run_json
from render import save_all, to_markdown
from tailor import facts_block


class Session:
    """Interactive revision loop: each command edits the CV, is checked against the user's facts, and can be undone."""
    def __init__(self, cv: Dict[str, Any], jd: Dict[str, Any], llm, source_text: str, out_dir: str, stem: str,
                 one_page: bool = True, retrieval=None, keep_all: bool = True):
        self.cv, self.jd, self.llm = cv, jd, llm
        self.one_page, self.dropped, self.retrieval, self.keep_all = one_page, [], retrieval, keep_all
        self.source = source_text          # grows when the user types new facts, so those facts become "grounded"
        self.out_dir, self.stem = out_dir, stem
        self.history = []
        self.done = False

    def _live(self) -> str:
        """One-line status (ATS score and missing keywords) shown after each change."""
        rep = ats_report(self.cv, self.jd)
        return "ATS score %d/100 | missing keywords: %s" % (rep["overall"], ", ".join(rep["missing"]) or "none")

    def _refine(self, current: str, instruction: str) -> Optional[str]:
        """Ask the model to edit one piece of text per the instruction, using only allowed facts. None if it fails."""
        try:
            data = run_json(self.llm, prompts.REFINE_SYSTEM, prompts.REFINE_HUMAN,
                            {"current": current, "instruction": instruction, "facts": facts_block(self.cv) + "\n" + self.source[-1500:],
                             "shape": prompts.REFINE_SHAPE})
        except LLMFormatError:
            return None
        text = str(data.get("text") or "").strip()
        return text if text and not ungrounded_numbers(text, self.source) else None

    def apply(self, line: str) -> str:
        """Run one user command (e.g. edit, add, undo, save) and return the message to show."""
        line = line.strip()
        if not line:
            return ""
        cmd, _, rest = line.partition(" ")
        cmd = cmd.lower()
        before = copy.deepcopy(self.cv)
        if cmd in ("quit", "exit", "q"):
            self.done = True
            return "bye"
        if cmd == "undo":
            if not self.history:
                return "nothing to undo"
            self.cv = self.history.pop()[1]
            return "undone. " + self._live()
        if cmd == "show":
            return to_markdown(self.cv)
        if cmd == "score":
            return format_report(ats_report(self.cv, self.jd))
        if cmd == "save":
            paths = save_all(self.cv, self.out_dir, self.stem, one_page=self.one_page, jd=self.jd, dropped_out=self.dropped, keep_all=self.keep_all,
                             scorer=(lambda t: self.retrieval.score(t)[0]) if self.retrieval else None)
            return "saved: " + ", ".join(sorted(paths.values())) + ("" if "pdf" in paths else "  (PDF skipped: Google Chrome not found)")
        if cmd == "summary" and rest:
            self.cv["summary"] = rest
            self.source += "\n" + rest
        elif cmd == "skill":
            action, _, name = rest.partition(" ")
            name = name.strip()
            if action == "add" and name:
                self.cv["skills"].append(name)
                self.source += "\n" + name
            elif action == "remove" and name:
                self.cv["skills"] = [s for s in self.cv["skills"] if s.lower() != name.lower()]
            else:
                return "usage: skill add <name> | skill remove <name>"
        elif cmd == "bullet":
            num, _, text = rest.partition(" ")
            if not (num.isdigit() and 1 <= int(num) <= len(self.cv["experience"]) and text.strip()):
                return "usage: bullet <job#> <text>   (jobs are numbered from 1)"
            self.cv["experience"][int(num) - 1]["bullets"].append(text.strip())
            self.source += "\n" + text
        elif cmd == "achievement" and rest:
            self.cv["achievements"].append(rest)
            self.source += "\n" + rest
        elif cmd == "refine":
            target, _, tail = rest.partition(" ")
            if target == "summary" and tail:
                new = self._refine(self.cv.get("summary", ""), tail)
                if new is None:
                    return "refine rejected (model failed or invented numbers); CV unchanged"
                self.cv["summary"] = new
            elif target == "job" and tail:
                num, _, instr = tail.partition(" ")
                if not (num.isdigit() and 1 <= int(num) <= len(self.cv["experience"]) and instr):
                    return "usage: refine job <job#> <instruction>"
                job = self.cv["experience"][int(num) - 1]
                new = self._refine("\n".join(job["bullets"]), instr + " (return the bullets separated by newlines in 'text')")
                bullets = [b.lstrip("-• ").strip() for b in (new or "").splitlines() if b.strip()]
                if not bullets:
                    return "refine rejected (model failed or invented numbers); CV unchanged"
                job["bullets"] = bullets
            else:
                return "usage: refine summary <instruction> | refine job <job#> <instruction>"
        else:
            return "unknown command. Type: show, score, summary, skill, bullet, achievement, refine, undo, save, quit"
        self.history.append((line, before))
        return "ok. " + self._live()
