"""Step 4 (output side): CV JSON -> Markdown, HTML, DOCX (python-docx) and PDF (headless Chrome when installed).
Layout is deliberately plain (single column, standard headings, no tables/images) so ATS parsers read it correctly."""
import html
import re
import os
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional


def _skill_lines(cv: Dict[str, Any]) -> List[Any]:
    """[(group_name, 'a, b, c')] when the CV has skill groups (or 'Group: items' strings), else []."""
    if cv.get("skill_groups"):
        return [(g["name"], ", ".join(g["items"])) for g in cv["skill_groups"] if g.get("items")]
    if cv.get("skills") and all(": " in x for x in cv["skills"]):
        return [tuple(x.split(": ", 1)) for x in cv["skills"]]
    return []


def _edu_text(e: Dict[str, Any]) -> str:
    """One education entry as "Degree, Institution (dates) details"."""
    t = ", ".join(x for x in (e.get("degree", ""), e.get("institution", "")) if x)
    if e.get("dates"):
        t += " (%s)" % e["dates"]
    return (t + " " + e["details"]).strip() if e.get("details") else t


def _job_dates(j: Dict[str, Any]) -> str:
    """Dates and location of a job joined with " | "."""
    return " | ".join(x for x in (j.get("dates", ""), j.get("location", "")) if x)


def _contact_line(cv: Dict[str, Any]) -> str:
    """Email | phone | location | links on one line."""
    c = cv.get("contact", {})
    return " | ".join(x for x in [c.get("email"), c.get("phone"), c.get("location")] + list(c.get("links", [])) if x)


def to_markdown(cv: Dict[str, Any]) -> str:
    """The CV as Markdown (used only with --all-files)."""
    L: List[str] = ["# " + (cv.get("name") or "Candidate"), _contact_line(cv), ""]
    if cv.get("summary"):
        L += ["## Summary", cv["summary"], ""]
    if cv.get("skills"):
        sl = _skill_lines(cv)
        L += ["## Skills"] + (["- **%s:** %s" % g for g in sl] if sl else [", ".join(cv["skills"])]) + [""]
    if cv.get("experience"):
        L.append("## Experience")
        for j in cv["experience"]:
            L.append("**%s** - %s | %s" % (j.get("title", ""), j.get("company", ""), _job_dates(j)))
            L += ["- " + b for b in j.get("bullets", [])] + [""]
    if cv.get("projects"):
        L.append("## Projects")
        for p in cv["projects"]:
            if p.get("bullets"):
                L += ["**%s**" % p.get("name", "")] + ["- " + b for b in p["bullets"]] + [""]
            else:
                L.append("- **%s**: %s" % (p.get("name", ""), p.get("description", "")))
        L.append("")
    if cv.get("education"):
        L.append("## Education")
        for e in cv["education"]:
            L.append("- " + _edu_text(e))
        L.append("")
    if cv.get("achievements"):
        L += ["## " + cv.get("achievements_heading", "Achievements")] + ["- " + a for a in cv["achievements"]] + [""]
    for ex in cv.get("extra_sections", []):                 # sections we only carry through (Languages, Volunteering ...)
        L += ["## " + ex["heading"]] + ["- " + x for x in ex["lines"]] + [""]
    return "\n".join(L).strip() + "\n"


_CSS = ("body{font-family:Arial,Helvetica,sans-serif;font-size:10.5pt;line-height:1.35;max-width:780px;margin:24px auto;color:#111}"
        "h1{font-size:20pt;margin:0}h2{font-size:12pt;border-bottom:1px solid #333;margin:14px 0 4px;text-transform:uppercase}"
        "ul{margin:2px 0 8px 18px;padding:0}p{margin:2px 0}@page{margin:14mm}")


def _css_page(pt: float) -> str:
    """One-page layout on A4: readable body size `pt`, 12 mm top/bottom and 14 mm side margins, proportional spacing."""
    return ("@page{size:A4;margin:12mm 14mm}"
            "body{font-family:Arial,Helvetica,sans-serif;font-size:%.1fpt;line-height:1.25;margin:0;color:#111}"
            "h1{font-size:%.1fpt;margin:0 0 1px}"
            "h2{font-size:%.1fpt;border-bottom:1px solid #333;margin:%.1fpt 0 %.1fpt;padding-bottom:1px;text-transform:uppercase;letter-spacing:.3px}"
            "ul{margin:%.1fpt 0 %.1fpt 15px;padding:0}li{margin:0}p{margin:%.1fpt 0}"
            % (pt, pt * 1.9, pt * 1.12, pt * 0.6, pt * 0.22, pt * 0.1, pt * 0.35, pt * 0.12))


def _rich(text: str) -> str:
    """HTML-escape, then turn **lead-in:** into bold."""
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text))


def _docx_runs(par, text: str) -> None:
    """Add text to a Word paragraph; **x** markers become bold runs."""
    for i, part in enumerate(re.split(r"\*\*", text)):
        if part:
            par.add_run(part).bold = bool(i % 2)


def to_html(cv: Dict[str, Any], compact: bool = False, pt: float = 10.0) -> str:
    """The CV as one HTML page; `compact` + `pt` select the one-page layout and body font size."""
    e = html.escape
    out = ["<!doctype html><html><head><meta charset='utf-8'><title>%s</title><style>%s</style></head><body>"
           % (e(cv.get("name", "CV")), _css_page(pt) if compact else _CSS), "<h1>%s</h1><p style='font-size:.92em;white-space:nowrap'>%s</p>" % (e(cv.get("name", "")), e(_contact_line(cv)))]
    if cv.get("summary"):
        out.append("<h2>Summary</h2><p>%s</p>" % e(cv["summary"]))
    if cv.get("skills"):
        sl = _skill_lines(cv)
        out.append("<h2>Skills</h2>" + ("".join("<p><b>%s:</b> %s</p>" % (e(a), e(b)) for a, b in sl)
                                        if sl else "<p>%s</p>" % e(", ".join(cv["skills"]))))
    if cv.get("experience"):
        out.append("<h2>Experience</h2>")
        for j in cv["experience"]:
            out.append("<p><b>%s</b> - %s | %s</p><ul>%s</ul>" % (
                e(j.get("title", "")), e(j.get("company", "")), e(_job_dates(j)),
                "".join("<li>%s</li>" % _rich(b) for b in j.get("bullets", []))))
    if cv.get("projects"):
        out.append("<h2>Projects</h2>")
        for p in cv["projects"]:
            if p.get("bullets"):
                out.append("<p><b>%s</b></p><ul>%s</ul>" % (e(p.get("name", "")), "".join("<li>%s</li>" % _rich(b) for b in p["bullets"])))
            else:
                out.append("<ul><li><b>%s</b>: %s</li></ul>" % (e(p.get("name", "")), e(p.get("description", ""))))
    if cv.get("education"):
        out.append("<h2>Education</h2><ul>%s</ul>" % "".join("<li>%s</li>" % e(_edu_text(x)) for x in cv["education"]))
    if cv.get("achievements"):
        out.append("<h2>%s</h2><ul>%s</ul>" % (e(cv.get("achievements_heading", "Achievements")), "".join("<li>%s</li>" % e(a) for a in cv["achievements"])))
    for ex in cv.get("extra_sections", []):
        out.append("<h2>%s</h2><ul>%s</ul>" % (e(ex["heading"]), "".join("<li>%s</li>" % e(x) for x in ex["lines"])))
    out.append("</body></html>")
    return "".join(out)


def to_docx(cv: Dict[str, Any], path: str, compact: bool = False, pt: float = 10.0) -> None:
    """Write the CV as an A4 Word file using the same margins and font size as the PDF."""
    import docx
    from docx.shared import Mm, Pt
    d = docx.Document()
    st = d.styles["Normal"]
    st.font.name = "Calibri"
    st.font.size = Pt(pt if compact else 10.5)
    if compact:
        for sec in d.sections:
            sec.page_width, sec.page_height = Mm(210), Mm(297)
            sec.top_margin = sec.bottom_margin = Mm(12)
            sec.left_margin = sec.right_margin = Mm(14)
        for name in ("Normal", "List Bullet"):
            f = d.styles[name].paragraph_format
            f.space_before = f.space_after = Pt(0)
            f.line_spacing = 1.05

    def heading(t: str) -> None:
        """Add an upper-case bold section heading to the Word document."""
        p = d.add_paragraph()
        if compact:
            p.paragraph_format.space_before = Pt(pt * 0.6)
        r = p.add_run(t.upper())
        r.bold = True
        r.font.size = Pt(round(pt * 1.12, 1) if compact else 12)

    t = d.add_paragraph()
    r = t.add_run(cv.get("name") or "Candidate")
    r.bold = True
    r.font.size = Pt(round(pt * 1.9, 1) if compact else 20)
    d.add_paragraph(_contact_line(cv))
    if cv.get("summary"):
        heading("Summary")
        d.add_paragraph(cv["summary"])
    if cv.get("skills"):
        heading("Skills")
        sl = _skill_lines(cv)
        if sl:
            for a, b in sl:
                p = d.add_paragraph()
                p.add_run(a + ": ").bold = True
                p.add_run(b)
        else:
            d.add_paragraph(", ".join(cv["skills"]))
    if cv.get("experience"):
        heading("Experience")
        for j in cv["experience"]:
            p = d.add_paragraph()
            p.add_run(j.get("title", "")).bold = True
            p.add_run(" - %s | %s" % (j.get("company", ""), _job_dates(j)))
            for b in j.get("bullets", []):
                _docx_runs(d.add_paragraph(style="List Bullet"), b)
    if cv.get("projects"):
        heading("Projects")
        for pr in cv["projects"]:
            if pr.get("bullets"):
                d.add_paragraph().add_run(pr.get("name", "")).bold = True
                for b in pr["bullets"]:
                    _docx_runs(d.add_paragraph(style="List Bullet"), b)
            else:
                p = d.add_paragraph(style="List Bullet")
                p.add_run(pr.get("name", "")).bold = True
                p.add_run(": " + pr.get("description", ""))
    if cv.get("education"):
        heading("Education")
        for x in cv["education"]:
            d.add_paragraph(_edu_text(x), style="List Bullet")
    if cv.get("achievements"):
        heading(cv.get("achievements_heading", "Achievements"))
        for a in cv["achievements"]:
            d.add_paragraph(a, style="List Bullet")
    for ex in cv.get("extra_sections", []):
        heading(ex["heading"])
        for x in ex["lines"]:
            d.add_paragraph(x, style="List Bullet")
    d.save(path)


def find_chrome() -> Optional[str]:
    """Path of an installed Chrome/Chromium used to print the PDF, or None."""
    for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "google-chrome", "chromium",
              "chromium-browser", "chrome"):
        p = c if os.path.isabs(c) and os.path.exists(c) else shutil.which(c)
        if p:
            return p
    return None


def to_pdf(html_path: str, pdf_path: str) -> bool:
    """Headless-Chrome print. Returns False (not an error) when Chrome is not installed."""
    chrome = find_chrome()
    if not chrome:
        return False
    with tempfile.TemporaryDirectory() as prof:
        cmd = [chrome, "--headless", "--disable-gpu", "--no-sandbox", "--user-data-dir=" + prof,
               "--no-pdf-header-footer", "--print-to-pdf=" + os.path.abspath(pdf_path),
               "file://" + os.path.abspath(html_path)]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return False
    return os.path.exists(pdf_path)


def _pages_of(cv: Dict[str, Any], pt: float = 10.0) -> int:
    """Page count of the compact PDF for `cv`; 0 when it cannot be measured (no Chrome)."""
    from onepage import count_pages
    with tempfile.TemporaryDirectory() as tmp:
        h, pdf = os.path.join(tmp, "x.html"), os.path.join(tmp, "x.pdf")
        with open(h, "w", encoding="utf-8") as fh:
            fh.write(to_html(cv, compact=True, pt=pt))
        return count_pages(pdf) if to_pdf(h, pdf) else 0


def save_all(cv: Dict[str, Any], out_dir: str, stem: str, one_page: bool = False,
             jd: Optional[Dict[str, Any]] = None, dropped_out: Optional[List[str]] = None,
             scorer=None, keep_all: bool = True) -> Dict[str, str]:
    """one_page=True: compact layout, and the least job-relevant bullets are dropped until the PDF is a single page."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    pt = 10.0
    clean = {k: v for k, v in cv.items() if not k.startswith("_")}
    if one_page:
        from onepage import fit_one_page
        clean, dropped, pt = fit_one_page(clean, jd or {}, _pages_of, scorer=scorer)
        if dropped_out is not None:
            dropped_out[:] = dropped
    for ext in ("md", "html", "docx"):
        p = os.path.join(out_dir, "%s.%s" % (stem, ext))
        if ext == "docx":
            to_docx(clean, p, compact=one_page, pt=pt)
        else:
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(to_markdown(clean) if ext == "md" else to_html(clean, compact=one_page, pt=pt))
        paths[ext] = p
    pdf = os.path.join(out_dir, stem + ".pdf")
    if to_pdf(paths["html"], pdf):
        paths["pdf"] = pdf
    if not keep_all:                          # html/md are only working copies: the deliverables are the .docx and the .pdf
        for ext in ("html", "md"):
            os.remove(paths.pop(ext))
    return paths
