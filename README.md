# CV Creation using LLMs

Tailor an existing CV to a specific job description with **two small local LLMs**, and get an ATS-friendly, one-page **PDF and DOCX** back.

- **Runs entirely on your machine.** Models are served by [Ollama](https://ollama.com). No API key, no cloud calls, no data leaves your computer.
- **Does not invent facts.** The models only rephrase what is already in your CV. Every rewrite is checked by code and by a second model, and anything that adds a new tool, number or claim is rejected.
- **Two ways to use it:** a terminal tool (`main.py`) and a browser GUI (`gui.py`, "CV Studio").

---

## Table of contents

1. [How it works](#how-it-works)
2. [Architecture](#architecture)
3. [Requirements](#requirements)
4. [Setup](#setup)
5. [Run it](#run-it)
6. [What to expect](#what-to-expect)
7. [Command-line options](#command-line-options)
8. [Review and edit commands](#review-and-edit-commands)
9. [Configuration](#configuration)
10. [Tests and evaluation](#tests-and-evaluation)
11. [Project layout](#project-layout)
12. [Limitations](#limitations)
13. [Troubleshooting](#troubleshooting)

---

## How it works

You give it a CV (PDF, DOCX, TXT or MD) and a job description. The pipeline runs in four steps:

| Step | What happens | Who does it |
|---|---|---|
| 1. Extract | Reads the CV and turns it into structured data (name, contact, jobs, bullets, skills, education). Layout and contact details are parsed with plain code and regex; the LLM only fills the gaps. | Code + Gemma |
| 2. Parse the job | Turns the job description into a title, required/preferred skills, responsibilities and ATS keywords. | Gemma |
| 3. Tailor | Ranks your facts against the job requirements, then rewrites the summary and every bullet to use the job's wording **where your real work matches**. Each rewrite is fact-checked. | LlamaIndex, Gemma, Llama 2, code guards |
| 4. Output | Computes an ATS score, squeezes the CV onto one page (by dropping the least relevant bullets, never by rewording), and writes PDF + DOCX. | Code |

After generation you can review and edit the CV (add a skill, refine the summary with AI, undo) and see the ATS score update after every change.

### The two models

| Role | Default model | Job |
|---|---|---|
| **Model A, the drafter** | `gemma3:1b` | Extracts data, parses the job, drafts every rewrite |
| **Model B, the reviewer** | `llama2` (7B) | Decides which job keywords your CV really evidences, then fact-checks every rewrite from Model A |
| **Embeddings** | `nomic-embed-text` | Used by LlamaIndex to rank your facts against job requirements. It never writes text. |

A 1B model is small and unreliable on its own, so the design never trusts it blindly: layout is parsed by code, output is forced to JSON, and every result is checked against your original CV text.

---

## Architecture

### Pipeline and modules

```mermaid
flowchart TD
    subgraph IN["Inputs"]
        CVF["CV files: pdf, docx, txt, md"]
        INFO["Extra facts typed by user (--info)"]
        JDF["Job description: file or pasted text"]
    end

    subgraph UI["Entry points - share main.prepare() and revise.Session"]
        CLI["main.py - terminal"]
        GUI["gui.py + webui/index.html - browser CV Studio"]
    end

    subgraph S1["Step 1 - Extract the CV"]
        LD["loaders.py - file to plain text"]
        ST["structure.py - unwrap lines, find sections, parse job headers"]
        EX["extract.py - regex contact + Gemma JSON for gaps"]
        GR1["ground.py - drop anything not in the source text"]
    end

    subgraph S2["Step 2 - Parse the job"]
        JD["jd.py - title, required and preferred skills, keywords"]
    end

    subgraph S3["Step 3 - Tailor"]
        RT["retrieve.py - LlamaIndex + nomic-embed-text ranks facts vs requirements"]
        TL["tailor.py - orchestrates review, draft, guard, fact-check"]
        VF["verify.py - Model B fact-check of each rewrite"]
        PR["prompts.py - short single-purpose prompts"]
    end

    subgraph S4["Step 4 - Score and output"]
        AT["ats.py - keyword + structure score"]
        OP["onepage.py - drop least relevant bullets to fit one page"]
        RN["render.py - md, html, docx, pdf via headless Chrome"]
        CH["changes.py - what each model did"]
    end

    RV["revise.py - review and edit loop, live ATS score"]

    subgraph LLM["LLM plumbing (llm.py)"]
        LC["LangChain: prompt | ChatOllama | JsonOutputParser, with retries"]
    end

    subgraph OL["Ollama server (localhost:11434)"]
        MA["Model A: gemma3:1b (drafter)"]
        MB["Model B: llama2 7B (reviewer)"]
        ME["Embeddings: nomic-embed-text"]
    end

    OUT["cv_output/: name.pdf, name.docx (+ .changes.md, .md, .html, .job.json with --all-files)"]

    CVF --> LD
    INFO --> LD
    CLI --> LD
    GUI --> LD
    LD --> ST --> EX --> GR1
    JDF --> JD
    GR1 --> TL
    JD --> TL
    JD --> RT
    GR1 --> RT
    RT --> TL
    PR --> TL
    TL --> VF
    TL --> AT
    AT --> OP --> RN --> OUT
    TL --> CH
    TL --> RV
    RV --> RN

    EX -. "LLM calls" .-> LC
    JD -. "LLM calls" .-> LC
    TL -. "LLM calls" .-> LC
    VF -. "LLM calls" .-> LC
    LC --> MA
    LC --> MB
    RT --> ME
```

### How the two LLMs interact (tailoring one bullet)

```mermaid
sequenceDiagram
    participant U as Your CV and job
    participant T as tailor.py
    participant R as retrieve.py (LlamaIndex)
    participant A as Model A - Gemma 3 1B (drafter)
    participant G as Code guards (ground.py, tailor.py)
    participant B as Model B - Llama 2 (reviewer)

    U->>T: structured CV + parsed job
    T->>R: index every fact, query with job requirements
    R-->>T: facts ranked by relevance (ranking only, writes no text)
    T->>B: Stage 1 - which job keywords does this CV truly evidence?
    B-->>T: evidenced keywords and gaps (checked against the CV text, gaps are never inserted)
    loop every summary sentence and bullet
        T->>A: rewrite this bullet using the job's wording, keep numbers and facts
        A-->>T: draft (JSON)
        T->>G: no invented numbers? no new tools? nothing important lost? no ownership claims?
        alt guards fail
            G-->>T: rejected, with reason
        else guards pass
            T->>B: fact-check - are the newly added words new facts?
            B-->>T: accept or reject
            Note over T,B: a word Model B flags only counts if it appears nowhere in your CV
        end
        opt rejected
            T->>A: retry once, with the rejection reason fed back
        end
        Note over T: still rejected - the original bullet is kept unchanged
    end
    T-->>U: tailored CV, ATS score, changes report
```

Key design rules:

- **Code decides, models suggest.** Layout parsing, contact details, numbers and keyword matching are deterministic.
- **Grounding.** Anything a model returns that is not in your source text is removed.
- **Fail safe.** If a rewrite cannot be verified, the original wording is kept. If Ollama's reviewer is unavailable, drafts still pass the code guards.
- **Retrieval only ranks.** LlamaIndex orders bullets and chooses what to drop for one page; it never writes text. If it is unavailable the tool falls back to job-word overlap and says so.

---

## Requirements

| Requirement | Details |
|---|---|
| **OS** | macOS, Linux or Windows. Developed on macOS. |
| **Python** | **3.10 or newer is recommended.** 3.9 runs, but with the currently installed LlamaIndex the retrieval step switches itself off and the tool falls back to job-word overlap (see [Troubleshooting](#troubleshooting)). |
| **Ollama** | Installed and running. <https://ollama.com/download> |
| **Models** | `gemma3:1b`, `llama2`, `nomic-embed-text`: about 5 GB of disk in total |
| **Memory** | Llama 2 7B is the heavy one. Roughly 8 GB RAM free as a minimum, 16 GB comfortable (approximate; not measured). |
| **Google Chrome or Chromium** | Needed only to produce the **PDF**. Without it you still get the DOCX. |
| **Python packages** | Listed in `requirements.txt`: `langchain-core`, `langchain-ollama`, `llama-index-core`, `llama-index-embeddings-ollama`, `pdfplumber`, `python-docx`, `banks` |
| **Internet** | Only for the one-time downloads (Ollama, models, pip packages). Not needed afterwards. |

The input CV must be a **text-based** file. Scanned PDFs and images are not supported (no OCR).

---

## Setup

```bash
# 1. Get the code
git clone <this-repo-url>
cd <repo-folder>

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Install Ollama (https://ollama.com/download), then pull the models (about 5 GB)
ollama pull gemma3:1b
ollama pull llama2
ollama pull nomic-embed-text

# 5. Make sure the Ollama server is running
ollama serve                          # the desktop app starts it automatically; skip if already running
```

Quick check that everything is in place:

```bash
ollama list                           # should show gemma3:1b, llama2 and nomic-embed-text
python main.py --help
```

---

## Run it

Run all commands from the repository folder with the virtual environment active.

### Option A: browser GUI (easiest)

```bash
python gui.py
```

This opens <http://127.0.0.1:8765> (local machine only; it uses only the Python standard library).

1. Drop your CV file(s), or type facts about yourself.
2. Paste the job description (or click **Load sample**).
3. Press **Generate** and watch the live progress pane.
4. Use the tabs: **Preview** (A4 page, PDF/DOCX download), **ATS score**, **Review & edit**, **What changed**.

Options: `python gui.py --port 9000 --no-open --out ~/Documents/cv_output`

About the addresses in this README:
- `127.0.0.1` ("localhost") always means *your own computer*, so it is the same for every user and is not anyone's real IP. Nobody else on your network can open your CV Studio.
- `8765` is just the default port for CV Studio. If it is busy, the app picks the next free one (up to +19) and prints the exact URL in the terminal, so use that URL.
- `11434` is Ollama's standard port. Change it only if your Ollama runs elsewhere: use `--host` for `main.py`, or set the `OLLAMA_HOST_URL` environment variable (the GUI reads the variable).

`run_gui.command` is a macOS double-click launcher. It expects a virtual environment at `../.venv` (one folder above the repo), so if you created `.venv` inside the repo as shown above, run `python gui.py` instead.

### Option B: terminal

Try it with the bundled fictional sample first:

```bash
python main.py --resume sample/resume_asha.txt --jd sample/job_description.txt --out cv_output
```

With your own files:

```bash
python main.py --resume ~/Documents/my_resume.pdf --jd ~/Downloads/job_description.txt --out ~/Documents/cv_output
```

More samples from other fields (marketing, nursing, new graduate) are in `sample/examples/`:

```bash
python main.py --resume sample/examples/resume_nurse.txt --jd sample/examples/job_nurse.txt --out cv_output
```

Review and edit interactively with a live ATS score after every change:

```bash
python main.py --resume my_resume.pdf --jd job.txt --interactive
```

Or apply edits non-interactively:

```bash
python main.py --resume my_resume.pdf --jd job.txt --feedback "skill add Kubernetes" --feedback "refine summary mention Kafka, keep it short"
```

---

## What to expect

**Progress output** (terminal):

```
[1/4] extracting resume data ...
[2/4] parsing job description ...
[3/4] tailoring CV to '<job title>' ... (LlamaIndex + nomic-embed-text)
[4/4] ATS check
  ...ATS score, matched and missing keywords...
  reviewer (llama2): checked N rewrites, rejected N, unavailable N
```

**Output files** (in `--out`, default `./cv_output`):

| File | When |
|---|---|
| `<name>.pdf` | Always, if Chrome/Chromium is installed |
| `<name>.docx` | Always |
| `<name>.changes.md` | With `--all-files`. What each model did, ATS before/after, LlamaIndex evidence, bullets dropped for one page. |
| `<name>.md`, `<name>.html`, `<name>.job.json` | With `--all-files` |

A finished example from the sample data is in `sample/example_output_gemma3_1b_llama2/`.

**Behaviour you should expect:**

- **Runs locally and can take a while.** Two models and many small calls are involved. Time depends on your hardware.
- **One A4 page by default.** The font shrinks to a minimum, then the least job-relevant bullets are dropped (reported, never reworded). Use `--full` to turn this off.
- **Gaps stay gaps.** If the job asks for a skill your CV does not show, the tool reports it as missing. It will not add it. Add it yourself with `skill add <name>` if it is true.
- **Not every bullet changes.** A rewrite that fails a check is discarded and your original wording is kept.
- **ATS score** is 70% keyword coverage (required skills count double) and 30% structure checks (email, phone, sections, summary length, overall length). It is a guide, not a guarantee of what any real ATS will do.
- **Warnings** such as `warning: ... invalid JSON` can appear when the 1B model fails on a section. The run continues, and that section keeps its original content.
- **Review the output before sending it.** You are responsible for the final CV.

---

## Command-line options

Run `python main.py --help` for the full list.

| Option | Meaning |
|---|---|
| `--resume FILE [FILE ...]` | Existing CV(s): `.pdf .docx .txt .md`. Several files are merged. |
| `--info "text"` | Extra facts typed by you. Can be used instead of, or alongside, `--resume`. |
| `--jd FILE\|TEXT` | **Required.** Job description as a file path or pasted text. |
| `--out DIR` | Output folder (default `cv_output`) |
| `--name STEM` | Output file name (default: candidate name) |
| `--model TAG` | Model A, drafter (default `gemma3:1b`) |
| `--reviewer TAG` | Model B, reviewer (default `llama2`) |
| `--host URL` | Ollama server (default `http://localhost:11434`) |
| `--embed-model NAME` | Retrieval embedding model (default `nomic-embed-text`). `bow` = offline word-overlap embedding, `none` = retrieval off. |
| `--strict` | Light edits only; the job's wording is not introduced |
| `--all-files` | Also write `.changes.md`, `.md`, `.html`, `.job.json` |
| `--full` | Do not squeeze onto one page |
| `--interactive` | Open the review/edit prompt after generation |
| `--feedback CMD` | Run one edit command non-interactively (repeatable) |

---

## Review and edit commands

Used at the `cv>` prompt (`--interactive`), with `--feedback`, or in the GUI terminal pane.

| Command | Effect |
|---|---|
| `show` | Print the CV |
| `score` | ATS score, matched and missing keywords |
| `summary <text>` | Replace the summary with your own text |
| `skill add <name>` / `skill remove <name>` | Edit skills |
| `bullet <job#> <text>` | Add a bullet you wrote to job number `<job#>` |
| `achievement <text>` | Add an achievement you wrote |
| `refine summary <instruction>` | The LLM rewrites the summary, e.g. `refine summary mention Kafka, keep it short` |
| `refine job <job#> <instruction>` | The LLM rewrites a job's bullets |
| `undo` | Revert the last edit |
| `save` | Write the output files |
| `quit` | Leave review mode |

---

## Configuration

Defaults live in `config.py`. The first four can be overridden with environment variables.

| Setting | Default | Env variable |
|---|---|---|
| Drafter model | `gemma3:1b` | `CV_MODEL` |
| Reviewer model | `llama2` | `CV_REVIEW_MODEL` |
| Embedding model | `nomic-embed-text` | `CV_EMBED_MODEL` |
| Ollama URL | `http://localhost:11434` | `OLLAMA_HOST_URL` |
| Temperature | `0.2` (low, so rewrites stay faithful) | - |
| Context window | `8192` | - |
| JSON retries | `2` | - |
| Max source characters | `12000` (longer input is truncated) | - |
| Max generated tokens | `1536` | - |
| Max bullets per job | `8` | - |

Example: `CV_MODEL=gemma3:4b python main.py --resume my_cv.pdf --jd job.txt`. Other models work if Ollama can serve them, but the prompts and checks are tuned for small models and were tested with the defaults.

---

## Tests and evaluation

```bash
# Offline unit tests: the LLM is replaced by a scripted stand-in, so Ollama is not needed
python -m unittest discover -s tests -v

# Extraction accuracy against a hand-written truth file, plus ATS before/after (needs Ollama)
python evaluate.py
```

---

## Project layout

```
main.py          CLI entry point and the shared pipeline (prepare)
gui.py           Local web server for CV Studio
webui/           Browser front end (single HTML file)
config.py        Models, host, limits
llm.py           LangChain: prompt | ChatOllama (JSON mode) | JsonOutputParser, retries, Ollama health check
prompts.py       All prompts (short and single-purpose for a 1B model)
loaders.py       pdf / docx / txt / md to plain text
structure.py     Deterministic layout parsing: unwrap PDF lines, find sections, parse dated job headers
extract.py       CV text to structured JSON (regex + Gemma), with grounding filters
jd.py            Job description to structured JSON
retrieve.py      LlamaIndex retrieval: ranks the candidate's facts against job requirements
tailor.py        Stage 1 review, stage 2 draft + guards + reviewer fact-check
verify.py        Model B (reviewer) fact-check logic
ground.py        Helpers that check model output against the source text
ats.py           ATS keyword + structure score
onepage.py       One-page fit by dropping the least relevant bullets
render.py        Markdown / HTML / DOCX / PDF output
changes.py       Human-readable report of what each model did
revise.py        Review and edit session (commands above)
evaluate.py      Evaluation harness
tests/           Offline unit tests
sample/          Fictional CVs and job posts, plus an example output
```

---

## Limitations

- **No OCR.** Scanned or image-only PDFs cannot be read. Export a text-based PDF/DOCX or paste text with `--info`.
- **Small-model limits.** Gemma 3 1B sometimes returns bad JSON; the tool retries and then keeps the original content, so a few sections or bullets may come back unchanged.
- **Not a rewrite from scratch.** The tool tailors what you already have. It will not add experience, skills or numbers you do not have.
- **Layout is plain on purpose.** Single column, standard headings, no tables or images, so ATS parsers read it correctly. If you need a designed template, this is not it.
- **PDF needs Chrome or Chromium.** Without it only DOCX is written.
- **Local only.** Everything depends on your Ollama setup and hardware.

---

## Troubleshooting

| Message or symptom | Fix |
|---|---|
| `Cannot reach Ollama at http://localhost:11434` | Start it with `ollama serve` (or open the Ollama app). If it runs on another machine, pass `--host`. |
| `Model '...' is not available locally` | Run `ollama pull <model>` for the model named in the message. |
| `Missing packages. Run: pip install -r requirements.txt` | Activate your virtual environment and run `pip install -r requirements.txt`. |
| No PDF produced, only DOCX | Install Google Chrome or Chromium. |
| `Could not read any resume text from the input` | The file is probably a scanned PDF or image. Use a text-based file or `--info`. |
| `retrieval off (TypeError: unsupported operand type(s) for \|: 'type' and 'NoneType')` | Your Python is 3.9 and a newer LlamaIndex needs 3.10+ syntax. Use Python 3.10 or newer. On 3.9 the CV is still produced without LlamaIndex ranking (the tool falls back to job-word overlap); `--embed-model bow` does not help here because it also needs LlamaIndex. |
| `warning: ... invalid JSON` | The 1B model failed on that part after retries. The original content for that part is kept. Re-run, or fix it with the edit commands. |
| Output is slow | Both models are loaded locally. Close other heavy apps, or try `--embed-model none` to skip retrieval. |
| The tool changed nothing in some bullets | Expected. Rewrites that fail a check are rejected and your original wording is kept. Check `--all-files` and read `<name>.changes.md`. |

---

*All sample people, emails, phone numbers and companies in `sample/` and `tests/` are fictional.*
