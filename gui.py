#!/usr/bin/env python3
"""CV Studio - browser GUI for the CV-creation pipeline (the terminal version, main.py, is unchanged and still works).

    python gui.py                 start on http://127.0.0.1:8765 and open the browser
    python gui.py --port 9000 --no-open

Standard library only (no extra pip packages). It binds to 127.0.0.1, so the page is reachable from this machine only.
The pipeline is the same code the CLI runs (main.prepare + revise.Session); the GUI just streams its progress lines,
shows the ATS score live and turns every review command into a button.
"""
import argparse
import base64
import json
import mimetypes
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

def _use_project_venv() -> None:
    """`python3 gui.py` with the system Python has no langchain: re-run with the project's .venv interpreter instead."""
    try:
        import langchain_core  # noqa: F401
        return
    except ImportError:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    for root in (os.path.join(here, ".venv"), os.path.join(here, "..", ".venv")):
        py = os.path.join(root, "bin", "python")
        if os.path.exists(py) and os.path.realpath(root) != os.path.realpath(sys.prefix) \
                and not os.environ.get("CV_STUDIO_REEXEC"):      # (the venv's python is a symlink to the system one: compare prefixes)
            os.environ["CV_STUDIO_REEXEC"] = "1"
            print("Using the project virtual environment: " + os.path.normpath(py))
            os.execv(py, [py] + sys.argv)
    sys.exit("Missing packages. Run:  pip install -r requirements.txt   (or create .venv next to the Codebase folder)")


_use_project_venv()

import config  # noqa: E402
import main as cli  # noqa: E402
from ats import ats_report
from render import find_chrome, to_html
from revise import Session

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(HERE, "webui")
SAMPLE_DIR = os.path.join(HERE, "sample")
MAX_BODY = 40 * 1024 * 1024
JOBS: Dict[str, "Job"] = {}


class Job:
    """One generation run plus its review session. All mutation happens under `lock`."""
    def __init__(self, out_dir: str, one_page: bool):
        self.id = uuid.uuid4().hex[:10]
        self.state = "queued"                      # queued -> running -> done | error
        self.step = 0                              # 0..4 (the [n/4] markers of the pipeline)
        self.logs: List[str] = []
        self.error = ""
        self.out_dir, self.one_page = out_dir, one_page
        self.stem = ""
        self.sess: Optional[Session] = None
        self.prep: Dict[str, Any] = {}
        self.version = 0                           # bumped on every CV change so the page knows when to refresh the preview
        self.lock = threading.RLock()
        self.started = time.time()
        self.finished = 0.0
        self.tmp = tempfile.mkdtemp(prefix="cvstudio_")

    def log(self, text: str) -> None:
        with self.lock:
            for line in str(text).splitlines() or [""]:
                self.logs.append(line)
                m = re.match(r"\[(\d)/4\]", line)
                if m:
                    self.step = int(m.group(1))


def _clean(cv: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in cv.items() if not k.startswith("_")}


def _files(job: Job) -> List[Dict[str, Any]]:
    out = []
    if job.stem and os.path.isdir(job.out_dir):
        for ext in ("pdf", "docx", "html", "md"):
            p = os.path.join(job.out_dir, "%s.%s" % (job.stem, ext))
            if os.path.exists(p):
                out.append({"name": os.path.basename(p), "ext": ext, "size": os.path.getsize(p)})
    return out


def snapshot(job: Job, since: int = 0) -> Dict[str, Any]:
    """JSON the page polls: progress, new log lines and (once ready) the CV, its ATS report and the downloads."""
    with job.lock:
        d: Dict[str, Any] = {"id": job.id, "state": job.state, "step": job.step, "error": job.error,
                             "logs": job.logs[since:], "log_total": len(job.logs), "version": job.version,
                             "elapsed": round((job.finished or time.time()) - job.started, 1)}
        if job.sess is not None:
            cv, jd = job.sess.cv, job.sess.jd
            d.update({"cv": _clean(cv), "jd": {k: v for k, v in jd.items() if not k.startswith("_")},
                      "ats": ats_report(cv, jd), "files": _files(job), "stem": job.stem,
                      "history": len(job.sess.history), "dropped": list(job.sess.dropped),
                      "changes": job.prep.get("changes", ""),
                      "stats": cv.get("_reviewer_stats", {}), "warnings": cv.get("_warnings", [])})
        return d


def run_job(job: Job, ns: argparse.Namespace) -> None:
    """Worker thread: prepare() (steps 1-4), then open the review session and write the first set of files."""
    with job.lock:
        job.state = "running"
    try:
        job.log("$ python main.py --model %s --reviewer %s --embed-model %s%s%s" % (
            ns.model, ns.reviewer, ns.embed_model, " --strict" if ns.strict else "", " --full" if ns.full else ""))
        st = cli.prepare(ns, job.log)
        with job.lock:
            job.prep = st
            job.stem = st["stem"]
            job.sess = Session(st["tailored"], st["jd"], st["llm"], st["source"], ns.out, st["stem"],
                               one_page=not ns.full, retrieval=st["retrieval"], keep_all=ns.all_files)
            job.step = 4
        job.log("writing files (one page: %s) ..." % ("no" if ns.full else "yes"))
        job.log(job.sess.apply("save"))
        if job.sess.dropped:
            job.log("  one page: dropped %d least job-relevant line(s)" % len(job.sess.dropped))
        with job.lock:
            job.version += 1
            job.state, job.finished = "done", time.time()
        job.log("done in %.0fs" % (job.finished - job.started))
    except cli.PipelineError as exc:                      # bad input: say it plainly
        _fail(job, str(exc))
    except (Exception, SystemExit) as exc:                # SystemExit: check_ollama() uses it for "Ollama is down"
        if not isinstance(exc, SystemExit):
            job.log(traceback.format_exc(limit=3))
        _fail(job, str(exc) or exc.__class__.__name__)
    finally:
        shutil.rmtree(job.tmp, ignore_errors=True)


def _fail(job: Job, message: str) -> None:
    job.log("error: " + message)
    with job.lock:
        job.state, job.error, job.finished = "error", message, time.time()


def ollama_status(host: str) -> Dict[str, Any]:
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=2) as r:
            models = sorted(m.get("name", "") for m in json.load(r).get("models", []))
        return {"online": True, "models": models}
    except (urllib.error.URLError, OSError, ValueError):
        return {"online": False, "models": []}


def read_sample() -> Dict[str, str]:
    def rd(n: str) -> str:
        p = os.path.join(SAMPLE_DIR, n)
        return open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    return {"resume_name": "resume_asha.txt", "resume": rd("resume_asha.txt"), "jd": rd("job_description.txt")}


def make_namespace(body: Dict[str, Any], tmp: str, out_dir: str) -> argparse.Namespace:
    """Same defaults and flags as the CLI, filled from the form."""
    ns = cli.build_parser().parse_args(["--jd", "x"])
    paths = []
    for i, f in enumerate(body.get("resumes") or []):
        name = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(str(f.get("name") or "resume%d.txt" % i)))
        p = os.path.join(tmp, "%d_%s" % (i, name))
        with open(p, "wb") as fh:
            fh.write(base64.b64decode(f.get("data") or ""))
        paths.append(p)
    ns.resume, ns.info, ns.jd = paths, str(body.get("info") or ""), str(body.get("jd") or "").strip()
    ns.out, ns.name = out_dir, ""
    for key, default in (("model", config.DEFAULT_MODEL), ("reviewer", config.REVIEW_MODEL),
                         ("embed_model", config.EMBED_MODEL), ("host", config.DEFAULT_HOST)):
        setattr(ns, key, str(body.get(key) or default).strip())
    ns.strict, ns.full = bool(body.get("strict")), not bool(body.get("one_page", True))
    ns.all_files, ns.interactive, ns.feedback = False, False, []
    if not ns.jd:
        raise cli.PipelineError("Paste the job description first.")
    return ns


class Handler(BaseHTTPRequestHandler):
    server_version = "CVStudio/1.0"
    out_dir = os.path.join(HERE, "cv_output")
    allowed_hosts: set = set()

    def log_message(self, fmt, *args):                    # keep the terminal quiet; the page has its own log pane
        pass

    # ---- helpers -------------------------------------------------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _host_ok(self) -> bool:                           # blocks DNS-rebinding: only our own origin may talk to us
        return (self.headers.get("Host") or "").lower() in self.allowed_hosts

    def _body(self) -> Dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise cli.PipelineError("Upload too large (limit %d MB)." % (MAX_BODY // 1048576))
        return json.loads(self.rfile.read(n) or b"{}")

    def _job(self, jid: str) -> Optional[Job]:
        return JOBS.get(jid)

    # ---- routes --------------------------------------------------------------------------------------------------
    def do_GET(self):
        if not self._host_ok():
            return self._send(403, b"forbidden", "text/plain")
        path, _, query = self.path.partition("?")
        q = dict(p.split("=", 1) for p in query.split("&") if "=" in p)
        if path in ("/", "/index.html"):
            with open(os.path.join(WEB, "index.html"), "rb") as fh:
                return self._send(200, fh.read(), "text/html; charset=utf-8")
        if path == "/api/status":
            o = ollama_status(config.DEFAULT_HOST)
            return self._json({**o, "chrome": bool(find_chrome()), "host": config.DEFAULT_HOST,
                               "defaults": {"model": config.DEFAULT_MODEL, "reviewer": config.REVIEW_MODEL,
                                            "embed_model": config.EMBED_MODEL}, "out_dir": self.out_dir})
        if path == "/api/sample":
            return self._json(read_sample())
        m = re.match(r"^/api/job/([0-9a-f]+)(?:/(preview|file/[^/]+))?$", path)
        if m:
            job = self._job(m.group(1))
            if job is None:
                return self._json({"error": "unknown job"}, 404)
            if m.group(2) is None:
                return self._json(snapshot(job, int(q.get("since", "0") or 0)))
            if m.group(2) == "preview":
                with job.lock:
                    if job.sess is None:
                        return self._send(404, b"not ready", "text/plain")
                    html = to_html(_clean(job.sess.cv), compact=True, pt=10.0)
                return self._send(200, html.encode("utf-8"), "text/html; charset=utf-8")
            name = os.path.basename(m.group(2)[5:])
            if name not in [f["name"] for f in _files(job)]:
                return self._send(404, b"no such file", "text/plain")
            p = os.path.join(job.out_dir, name)
            with open(p, "rb") as fh:
                data = fh.read()
            ctype = mimetypes.guess_type(p)[0] or "application/octet-stream"
            return self._send(200, data, ctype, {"Content-Disposition": 'attachment; filename="%s"' % name})
        self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if not self._host_ok():
            return self._send(403, b"forbidden", "text/plain")
        path = self.path.partition("?")[0]
        try:
            body = self._body()
            if path == "/api/generate":
                job = Job(self.out_dir, one_page=bool(body.get("one_page", True)))
                ns = make_namespace(body, job.tmp, self.out_dir)
                JOBS[job.id] = job
                threading.Thread(target=run_job, args=(job, ns), daemon=True).start()
                return self._json({"id": job.id})
            m = re.match(r"^/api/job/([0-9a-f]+)/command$", path)
            if m:
                job = self._job(m.group(1))
                if job is None or job.sess is None:
                    return self._json({"error": "no active session"}, 404)
                line = str(body.get("line") or "")
                with job.lock:
                    before = len(job.sess.history)
                    msg = job.sess.apply(line)
                    if len(job.sess.history) != before or line.split(" ")[0].lower() == "undo":
                        job.version += 1
                    job.log("cv> " + line)
                    job.log(msg)
                return self._json({"message": msg, "snapshot": snapshot(job, int(body.get("since") or 0))})
            self._send(404, b"not found", "text/plain")
        except cli.PipelineError as exc:
            self._json({"error": str(exc)}, 400)
        except (ValueError, KeyError) as exc:
            self._json({"error": "bad request: %s" % exc}, 400)
        except Exception as exc:                          # never let one bad request kill the server
            self._json({"error": "%s: %s" % (exc.__class__.__name__, exc)}, 500)


def pick_port(preferred: int) -> int:
    for port in [preferred] + list(range(preferred + 1, preferred + 20)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise SystemExit("No free port near %d." % preferred)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CV Studio: browser GUI for the CV-creation pipeline.")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", default=os.path.join(HERE, "cv_output"), help="where the generated CVs are written")
    ap.add_argument("--no-open", action="store_true", help="do not open the browser automatically")
    args = ap.parse_args(argv)
    port = pick_port(args.port)
    Handler.out_dir = os.path.abspath(os.path.expanduser(args.out))
    Handler.allowed_hosts = {"127.0.0.1:%d" % port, "localhost:%d" % port}
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    url = "http://127.0.0.1:%d/" % port
    print("CV Studio running at %s   (Ctrl+C to stop)" % url)
    print("Ollama: %s | output folder: %s" % ("online" if ollama_status(config.DEFAULT_HOST)["online"] else "NOT reachable (run: ollama serve)",
                                              Handler.out_dir))
    if not args.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye")
    return 0


if __name__ == "__main__":
    sys.exit(main())
