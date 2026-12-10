#!/usr/bin/env python3
"""miniharness - small agent harness for local LLMs (llama.cpp / OpenAI-compatible).

Reads and edits text files inside one folder, built for SMALL context windows.
Only the Python standard library is used (Python >= 3.8, Linux / macOS / Windows).
"""
import argparse
import atexit
import codecs
import configparser
import difflib
import ipaddress
import inspect
import json
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:  # line editing + history on Linux/macOS; harmless if missing (Windows)
    import readline
except ImportError:
    readline = None

DEFAULT_URL = "http://127.0.0.1:8080/v1"
DEFAULT_CTX = 4096
MAX_FILE_BYTES = 4_000_000
BINARY_EXT = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".gz", ".tar", ".7z",
              ".exe", ".dll", ".so", ".bin", ".gguf", ".pyc", ".mp3", ".mp4", ".wav", ".sqlite", ".db"}
PROTECTED_NAMES = {"miniharness.ini", "miniharness-server.log"}   # the model must not touch its own config
SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv"}


# ----------------------------------------------------------------- terminal
class Term:
    color = False

    @staticmethod
    def setup():
        for s in (sys.stdout, sys.stderr):
            try:
                s.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError):
                pass
        Term.color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        if Term.color and os.name == "nt":
            os.system("")  # enables ANSI escape processing in the Windows console


def paint(code, s):
    return "\033[%sm%s\033[0m" % (code, s) if Term.color else s


def dim(s):
    return paint("2", s)


def say(s="", end="\n"):
    print(s, end=end, flush=True)


# ------------------------------------------------------------------- tools
class ToolError(Exception):
    pass


def _spec(name, desc, params, required=()):
    props = {k: {"type": t, **({"description": d} if d else {})} for k, (t, d) in params.items()}
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": list(required)}}}


TOOL_SPECS = [
    _spec("list_files", "List files/folders (path default '.').",
          {"path": ("string", ""), "recursive": ("boolean", "")}),
    _spec("read_file", "Read a text file in chunks; continue with start_line.",
          {"path": ("string", ""), "start_line": ("integer", ""), "max_lines": ("integer", "")},
          ["path"]),
    _spec("search", "Regex search in a file/folder; returns path:line: text.",
          {"pattern": ("string", ""), "path": ("string", "")}, ["pattern"]),
    _spec("edit_file", "Replace one exact, unique snippet 'old' with 'new'.",
          {"path": ("string", ""), "old": ("string", ""), "new": ("string", "")},
          ["path", "old", "new"]),
    _spec("write_file", "Create/overwrite a file, or append=true to append.",
          {"path": ("string", ""), "content": ("string", ""), "append": ("boolean", "")},
          ["path", "content"]),
]


SCRIPT_SPECS = [
    _spec("run_script", "Run a script for mechanical bulk work (no AI needed). Deleted after the run unless "
          "keep=true (recurring tasks only; needs name+description). No code = run saved script 'name'; "
          "delete=true removes it.",
          {"code": ("string", ""), "reason": ("string", "why a script instead of by hand; the user sees it"),
           "language": ("string", "python|shell"), "args": ("string", ""),
           "name": ("string", ""), "keep": ("boolean", ""), "description": ("string", ""),
           "delete": ("boolean", "")}),
    _spec("list_scripts", "List the saved scripts (name: description).", {}),
]


def make_diff(old, new, name, limit=40):
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(),
                                      "a/" + name, "b/" + name, lineterm="", n=2))
    out = []
    for ln in lines[:limit]:
        if ln.startswith("+") and not ln.startswith("+++"):
            ln = paint("32", ln)
        elif ln.startswith("-") and not ln.startswith("---"):
            ln = paint("31", ln)
        else:
            ln = dim(ln)
        out.append(ln)
    if len(lines) > limit:
        out.append(dim("... (%d more diff lines)" % (len(lines) - limit)))
    return "\n".join(out)


class Tools:
    def __init__(self, root, confirm, cap):
        self.root = Path(root).resolve()
        self.confirm = confirm      # confirm(title, preview) -> bool
        self.cap = cap              # cap() -> max chars of one tool result
        self.protected = set()      # resolved paths the model may neither read nor change (config, log)
        self.changed = set()        # relative paths written during the current turn
        self.scripts = None         # ScriptRunner when scripts are enabled
        self.table = {s["function"]["name"]: getattr(self, s["function"]["name"])
                      for s in TOOL_SPECS + SCRIPT_SPECS}

    # -- helpers
    def is_protected(self, full):
        return full in self.protected or full.name.lower() in PROTECTED_NAMES

    def resolve(self, p):
        full = (self.root / str(p or ".").strip()).resolve()
        try:
            full.relative_to(self.root)
        except ValueError:
            raise ToolError("path is outside the project folder")
        if self.is_protected(full):
            raise ToolError("'%s' is protected (miniharness's own config/log)" % full.name)
        return full

    def rel(self, full):
        r = full.relative_to(self.root).as_posix()
        return r if r != "." else "."

    @staticmethod
    def load(full):
        if full.stat().st_size > MAX_FILE_BYTES:
            raise ToolError("file too large")
        data = full.read_bytes()
        if b"\0" in data[:8192]:
            raise ToolError("binary file")
        bom = data.startswith(codecs.BOM_UTF8)
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ToolError("not a UTF-8 text file")
        return text.replace("\r\n", "\n"), "\r\n" in text, bom

    @staticmethod
    def save(full, text, crlf, bom):
        if crlf:
            text = text.replace("\n", "\r\n")
        data = text.encode("utf-8")
        if bom:
            data = codecs.BOM_UTF8 + data
        full.parent.mkdir(parents=True, exist_ok=True)
        tmp = full.with_name(full.name + ".mh-tmp")
        tmp.write_bytes(data)
        os.replace(tmp, full)

    def walk(self, base):
        for dirpath, dirs, files in os.walk(str(base)):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for f in sorted(files):
                if not self.is_protected(Path(dirpath) / f):
                    yield Path(dirpath) / f

    # -- tools
    def run_script(self, **kw):
        if self.scripts is None:
            raise ToolError("scripts are disabled")
        return self.scripts.run(**kw)

    def list_scripts(self):
        if self.scripts is None:
            raise ToolError("scripts are disabled")
        return self.scripts.listing()

    def list_files(self, path=".", recursive=False):
        base = self.resolve(path)
        if not base.is_dir():
            raise ToolError("not a folder: " + self.rel(base))
        out = []
        if recursive:
            for f in self.walk(base):
                out.append("%s (%s)" % (self.rel(f), _size(f)))
                if len(out) >= 200:
                    break
        else:
            for e in sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                if e.name in SKIP_DIRS or self.is_protected(e):
                    continue
                out.append(e.name + "/" if e.is_dir() else "%s (%s)" % (e.name, _size(e)))
                if len(out) >= 200:
                    break
            if len(out) >= 200:
                out.append("... (list cut at 200 entries)")
        return "\n".join(out) or "[empty folder]"

    def read_file(self, path, start_line=1, max_lines=None):
        return self.read_text(path, start_line, max_lines, self.cap())

    def read_text(self, path, start_line, max_lines, cap):
        full = self.resolve(path)
        if not full.is_file():
            raise ToolError("no such file: " + str(path))
        text = self.load(full)[0]
        if not text:
            return "[%s is empty]" % self.rel(full)
        lines = text.split("\n")
        if lines[-1] == "":
            lines.pop()
        total = len(lines)
        start = max(1, _int(start_line, 1))
        limit = _int(max_lines, 0) or None
        if start > total:
            raise ToolError("start_line %d is beyond end of file (%d lines)" % (start, total))
        used, out, i = 0, [], start - 1
        while i < total and (limit is None or len(out) < limit):
            ln = lines[i]
            if len(ln) > cap:
                ln = ln[:cap] + " ...[line cut]"
            if out and used + len(ln) + 1 > cap:
                break
            out.append(ln)
            used += len(ln) + 1
            i += 1
        tail = ("[more: call read_file with start_line=%d]" % (i + 1)) if i < total else "[end of file]"
        return "[%s lines %d-%d of %d]\n%s\n%s" % (self.rel(full), start, i, total, "\n".join(out), tail)

    def search(self, pattern, path="."):
        base = self.resolve(path)
        try:
            rx = re.compile(pattern, re.I)
        except re.error:
            rx = re.compile(re.escape(pattern), re.I)
        files = [base] if base.is_file() else self.walk(base)
        out, scanned = [], 0
        for f in files:
            scanned += 1
            if scanned > 2000 or len(out) >= 40:
                break
            try:
                text = self.load(f)[0]
            except (ToolError, OSError):
                continue
            for n, ln in enumerate(text.split("\n"), 1):
                if rx.search(ln):
                    out.append("%s:%d: %s" % (self.rel(f), n, ln.strip()[:160]))
                    if len(out) >= 40:
                        out.append("... (stopped at 40 matches)")
                        break
        return "\n".join(out) or "[no matches]"

    def edit_file(self, path, old, new):
        full = self.resolve(path)
        if not full.is_file():
            raise ToolError("no such file: " + str(path))
        text, crlf, bom = self.load(full)
        old, new = str(old).replace("\r\n", "\n"), str(new).replace("\r\n", "\n")
        if not old:
            raise ToolError("'old' must not be empty (use write_file to create content)")
        n = text.count(old)
        if n == 0:
            first = old.split("\n")[0].strip()
            at = next((i for i, ln in enumerate(text.split("\n"), 1) if first and first in ln), None)
            hint = (" Its first line appears at line %d, but the full text differs; "
                    "read_file that region and copy it exactly." % at) if at else ""
            raise ToolError("'old' text not found." + hint)
        if n > 1:
            raise ToolError("'old' occurs %d times; include more surrounding text to make it unique" % n)
        result = text.replace(old, new, 1)
        if not self.confirm("edit " + self.rel(full), make_diff(text, result, self.rel(full))):
            return "Declined by user."
        self.save(full, result, crlf, bom)
        self.changed.add(self.rel(full))
        return "OK: edited %s" % self.rel(full)

    def write_file(self, path, content, append=False):
        full = self.resolve(path)
        if full.is_dir():
            raise ToolError("is a folder: " + str(path))
        old, crlf, bom = (self.load(full) if full.exists() else ("", False, False))
        content = str(content).replace("\r\n", "\n")
        if append and old and not old.endswith("\n"):
            old_part = old + "\n"
        else:
            old_part = old
        new = old_part + content if append else content
        title = ("append to " if append else "write ") + self.rel(full)
        if not full.exists():
            preview = dim("(new file, %d lines)\n" % len(new.splitlines())) + \
                "\n".join(paint("32", "+" + ln) for ln in new.splitlines()[:20])
        else:
            preview = make_diff(old, new, self.rel(full))
        if not self.confirm(title, preview):
            return "Declined by user."
        self.save(full, new, crlf, bom)
        self.changed.add(self.rel(full))
        return "OK: %s now has %d lines" % (self.rel(full), len(new.splitlines()))


def _int(v, default):
    try:
        return int(v)
    except (TypeError, ValueError):
        return default


def _size(p):
    try:
        n = p.stat().st_size
    except OSError:
        return "?"
    return "%d B" % n if n < 1024 else "%.1f KB" % (n / 1024) if n < 1 << 20 else "%.1f MB" % (n / (1 << 20))


# ------------------------------------------------------------------ client
class LLMError(Exception):
    def __init__(self, msg, status=None):
        super().__init__(msg)
        self.status = status

    @property
    def is_context(self):
        m = str(self).lower()
        return self.status == 400 and ("context" in m or "exceed" in m or "too long" in m)


def _is_local(host):
    """Loopback, private-network IPs and bare/.local/.lan hostnames: never go through a proxy."""
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_loopback or ip.is_private or ip.is_link_local
    except ValueError:
        return "." not in host or host.endswith((".local", ".lan", ".home", ".internal"))


class Client:
    def __init__(self, base, key="", model="", timeout=600):
        self.base = base.rstrip("/")
        self.key, self.model, self.timeout = key, model or "local", timeout
        local = _is_local(urllib.parse.urlparse(self.base).hostname or "")
        self.opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}) if local else urllib.request.ProxyHandler())

    def _headers(self):
        h = {"Content-Type": "application/json"}
        if self.key:
            h["Authorization"] = "Bearer " + self.key
        return h

    def _open(self, url, body=None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers())
        try:
            return self.opener.open(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", "replace")
            try:
                body = json.loads(raw)
                err = body.get("error") or body.get("message") or raw     # OpenAI/llama.cpp vs. vLLM shape
                raw = err.get("message", raw) if isinstance(err, dict) else str(err)
            except (ValueError, AttributeError):
                pass
            raise LLMError("HTTP %d: %s" % (e.code, raw.strip()[:300]), e.code)
        except urllib.error.URLError as e:
            raise LLMError("server not reachable (%s): %s" % (self.base, e.reason))

    def _json(self, url, body=None):
        try:
            with self._open(url, body) as r:
                return json.loads(r.read().decode("utf-8"))
        except (LLMError, ValueError, OSError):
            return None

    def pick_model(self):
        """First model the server lists (needed by Ollama; llama.cpp ignores the name)."""
        data = (self._json(self.base + "/models") or {}).get("data") or []
        return data[0].get("id", "") if data and isinstance(data[0], dict) else ""

    def ollama_gpu(self):
        """Share of the loaded Ollama model that sits in GPU memory (0-100), or None."""
        u = urllib.parse.urlparse(self.base)
        name = self.model.split(":")[0]
        for m in (self._json("%s://%s/api/ps" % (u.scheme, u.netloc)) or {}).get("models") or []:
            if str(m.get("name", "")).split(":")[0] == name and m.get("size"):
                return 100.0 * (m.get("size_vram") or 0) / m["size"]
        return None

    def server_ctx(self):
        """(context tokens, source) the server really runs with, or (None, None).

        llama.cpp: /props. vLLM: max_model_len. Ollama: /api/ps (loaded model) or `num_ctx` of the model's
        parameters. The model's *trained* maximum is deliberately not used."""
        u = urllib.parse.urlparse(self.base)
        root = "%s://%s" % (u.scheme, u.netloc)
        try:
            n = int(self._json(root + "/props")["default_generation_settings"]["n_ctx"])
            if n:
                return n, "llama.cpp /props"
        except (KeyError, TypeError, ValueError):
            pass
        models = (self._json(self.base + "/models") or {}).get("data") or []
        for m in models:                     # vLLM reports the real limit as max_model_len
            if isinstance(m, dict) and m.get("max_model_len") and (not self.model or m.get("id") == self.model
                                                                   or len(models) == 1):
                return int(m["max_model_len"]), "vLLM /v1/models"
        name = self.model.split(":")[0]
        for m in (self._json(root + "/api/ps") or {}).get("models") or []:
            if str(m.get("name", "")).split(":")[0] == name and m.get("context_length"):
                return int(m["context_length"]), "Ollama /api/ps"
        show = self._json(root + "/api/show", {"model": self.model}) or {}
        found = re.search(r"num_ctx\s+(\d+)", str(show.get("parameters", "")))
        if found:
            return int(found.group(1)), "Ollama model parameters"
        return None, None

    def chat(self, messages, tools, max_tokens, temperature, on_text=None, on_think=None, on_chunk=None):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": True,
                "stream_options": {"include_usage": True}}
        if tools:
            body["tools"] = tools
        content, calls, finish, usage = [], {}, None, {}
        with self._open(self.base + "/chat/completions", body) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except ValueError:
                    continue
                if ev.get("error"):
                    err = ev["error"]
                    raise LLMError(err.get("message", str(err)) if isinstance(err, dict) else str(err))
                usage = ev.get("usage") or usage
                for ch in ev.get("choices") or []:
                    d = ch.get("delta") or {}
                    think = d.get("reasoning_content") or d.get("reasoning")      # llama.cpp / vLLM
                    if on_chunk and (d.get("content") or think or d.get("tool_calls")):
                        on_chunk()
                    if think and on_think:
                        on_think(think)
                    if d.get("content"):
                        content.append(d["content"])
                        if on_text:
                            on_text(d["content"])
                    for tc in d.get("tool_calls") or []:
                        idx = tc.get("index")
                        if idx is None:  # e.g. Ollama: complete calls without index
                            idx = len(calls) if (tc.get("id") or (tc.get("function") or {}).get("name")) \
                                else max(calls, default=0)
                        c = calls.setdefault(idx, {"id": "", "name": "", "args": ""})
                        c["id"] = tc.get("id") or c["id"]
                        fn = tc.get("function") or {}
                        c["name"] = c["name"] or fn.get("name") or ""
                        a = fn.get("arguments", "")
                        c["args"] += a if isinstance(a, str) else json.dumps(a)
                    finish = ch.get("finish_reason") or finish
        return {"content": "".join(content), "calls": [calls[k] for k in sorted(calls)],
                "finish": finish, "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens")}


# ------------------------------------------------------------------ timer
def fmt_secs(t):
    return "%.1fs" % t if t < 60 else "%dm %02ds" % (t // 60, t % 60)


def _w(text):
    sys.stdout.write(text)
    sys.stdout.flush()


class Footer:
    """Status bar pinned to the last terminal line (scroll region), updated live.
    Only active on a real terminal; everything else keeps scrolling above it.

    Terminals reset the scroll region when they are resized, so the region is set again on every
    redraw, and a watcher thread repaints at once when the terminal size changes."""

    def __init__(self):
        self.on, self.size, self.text_fn, self.lock = False, (0, 0), lambda: "", threading.RLock()

    def enable(self, text_fn):
        if self.on or not (sys.stdout.isatty() and sys.stdin.isatty()) or os.environ.get("TERM") == "dumb":
            return False
        if shutil.get_terminal_size()[1] < 8:
            return False
        if os.name == "nt":
            os.system("")                   # enable VT sequences in the Windows console
        self.text_fn, self.size, self.on = text_fn, tuple(shutil.get_terminal_size()), True
        _w("\n\033[1A")                    # make room: the cursor leaves the last row
        self.draw()
        atexit.register(self.disable)
        threading.Thread(target=self.watch, daemon=True).start()
        return True

    def watch(self):
        while self.on:
            time.sleep(0.3)
            if self.on and tuple(shutil.get_terminal_size()) != self.size:
                self.reflow()

    def reflow(self):
        """The terminal was resized: it dropped the scroll region and may have put the cursor on the
        last row. Scroll once so the cursor is above the bar, then paint everything again."""
        with self.lock:
            self.size = tuple(shutil.get_terminal_size())
            _w("\n\033[1A")
            self.paint()

    def draw(self):
        if self.on:
            with self.lock:
                self.paint()

    def paint(self):
        cols, rows = shutil.get_terminal_size()
        try:
            text = self.text_fn() or ""
        except Exception:                   # a status bar must never take the program down
            text = ""
        # save cursor; (re)set the scroll region above the bar; draw the bar; restore cursor
        _w("\0337\033[1;%dr\033[%d;1H\033[2K\033[7m%s\033[0m\0338" %
           (rows - 1, rows, text[:cols - 1].ljust(cols - 1)))

    def disable(self):
        with self.lock:
            if self.on:
                self.on = False
                rows = shutil.get_terminal_size()[1]
                _w("\0337\033[r\033[%d;1H\033[2K\0338" % rows)


FOOTER = Footer()
INLINE_LABELS = ("waiting for model", "summarizing old messages", "checking changes", "thinking",
                 "running script")


class Ticker:
    """Times a turn (user waiting time excluded) and shows it live: in the pinned footer if there
    is one, otherwise as a line that appears while nothing else is on screen."""

    def __init__(self, live=None, footer=None):
        self.footer = footer
        self.live = (sys.stdout.isatty() if live is None else live) and footer is None
        self.lock = threading.Lock()
        self.label, self.t0, self.paused_s, self.pause_at = "", None, 0.0, None
        self.chunks, self.first_chunk = 0, None
        self.shown, self.stopper, self.thread = False, threading.Event(), None

    def elapsed(self):
        if self.t0 is None:
            return 0.0
        now = self.pause_at or time.time()
        return now - self.t0 - self.paused_s

    def call_started(self):
        self.chunks, self.first_chunk = 0, None

    def chunk(self):
        """One streamed piece from the model (about one token)."""
        if self.first_chunk is None:
            self.first_chunk = time.time()
            if self.footer:
                self.label = "generating"
        self.chunks += 1

    def rate(self):
        if self.first_chunk and self.chunks > 3 and time.time() - self.first_chunk > 0.5:
            return self.chunks / (time.time() - self.first_chunk)
        return 0.0

    def start(self):
        self.t0, self.paused_s, self.pause_at, self.label = time.time(), 0.0, None, ""
        self.stopper.clear()
        if self.live or self.footer:
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()

    def loop(self):
        while not self.stopper.wait(0.25):
            with self.lock:
                self.draw()

    def draw(self):
        if self.footer:
            self.footer.draw()
        elif self.live and self.label in INLINE_LABELS and self.pause_at is None:
            sys.stdout.write("\r" + dim("· %s  %s" % (fmt_secs(self.elapsed()), self.label)) + "\033[K")
            sys.stdout.flush()
            self.shown = True

    def erase(self):
        if self.shown:
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()
            self.shown = False

    def phase(self, label):
        """What we are doing now. Without a footer the live line only shows while we merely wait."""
        if self.t0 is None:
            return
        with self.lock:
            self.label = label
            if self.footer or label in INLINE_LABELS:
                self.draw()
            else:
                self.erase()

    def pause(self):
        """Stop counting while the user is asked something."""
        if self.t0 is not None and self.pause_at is None:
            with self.lock:
                self.erase()
                self.pause_at = time.time()
                if self.footer:
                    self.footer.draw()

    def resume(self):
        if self.t0 is not None and self.pause_at is not None:
            self.paused_s += time.time() - self.pause_at
            self.pause_at = None

    def stop(self):
        """-> active seconds of the turn."""
        if self.thread:
            self.stopper.set()
            self.thread.join(timeout=2)
            self.thread = None
        with self.lock:
            self.erase()
        t = self.elapsed()
        self.t0 = None
        return t


# ------------------------------------------------------------------ scripts
SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)", re.I)
LANGS = {"python": ".py", "shell": ".ps1" if os.name == "nt" else ".sh"}
LANG_ALIASES = {"py": "python", "python3": "python", "sh": "shell", "bash": "shell", "powershell": "shell",
                "ps1": "shell", "pwsh": "shell"}
HEADER = "# miniharness script: "


def clean_env(root):
    """Environment for scripts: no API keys/tokens/passwords from the parent, UTF-8 everywhere."""
    env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
    env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "MINIHARNESS_PROJECT": str(root)})
    return env


def script_argv(lang, path):
    if lang == "python":
        return [sys.executable, "-I", "-B", "-X", "utf8", str(path)]     # -I: ignore PYTHONPATH/user site/cwd
    if os.name == "nt":
        return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(path)]
    return [shutil.which("bash") or "sh", str(path)]


def kill_tree(p):
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        else:
            os.killpg(p.pid, signal.SIGKILL)
    except OSError:
        p.kill()


class ScriptRunner:
    """Lets the model write a script, run it (after the user approved the code) and throw it away again.
    Scripts the model marks as recurring are kept in <project>/<dirname>/ and can be run by name."""

    def __init__(self, tools, timeout=60, dirname="scripts", confirm=None, phase=None, inform=None):
        self.tools, self.timeout, self.dirname = tools, timeout, dirname
        self.confirm = confirm or (lambda title, preview: False)    # confirm(title, code) -> bool
        self.phase = phase or (lambda label: None)
        self.inform = inform or (lambda message: None)              # tells the user what was decided and why
        self.last_path = None

    @property
    def kept_dir(self):
        return self.tools.root / self.dirname

    @staticmethod
    def lang_of(name):
        lang = LANG_ALIASES.get(str(name or "python").strip().lower(), str(name or "python").strip().lower())
        if lang not in LANGS:
            raise ToolError("language must be python or shell")
        return lang

    def kept(self):
        """{name: (path, language, description)} of the saved scripts."""
        out = {}
        for ext, lang in ((".py", "python"), (".sh", "shell"), (".ps1", "shell")):
            for f in sorted(self.kept_dir.glob("*" + ext)) if self.kept_dir.is_dir() else []:
                desc = ""
                try:
                    first = f.read_text(encoding="utf-8", errors="replace").split("\n", 1)[0]
                    desc = first[len(HEADER):].strip() if first.startswith(HEADER) else ""
                except OSError:
                    pass
                out[f.stem] = (f, lang, desc)
        return out

    def listing(self):
        k = self.kept()
        return "\n".join("%s (%s): %s" % (n, lang, d or "no description") for n, (_, lang, d) in k.items()) \
            or "[no saved scripts]"

    def snapshot(self):
        snap = {}
        for f in self.tools.walk(self.tools.root):
            try:
                st = f.stat()
            except OSError:
                continue
            snap[self.tools.rel(f)] = (st.st_mtime_ns, st.st_size)
            if len(snap) >= 5000:
                break
        return snap

    def run(self, code="", language="python", args="", name="", keep=False, description="", delete=False,
            reason=""):
        name = str(name or "").strip()
        if name and not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", name):
            raise ToolError("name may only contain letters, digits, - and _ (max 40)")
        kept = self.kept()
        if delete:
            if name not in kept:
                raise ToolError("no saved script '%s'" % name)
            path = kept[name][0]
            if not self.tools.confirm("delete saved script " + self.tools.rel(path), "(the file is removed)"):
                return "Declined by user."
            path.unlink()
            return "OK: deleted saved script %s" % name
        code = str(code or "")
        if not code.strip():                                    # run a saved script
            if name not in kept:
                raise ToolError("give code, or the name of a saved script (list_scripts)" if not name
                                else "no saved script '%s' (list_scripts)" % name)
            path, lang, _ = kept[name]
            code, state = path.read_text(encoding="utf-8", errors="replace"), "saved script"
            keep = False
        else:
            lang = self.lang_of(language)
            if not str(reason or "").strip():
                raise ToolError("give a short reason: why a script instead of doing it by hand (the user sees it)")
            if keep and not (name and str(description or "").strip()):
                raise ToolError("keep=true needs a name and a description of what the script is for")
            state = "will be saved as %s/%s%s" % (self.dirname, name, LANGS[lang]) if keep else "temporary"
            path = None
        argv_extra = split_cmd(str(args or "")) if args else []
        label = name or "task"
        self.phase("")
        why = " ".join(str(reason or "").split())[:300]
        title = "run script '%s' (%s, %s, timeout %ds, in %s)" % (label, lang, state, self.timeout, self.tools.root)
        if why:
            title += "\nwhy a script: " + why
        if not self.confirm(title, code.rstrip("\n")):
            self.inform("[script] declined - the model is told to do it another way")
            return "Declined by user. Don't retry the script: do the task with the other tools, or ask the user."
        tmp = None
        try:
            if keep:                                            # save first (approved), then run from there
                self.kept_dir.mkdir(parents=True, exist_ok=True)
                path = self.kept_dir / (name + LANGS[lang])
                body = HEADER + " ".join(str(description).split())[:200] + "\n" + code
                path.write_text(body if body.endswith("\n") else body + "\n", encoding="utf-8")
            elif path is None:
                tmp = Path(tempfile.mkdtemp(prefix="miniharness-"))
                path = tmp / (label + LANGS[lang])
                path.write_text(code if code.endswith("\n") else code + "\n", encoding="utf-8")
            self.last_path = path
            return self.execute(lang, path, argv_extra, label, keep, state == "saved script",
                                " ".join(str(description or "").split()))
        finally:
            if tmp:
                shutil.rmtree(str(tmp), ignore_errors=True)

    def execute(self, lang, path, extra, label, kept_now, was_saved, description=""):
        tools = self.tools
        guard = {p: p.read_bytes() for p in set(tools.protected) | {tools.root / CONFIG_NAME} if p.is_file()}
        before = self.snapshot()
        out_file = Path(tempfile.mkdtemp(prefix="miniharness-out-")) / "out.txt"
        kw = {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)} if os.name == "nt" \
            else {"start_new_session": True}
        t0, timed_out = time.time(), False
        self.phase("running script")
        try:
            with open(str(out_file), "wb") as fh:
                try:
                    p = subprocess.Popen(script_argv(lang, path) + extra, cwd=str(tools.root), stdin=subprocess.DEVNULL,
                                         stdout=fh, stderr=subprocess.STDOUT, env=clean_env(tools.root), **kw)
                except OSError as e:
                    raise ToolError("cannot start the script interpreter: %s" % (e.strerror or e))
                try:
                    p.wait(timeout=self.timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    kill_tree(p)
                    p.wait()
                except BaseException:                           # Ctrl+C: don't leave it running
                    kill_tree(p)
                    p.wait()
                    raise
            secs = time.time() - t0
            output = self.read_output(out_file)
        finally:
            self.phase("")
            shutil.rmtree(str(out_file.parent), ignore_errors=True)
        notes = []
        for p_, data in guard.items():                          # a script must not rewrite our own config
            try:
                if not p_.is_file() or p_.read_bytes() != data:
                    p_.write_bytes(data)
                    notes.append("WARNING: the script changed %s - restored it" % p_.name)
            except OSError:
                pass
        after = self.snapshot()
        changes = [(r, "new" if r not in before else "modified") for r in sorted(after) if before.get(r) != after[r]]
        changes += [(r, "deleted") for r in sorted(before) if r not in after]
        tools.changed.update(r for r, kind in changes if kind != "deleted")
        if changes:
            notes.append("Files changed by the script: " + ", ".join("%s (%s)" % c for c in changes[:20]) +
                         (" ..." if len(changes) > 20 else ""))
        if timed_out:
            head = "ERROR: script timed out after %d s and was stopped" % self.timeout
        elif p.returncode:
            head = "ERROR: script exited with code %d (%.1fs)" % (p.returncode, secs)
        else:
            head = "OK: script finished (exit 0, %.1fs)" % secs
        if kept_now:
            notes.append("Saved as %s - run it again with run_script name=%s" % (tools.rel(path), label))
            fate = "kept as %s because it looks like a recurring task: %s" % (tools.rel(path), description or "-")
        elif was_saved:
            fate = "saved script kept"
        else:
            notes.append("The temporary script was deleted.")
            fate = "temporary script deleted"
        outcome = "failed: " + head[len("ERROR: "):] if head.startswith("ERROR") else "finished in %.1fs" % secs
        self.inform("[script] %s; %s%s" % (outcome, fate, "; %d file(s) changed" % len(changes) if changes else ""))
        cap = tools.cap()
        if len(output) > cap:
            output = output[:cap * 6 // 10] + "\n...[%d chars cut]...\n" % (len(output) - cap) + output[-cap * 4 // 10:]
        return "\n".join([head] + ([output.rstrip()] if output.strip() else ["(no output)"]) + notes)

    @staticmethod
    def read_output(f, limit=200000):
        size = f.stat().st_size
        with open(str(f), "rb") as fh:
            if size <= 2 * limit:
                data = fh.read()
            else:
                head = fh.read(limit)
                fh.seek(size - limit)
                data = head + b"\n...[output cut]...\n" + fh.read()
        return data.decode("utf-8", "replace")


# --------------------------------------------------------- error feedback
def syntax_error(name, text):
    """Parse (never run) a file of a known type -> description of the first error, or None."""
    ext = Path(name).suffix.lower()
    try:
        if ext == ".py":
            compile(text, name, "exec")
        elif ext == ".json":
            json.loads(text)
        elif ext in (".ini", ".cfg"):
            configparser.ConfigParser(interpolation=None).read_string(text)
        elif ext == ".toml":
            import tomllib              # Python >= 3.11 only
            tomllib.loads(text)
        elif ext == ".xml":
            ET.fromstring(text)
    except SyntaxError as e:
        line = (e.text or "").strip()
        return "line %s: %s%s" % (e.lineno, e.msg, (" -> " + line[:100]) if line else "")
    except json.JSONDecodeError as e:
        return "line %d, column %d: %s" % (e.lineno, e.colno, e.msg)
    except ET.ParseError as e:
        return "line %d, column %d: %s" % (e.position + (str(e),))
    except configparser.Error as e:
        return str(e).replace("\n", " ")[:200]
    except ImportError:
        return None
    except ValueError as e:             # tomllib.TOMLDecodeError, compile() on NUL bytes, ...
        return str(e)[:200]
    return None


def run_check(command, cwd, timeout, cap):
    """Run the user's check command in the project folder -> (ok, output tail)."""
    try:
        p = subprocess.run(command, shell=True, cwd=str(cwd), stdin=subprocess.DEVNULL, capture_output=True,
                           text=True, errors="replace", timeout=timeout, **_quiet())
    except subprocess.TimeoutExpired:
        return False, "the check did not finish within %d s" % timeout
    except OSError as e:
        return False, "could not run the check: %s" % (e.strerror or e)
    out = (p.stdout + p.stderr).strip()
    if len(out) > cap:                  # errors and the summary come last
        out = "...[cut]\n" + out[-cap:]
    return p.returncode == 0, out or "(no output, exit code %d)" % p.returncode


# ------------------------------------------------------------------- agent
class ContextError(Exception):
    pass


def split_turns(msgs):
    """msgs -> turns -> units. A unit (assistant msg + its tool results, or a user msg)
    is never split; a turn starts at a real user message."""
    turns = []
    for m in msgs:
        cont = m["role"] == "tool" or m.get("_cont")
        if m["role"] == "user" and not cont:
            turns.append([[m]])
        elif cont and turns and turns[-1]:
            turns[-1][-1].append(m)
        else:
            if not turns:
                turns.append([])
            turns[-1].append([m])
    return turns


def flatten(turns):
    return [m for t in turns for u in t for m in u]


def render(msgs):
    out = []
    for m in msgs:
        c = (m.get("content") or "").strip()
        for t in m.get("tool_calls") or []:
            c += " [call %s %s]" % (t["function"]["name"], t["function"]["arguments"][:200])
        role = "tool result" if (m["role"] == "tool" or m.get("_cont")) else m["role"]
        out.append("%s: %s" % (role, c[:400]))
    return "\n".join(out)


def parse_text_calls(text):
    """Text protocol: `TOOL: {"name": ..., "arguments": {...}}` anywhere in the reply."""
    calls, dec, pos = [], json.JSONDecoder(), 0
    while True:
        i = text.find("TOOL:", pos)
        if i < 0:
            return calls
        j = text.find("{", i)
        try:
            if j < 0:
                raise ValueError
            obj, pos = dec.raw_decode(text, j)
        except ValueError:
            calls.append({"id": "", "name": "?", "args": None,
                          "error": "invalid or cut-off TOOL JSON. Use one line: "
                                   'TOOL: {"name": "...", "arguments": {...}}'})
            return calls
        if isinstance(obj, dict) and obj.get("name"):
            a = obj.get("arguments", obj.get("args", {}))
            calls.append({"id": "", "name": obj["name"], "args": a if isinstance(a, dict) else {}})


class ThinkFilter:
    """Splits a streamed reply into ("think", text) and ("text", text) pieces at <think> ... </think>,
    even when a tag is cut in two by the chunking. Collects the visible text in .visible.
    A </think> without an opening tag (the chat template already opened it) turns everything
    before it into thinking for the stored history; what was already streamed stays on screen."""

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.buf, self.inside, self.visible, self.seen = "", False, [], False

    def feed(self, piece):
        self.buf += piece
        out = []
        while True:
            tags = (self.CLOSE,) if self.inside else (self.OPEN, self.CLOSE)
            hits = [(self.buf.find(t), t) for t in tags if t in self.buf]
            if not hits:
                break
            i, tag = min(hits)
            kind = "think" if self.inside else "text"
            if tag == self.CLOSE and not self.inside:       # orphan close tag
                kind, self.visible = "think", []
            if i:
                out.append((kind, self.buf[:i]))
            self.buf = self.buf[i + len(tag):]
            self.inside = tag == self.OPEN
            self.seen = True
        # keep a possible beginning of a tag for the next chunk
        keep = max((n for t in tags for n in range(1, len(t)) if self.buf.endswith(t[:n])), default=0)
        emit, self.buf = self.buf[:len(self.buf) - keep], self.buf[len(self.buf) - keep:]
        if emit:
            out.append(("think" if self.inside else "text", emit))
        for kind, text in out:
            if kind == "text":
                self.visible.append(text)
        return out

    def flush(self):
        rest, self.buf = self.buf, ""
        if not rest:
            return []
        if not self.inside:
            self.visible.append(rest)
        return [("think" if self.inside else "text", rest)]

    def text(self, raw):
        """Reply text without thinking; unchanged when the model used no tags."""
        return "".join(self.visible).strip() if self.seen else raw


class Agent:
    def __init__(self, args, client, tools, n_ctx):
        self.a, self.client, self.tools = args, client, tools
        self.n_ctx = n_ctx
        self.native = args.protocol == "native"
        self.msgs, self.summary = [], ""
        self.ratio = 3.0            # chars per token, calibrated from server usage
        self.used = 0               # tokens of the last request (prompt + reply)
        self.base, self.base_exact = 0, False   # tokens the harness itself occupies (system prompt + tools)
        self.ctx_guess = False      # n_ctx is only a default guess -> ask the server after 1st reply
        self.work = {"edited": set(), "read": set(), "done": False}
        self.ticker = Ticker(live=False)
        self.perf = {"prompt_s": 0.0, "gen_s": 0.0, "tokens": 0}   # per turn: prompt wait, generation
        self.specs = TOOL_SPECS + (SCRIPT_SPECS if getattr(args, "scripts", "off") != "off" else [])
        self.tool_json = json.dumps(self.specs, separators=(",", ":")) if self.native else ""

    # -- sizes
    @property
    def reserve(self):
        return self.a.max_tokens or max(256, min(2048, self.n_ctx // 4))

    def budget(self):
        return self.n_ctx - self.reserve - 64

    def tool_cap(self):
        return max(400, int(self.n_ctx * self.ratio * 0.2))

    def system(self):
        s = ("You are a careful assistant that reads and edits text files in the user's project folder "
             "using tools. The context window is small (%d tokens), so:\n"
             "- Don't read more than needed: use list_files, search, and read_file with start_line.\n"
             "- Prefer edit_file with a short unique snippet over rewriting whole files.\n"
             "- Write long files in parts: write_file, then write_file with append=true.\n"
             "- Don't repeat file contents in your answer; reply briefly. "
             "Answer in the user's language.\n"
             "Paths are relative to the project folder." % self.n_ctx)
        if len(self.specs) > len(TOOL_SPECS):
            s += ("\n- run_script only for mechanical work that is the same for many files/lines and needs no "
                  "judgment (rename, convert, count, sort, bulk replace, extract). Not for 1-3 edits, not when "
                  "you must understand the content (rewrite, summarize, review), not when one tool call does it. "
                  "Always give a short reason (the user sees it). Scripts are deleted after the run; keep=true "
                  "only for recurring tasks; check list_scripts first.")
        if not self.native:
            s += ("\n\nTo use a tool, write one line: TOOL: {\"name\": \"<tool>\", \"arguments\": {...}}\n"
                  "Then stop and wait for the result. Tools:\n")
            for t in self.specs:
                f = t["function"]
                req = f["parameters"]["required"]
                args = ", ".join(k + ("" if k in req else "?") for k in f["parameters"]["properties"])
                s += "- %s(%s): %s\n" % (f["name"], args, f["description"])
        if self.summary:
            s += "\n\nNotes on the earlier conversation (older messages were dropped):\n" + self.summary
        return s

    def chars(self, msgs):
        n = len(self.system()) + len(self.tool_json)
        for m in msgs:
            n += len(m.get("content") or "") + 16
            if m.get("tool_calls"):
                n += len(json.dumps(m["tool_calls"]))
        return n

    def est(self):
        return int(self.chars(self.msgs) / self.ratio)

    # -- context fitting
    def elide_old(self):
        units = [u for t in split_turns(self.msgs) for u in t]
        for u in units[:-2]:
            for m in u:
                if (m["role"] == "tool" or m.get("_cont")) and len(m["content"]) > 160:
                    m["content"] = m["content"][:120] + " ...[old output elided]"
                for tc in m.get("tool_calls") or []:
                    try:
                        a = json.loads(tc["function"]["arguments"])
                        a = {k: (v[:100] + " ...[elided]" if isinstance(v, str) and len(v) > 200 else v)
                             for k, v in a.items()}
                        tc["function"]["arguments"] = json.dumps(a)
                    except (ValueError, AttributeError):
                        pass

    def fit(self):
        budget = self.budget()
        dropped = []
        if self.est() > budget:
            self.elide_old()
        while self.est() > budget:
            turns = split_turns(self.msgs)
            if len(turns) > 1:
                dropped += turns[0]
                self.msgs = flatten(turns[1:])
            elif len(turns[0]) > 2:        # user msg + >=2 units: drop the oldest unit after the user msg
                dropped.append(turns[0][1])
                self.msgs = flatten([[turns[0][0]]] + [turns[0][2:]])
            else:
                break
        if dropped:
            self.absorb(flatten(dropped))
        over = self.est() - budget
        if over > 0:                        # a single message is too big: cut it
            last = self.msgs[-1]
            cut = int(over * self.ratio) + 200
            if len(last.get("content") or "") > cut + 100:
                last["content"] = last["content"][:-cut] + "\n...[cut to fit the context window]"
            else:
                raise ContextError("input does not fit into the context window (%d tokens); "
                                   "raise it with /ctx or use smaller pieces" % self.n_ctx)

    def absorb(self, dropped):
        """Fold dropped messages into the rolling summary."""
        say(dim("[context full: %d old messages dropped%s]" %
                (len(dropped), " and summarized" if self.a.summarize else "")))
        if not self.a.summarize:
            return
        text = render([m for m in dropped if m["role"] != "system"])
        text = text[-int(self.n_ctx * self.ratio * 0.5):]
        prompt = ("Notes so far:\n%s\n\nNew events:\n%s\n\nRewrite the notes so they include the new events. "
                  "Max 150 words: user goal, files read/changed and how, open tasks, key facts. "
                  "Output only the notes." % (self.summary or "(none)", text))
        self.ticker.phase("summarizing old messages")
        try:
            res = self.client.chat(
                [{"role": "system", "content": "You compress conversation history into short notes."},
                 {"role": "user", "content": prompt}],
                None, min(400, max(128, self.n_ctx // 6)), 0.2)
            if res["content"].strip():
                self.summary = res["content"].strip()[:int(self.n_ctx * self.ratio * 0.15)]
        except LLMError as e:
            say(dim("[summary failed: %s]" % e))

    def clear(self):
        self.msgs, self.summary, self.used = [], "", self.base

    def measure_base(self):
        """Tokens the harness occupies before the conversation starts (system prompt, tool definitions,
        chat template). Asked from the server with a 1-token request; estimated if that fails."""
        probe = [{"role": "user", "content": "hi"}]
        chars = self.chars(probe)
        pt = None
        try:
            res = self.client.chat([{"role": "system", "content": self.system()}] + probe,
                                   self.specs if self.native else None, 1, 0.0)
            pt = res["prompt_tokens"]
        except LLMError:
            pass
        if pt:
            self.ratio = min(6.0, max(1.5, chars / pt))     # first real calibration of chars per token
            self.base, self.base_exact = pt, True
        else:
            self.base, self.base_exact = int(chars / self.ratio), False
        self.used = self.base
        return self.base

    def base_text(self):
        free = max(0, self.budget() - self.base)
        return "harness (system prompt + tools) uses %s%d/%d tokens (%d%%) · reply reserve %d · %d free" % (
            "" if self.base_exact else "~", self.base, self.n_ctx, 100 * self.base // max(1, self.n_ctx),
            self.reserve, free)

    def compact(self):
        old, self.msgs = self.msgs, []
        if old:
            self.absorb(old)
        else:
            say("nothing to compact")

    # -- model call
    def call(self):
        try:
            return self.call_once()
        finally:
            self.ticker.phase("")

    def call_once(self):
        for attempt in range(3):
            self.ticker.phase("waiting for model")
            self.fit()
            self.ticker.phase("waiting for model")      # fit() may have shown "summarizing"
            payload = [{"role": "system", "content": self.system()}] + \
                [{k: v for k, v in m.items() if not k.startswith("_")} for m in self.msgs]
            sent = self.chars(self.msgs)
            started = [False]
            t = {"start": time.time(), "first": None}
            self.ticker.call_started()
            filt = ThinkFilter()
            th = {"t0": None, "n": 0, "open": False}     # a thinking phase: start time, pieces, text on screen

            def on_chunk():
                if t["first"] is None:
                    t["first"] = time.time()
                self.ticker.chunk()

            def on_think(piece):
                if th["t0"] is None:
                    th["t0"] = time.time()
                th["n"] += 1
                if self.a.hide_thinking:
                    self.ticker.phase("thinking")
                else:
                    self.ticker.phase("generating")
                    started[0] = th["open"] = True
                    say(dim(piece), end="")

            def end_think():
                if th["t0"] is None:
                    return
                if self.a.hide_thinking:
                    say(dim("[thought for %s, ~%d tokens]" % (fmt_secs(time.time() - th["t0"]), th["n"])))
                elif th["open"]:
                    say()
                th["t0"], th["n"], th["open"] = None, 0, False

            def show_text(piece):
                end_think()
                self.ticker.phase("generating")
                started[0] = True
                say(piece, end="")

            def route(parts):
                for kind, piece in parts:
                    (on_think if kind == "think" else show_text)(piece)

            def on_text(piece):
                route(filt.feed(piece))

            try:
                res = self.client.chat(payload, self.specs if self.native else None, self.reserve,
                                       self.a.temperature, on_text, on_think, on_chunk)
                route(filt.flush())
                end_think()
                res["content"] = filt.text(res["content"])      # thinking never goes into the history
            except LLMError as e:
                if e.is_context and attempt < 2:
                    limit = re.search(r"maximum context length is (\d+)", str(e))     # vLLM names the limit
                    self.n_ctx = int(limit.group(1)) if limit and int(limit.group(1)) < self.n_ctx \
                        else int(self.n_ctx * 0.75)
                    say(dim("[server rejected the size, assuming context %d]" % self.n_ctx))
                    continue
                raise
            end = time.time()
            first = t["first"] or end
            self.perf["prompt_s"] += first - t["start"]
            self.perf["gen_s"] += end - first
            self.perf["tokens"] += res["completion_tokens"] or 0
            if started[0]:
                say()
            if self.ctx_guess:
                self.ctx_guess = False
                real, src = self.client.server_ctx()
                if real and real != self.n_ctx:
                    say(dim("[server context is %d tokens (%s), adjusting]" % (real, src)))
                    self.n_ctx = real
            pt = res["prompt_tokens"]
            if pt:
                self.ratio = min(6.0, max(1.5, 0.5 * self.ratio + 0.5 * sent / pt))
                self.used = pt + (res["completion_tokens"] or 0)
            else:
                self.used = self.est()
            return res

    def perf_text(self):
        p = self.perf
        out = ""
        if p["prompt_s"] >= 0.05:
            out += "prompt %s" % fmt_secs(p["prompt_s"])
        if p["tokens"] and p["gen_s"] > 0.05:
            out += (", " if out else "") + "%.1f tok/s" % (p["tokens"] / p["gen_s"])
        return out

    def execute(self, c):
        if c.get("error"):
            return "ERROR: " + c["error"]
        fn = self.tools.table.get(c["name"])
        if not fn:
            return "ERROR: unknown tool '%s'. Tools: %s" % (c["name"], ", ".join(self.tools.table))
        try:
            out = fn(**c["args"])
        except TypeError as e:
            # Small models often guess argument names from another tool dialect
            # (old_string/new_string instead of old/new) and then repeat the same call.
            # Naming the parameters in the error is what lets them correct themselves.
            return "ERROR: bad arguments for %s: %s. %s takes: %s" % (
                c["name"], e, c["name"], ", ".join(inspect.signature(fn).parameters))
        except ToolError as e:
            return "ERROR: %s" % e
        except OSError as e:
            return "ERROR: %s" % (e.strerror or e)
        cap = self.tool_cap()
        if len(out) > cap:
            out = out[:cap] + "\n...[output cut, %d chars]" % (len(out) - cap)
        return out

    MAX_ERROR_STREAK = 5
    BULK_EDITS, BULK_READS = 4, 8       # distinct files handled one by one before a script is suggested

    def bulk_hint(self, c, out):
        """The harness spots one-by-one work that a script could do and tells the model - and the user."""
        w = self.work
        if len(self.specs) <= len(TOOL_SPECS) or w["done"] or out.startswith(("ERROR", "Declined")):
            return ""
        path = (c.get("args") or {}).get("path")
        if c["name"] == "run_script":
            w["done"] = True
        elif c["name"] in ("edit_file", "write_file") and path:
            w["edited"].add(path)
        elif c["name"] == "read_file" and path:
            w["read"].add(path)
        if len(w["edited"]) < self.BULK_EDITS and len(w["read"]) < self.BULK_READS:
            return ""
        w["done"] = True
        n = max(len(w["edited"]), len(w["read"]))
        say(paint("36", "[hint] %d files handled one by one - suggested a script to the model" % n))
        return ("\n[Hint from the harness: you have handled %d files one by one. If the rest is mechanical "
                "(the same operation on many files), do it with run_script and give a reason; otherwise "
                "carry on.]" % n)

    def verify(self):
        """Check the files changed in this turn (syntax, optional command) -> report for the model,
        '' when everything is fine or nothing was changed."""
        changed = sorted(self.tools.changed)
        if not changed or not (self.a.syntax_check or self.a.check):
            return ""
        self.ticker.phase("checking changes")
        try:
            parts, bad = [], []
            if self.a.syntax_check:
                for rel in changed:
                    try:
                        err = syntax_error(rel, self.tools.load(self.tools.root / rel)[0])
                    except (ToolError, OSError):
                        continue
                    if err:
                        bad.append("- %s: %s" % (rel, err))
            if bad:
                parts.append("Syntax errors:\n" + "\n".join(bad))
            if self.a.check:
                ok, out = run_check(self.a.check, self.tools.root, self.a.check_timeout, self.tool_cap())
                if not ok:
                    parts.append("The check command `%s` failed:\n%s" % (self.a.check, out))
        finally:
            self.ticker.phase("")
        if not parts:
            say(dim("[check ok: %s]" % ", ".join(changed[:5]) + (" ..." if len(changed) > 5 else "")))
        return "\n\n".join(parts)

    def run_turn(self, text):
        self.perf = {"prompt_s": 0.0, "gen_s": 0.0, "tokens": 0}
        self.tools.changed.clear()
        self.work = {"edited": set(), "read": set(), "done": False}
        rounds, streak, last_fail = 0, 0, None
        self.msgs.append({"role": "user", "content": text})
        try:
            for _ in range(self.a.max_steps):
                res = self.call()
                calls = self.collect_calls(res)
                msg = {"role": "assistant", "content": res["content"]}
                if self.native and calls:
                    msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                          "function": {"name": c["name"], "arguments": c["raw"]}}
                                         for c in calls]
                self.msgs.append(msg)
                if not calls:
                    if res["finish"] == "length":
                        say(paint("33", "[reply cut off: max-tokens reached]"))
                    report = self.verify()
                    if not report:
                        return
                    say(paint("33", "[check] problems found:"))
                    say(dim("\n".join(report.split("\n")[:12])))
                    if rounds >= self.a.check_rounds:
                        say(paint("33", "[giving up after %d fix attempts - the problems above remain]" % rounds))
                        return
                    rounds += 1
                    say(paint("33", "[check] sending them back to the model (attempt %d/%d)" %
                              (rounds, self.a.check_rounds)))
                    self.msgs.append({"role": "user", "_cont": True, "content":
                                      "[automatic check after your changes, attempt %d/%d]\n%s\n\n"
                                      "Fix these problems, then answer briefly." %
                                      (rounds, self.a.check_rounds, report)})
                    continue
                for c in calls:
                    say(dim("→ " + _fmt_call(c)))
                    out = self.execute(c)
                    sig = (c["name"], c["raw"] if self.native else json.dumps(c["args"], sort_keys=True))
                    if out.startswith("ERROR"):
                        streak += 1
                        if sig == last_fail:
                            out += ("\n[This exact call already failed. Don't repeat it: change the arguments "
                                    "or the approach, or ask the user.]")
                        last_fail = sig
                    else:
                        streak, last_fail = 0, None
                    out += self.bulk_hint(c, out)
                    first = "  " + out.split("\n")[0][:100] + (" ..." if "\n" in out else "")
                    say(paint("31", first) if out.startswith("ERROR") else dim(first))
                    if self.native:
                        self.msgs.append({"role": "tool", "tool_call_id": c["id"], "content": out})
                    else:
                        self.msgs.append({"role": "user", "_cont": True,
                                          "content": "TOOL RESULT %s:\n%s" % (c["name"], out)})
                if streak >= self.MAX_ERROR_STREAK:
                    say(paint("33", "[stopped: %d tool errors in a row - rephrase the task or help the model "
                                    "with @file]" % streak))
                    return
            say(paint("33", "[step limit reached; continue with a new message]"))
        except KeyboardInterrupt:
            say(paint("33", "\n[interrupted]"))
            if self.msgs[-1]["role"] != "assistant":
                self.msgs.append({"role": "assistant", "content": "(interrupted)"})
        except (LLMError, ContextError) as e:
            say(paint("31", "error: %s" % e))
            low = str(e).lower()
            if "tool" in low and ("support" in low or "tool-choice" in low or "tool-call-parser" in low):
                say(paint("33", "the server can't do tool calls (vLLM: --enable-auto-tool-choice "
                                "--tool-call-parser ...); fix that or use --protocol text"))
            if self.msgs and self.msgs[-1]["role"] == "user" and not self.msgs[-1].get("_cont"):
                self.msgs.pop()  # let the user retry without a dangling message

    def collect_calls(self, res):
        if not self.native:
            return [dict(c, raw="") for c in parse_text_calls(res["content"])]
        calls = []
        for i, c in enumerate(res["calls"]):
            c = dict(c, id=c["id"] or "call_%d" % len(self.msgs) + "_%d" % i, raw=c["args"] or "{}")
            try:
                c["args"] = json.loads(c["raw"])
                if not isinstance(c["args"], dict):
                    raise ValueError
            except ValueError:
                c["args"] = None
                c["error"] = ("arguments are not valid JSON%s. Use smaller pieces "
                              "(edit_file with a short snippet, or write_file with append=true)." %
                              (" (your reply hit the token limit)" if res["finish"] == "length" else ""))
                c["raw"] = "{}"
            calls.append(c)
        return calls


def _fmt_call(c):
    a = c.get("args") or {}
    return "%s(%s)" % (c["name"], ", ".join(
        "%s=%s" % (k, json.dumps(v, ensure_ascii=False)[:40]) for k, v in a.items()))


# ------------------------------------------------- config file + server
CONFIG_NAME = "miniharness.ini"
HARNESS_KEYS = {"dir", "url", "model", "api_key", "ctx", "max_tokens", "protocol",
                "temperature", "max_steps", "summarize", "auto_approve", "footer", "banner",
                "syntax_check", "check", "check_rounds", "check_timeout", "hide_thinking", "scripts", "script_timeout", "scripts_dir"}
SERVER_KEYS = {"start", "type", "command", "model", "hf_repo", "host", "port", "args",
               "timeout", "log", "gpu_layers", "threads", "tool_parser"}

TEMPLATE = """\
# miniharness configuration. Lines starting with # or ; are comments
# (no comments after a value). Relative paths are relative to this file.
# Precedence: command line > environment (MINIHARNESS_*) > this file.

[harness]
# Folder the model may read and edit.
dir = .
# API base URL. Leave empty to derive it from [server].
url =
# Model name (required by Ollama; empty = first model the server lists).
model =
api_key =
# Context window in tokens. Also given to the server that miniharness starts.
ctx = 8192
# Tokens reserved for one reply (empty = ctx/4, 256..2048).
max_tokens =
# native = OpenAI tool calls, text = plain-text tool protocol (for models/servers without tool support).
protocol = native
temperature = 0.2
max_steps = 20
# Summarize dropped messages instead of just forgetting them.
summarize = true
# Apply file changes without asking.
auto_approve = false
# Don't print the model's thinking (reasoning); show only "[thought for 8.2s, ~400 tokens]". /think toggles it.
hide_thinking = false
# Scripts: the model may write a script for mechanical work, run it and delete it again (kept in scripts_dir
# if it marks the task as recurring). off = disabled (also saves context), ask = you approve every run after seeing
# the code, auto = run without asking. Scripts are NOT sandboxed: they can do whatever your user account can do.
scripts = ask
script_timeout = 60
scripts_dir = scripts
# Self-correction: after the model changed files they are checked and any errors are sent back to it.
# syntax_check parses .py .json .ini .cfg .toml .xml files (nothing is executed).
syntax_check = true
# Optional command run in the project folder after changes, e.g. python -m pytest -q (runs through the shell).
# If it fails, its output goes back to the model. Empty = off.
check =
# How many times the model may try to fix reported problems per message, and the command's time limit (s).
check_rounds = 3
check_timeout = 60
# Clear the screen and show the ASCII-art logo at start.
banner = true
# Status bar on the last terminal line with live time, speed, context and CPU/GPU load.
footer = true

[server]
# true: miniharness starts the server if nothing listens on host:port and stops it on exit.
start = true
# llama.cpp | ollama | vllm | custom
type = llama.cpp
# Executable (empty = llama-server / ollama from PATH). For "custom" the full command line;
# {host}, {port} and {ctx} are replaced.
command =
# llama.cpp: path to the .gguf file ... or a Hugging Face repo (downloaded on first start).
# vllm: Hugging Face model id or local folder, e.g. Qwen/Qwen2.5-7B-Instruct. ollama: model name.
model = /path/to/model.gguf
hf_repo =
host = 127.0.0.1
port = 8080
# llama.cpp only. gpu_layers: empty = llama.cpp decides, all = everything on the GPU,
# 0 = CPU only, N = N layers on the GPU (the rest runs on the CPU). threads: CPU threads (empty = auto).
gpu_layers =
threads =
# Extra arguments, e.g. --flash-attn on
args =
# vllm only: --tool-call-parser for native tool calls (hermes = Qwen2.5/3 and Hermes; llama3_json,
# mistral, ... see the vLLM docs). Ignored with protocol = text.
tool_parser = hermes
# Seconds to wait until the server answers (loading big models takes a while; vllm default 600).
timeout = 180
log = miniharness-server.log
"""


def _bool(v):
    if str(v).strip().lower() in ("1", "true", "yes", "on", "ja"):
        return True
    if str(v).strip().lower() in ("0", "false", "no", "off", "nein"):
        return False
    raise ValueError(v)


def split_cmd(text):
    """Split a command line; keeps Windows backslashes intact."""
    parts = shlex.split(text, posix=os.name != "nt")
    return [p[1:-1] if len(p) > 1 and p[0] == p[-1] and p[0] in "\"'" else p for p in parts]


class Config:
    """Settings from miniharness.ini ([harness] and [server])."""

    def __init__(self, path=None):
        self.path = path
        self.base = path.parent if path else Path.cwd()
        self.h, self.s = {}, {}
        if not path:
            return
        cp = configparser.ConfigParser(interpolation=None, inline_comment_prefixes=None)
        try:
            cp.read(str(path), encoding="utf-8-sig")
        except configparser.Error as e:
            sys.exit("config error in %s: %s" % (path, e))
        for sect, store, known in (("harness", self.h, HARNESS_KEYS), ("server", self.s, SERVER_KEYS)):
            for k, v in (cp.items(sect) if cp.has_section(sect) else []):
                if k not in known:
                    say(paint("33", "warning: unknown key '%s' in [%s] of %s" % (k, sect, path)))
                if v.strip():
                    store[k] = v.strip()
        if "dir" in self.h:
            self.h["dir"] = str(self.rel(self.h["dir"]))
        cmd = self.s.get("command")
        if cmd and self.s.get("type", "llama.cpp") != "custom" and ("/" in cmd or "\\" in cmd):
            self.s["command"] = str(self.rel(cmd))
        if "log" in self.s:
            self.s["log"] = str(self.rel(self.s["log"]))
        m = self.s.get("model")
        if m and self.rel(m).exists():      # a file path; otherwise e.g. an Ollama model name
            self.s["model"] = str(self.rel(m))

    def rel(self, p):
        p = Path(p).expanduser()
        return p if p.is_absolute() else (self.base / p)

    @staticmethod
    def find(explicit=None):
        if explicit or os.environ.get("MINIHARNESS_CONFIG"):
            path = Path(explicit or os.environ["MINIHARNESS_CONFIG"]).expanduser()
            if not path.is_file():
                sys.exit("config file not found: %s" % path)
            return Config(path.resolve())
        for d in (Path.cwd(), Path(__file__).resolve().parent):
            if (d / CONFIG_NAME).is_file():
                return Config((d / CONFIG_NAME).resolve())
        return Config(None)


def server_settings(conf, url, ctx, protocol):
    """Resolved [server] settings, or None when miniharness should not start a server."""
    s = conf.s
    try:
        if not _bool(s.get("start", "false")):
            return None
    except ValueError:
        sys.exit("[server] start must be true or false")
    kind = s.get("type", "llama.cpp").lower().replace("llamacpp", "llama.cpp")
    if kind not in ("llama.cpp", "ollama", "vllm", "custom"):
        sys.exit("[server] type must be llama.cpp, ollama, vllm or custom")
    u = urllib.parse.urlparse(url) if url else None
    port = _int(s.get("port"), 0) or (u and u.port) or {"ollama": 11434, "vllm": 8000}.get(kind, 8080)
    host = s.get("host", "127.0.0.1")
    return {"type": kind, "command": s.get("command", ""), "model": s.get("model", ""),
            "hf_repo": s.get("hf_repo", ""), "host": host, "port": port,
            "connect_host": "127.0.0.1" if host in ("0.0.0.0", "::", "") else host,
            "gpu_layers": s.get("gpu_layers", "").lower(), "threads": s.get("threads", ""),
            "args": split_cmd(s.get("args", "")), "tool_parser": s.get("tool_parser", "hermes"),
            "timeout": _int(s.get("timeout"), 600 if kind == "vllm" else 180),
            "log": s.get("log") or str(conf.base / "miniharness-server.log"),
            "ctx": ctx, "protocol": protocol}


def exe_argv(command, default):
    """`command` is a program path (may contain spaces) or a command line like 'wsl vllm'."""
    if not command:
        return [default]
    return [command] if Path(command).is_file() else split_cmd(command)


def server_command(c):
    """-> (argv, extra environment) for the configured server."""
    kind, extra = c["type"], c["args"]
    if kind == "ollama":
        env = {"OLLAMA_HOST": "%s:%d" % (c["host"], c["port"]), "OLLAMA_CONTEXT_LENGTH": str(c["ctx"])}
        return exe_argv(c["command"], "ollama") + ["serve"] + extra, env
    if kind == "vllm":
        if not c["model"]:
            sys.exit("[server] set model (Hugging Face id or folder) for vllm")
        argv = exe_argv(c["command"], "vllm") + ["serve", c["model"], "--host", c["host"],
                                                  "--port", str(c["port"]), "--max-model-len", str(c["ctx"])]
        if c["protocol"] == "native" and "--enable-auto-tool-choice" not in extra:
            argv += ["--enable-auto-tool-choice"]
            if "--tool-call-parser" not in extra:
                argv += ["--tool-call-parser", c["tool_parser"]]
        return argv + extra, {}
    if kind == "custom":
        if not c["command"]:
            sys.exit("[server] type = custom needs command")
        cmd = c["command"]
        for k in ("host", "port", "ctx"):
            cmd = cmd.replace("{%s}" % k, str(c[k]))
        return split_cmd(cmd) + extra, {}
    argv = exe_argv(c["command"], "llama-server")
    if c["hf_repo"]:
        argv += ["-hf", c["hf_repo"]]
    elif c["model"]:
        argv += ["-m", c["model"]]
    else:
        sys.exit("[server] set model (path to a .gguf file) or hf_repo")
    argv += ["-c", str(c["ctx"]), "--host", c["host"], "--port", str(c["port"])]
    if c["protocol"] == "native" and "--jinja" not in extra:
        argv.append("--jinja")
    if not {"-np", "--parallel"} & set(extra):
        argv += ["-np", "1"]            # one slot: the whole -c belongs to us
    gl = c["gpu_layers"]
    if gl and not {"-ngl", "--gpu-layers", "--n-gpu-layers"} & set(extra):
        if gl != "all" and not gl.isdigit():
            sys.exit("[server] gpu_layers must be empty, all or a number")
        argv += ["-ngl", "999" if gl == "all" else gl]
    if c["threads"] and not {"-t", "--threads"} & set(extra):
        if not c["threads"].isdigit():
            sys.exit("[server] threads must be a number")
        argv += ["-t", c["threads"]]
    return argv + extra, {}


class ServerProc:
    """Starts the configured server (unless one already listens) and stops it on exit."""

    def __init__(self, c):
        self.c, self.proc, self.log = c, None, None

    def listening(self):
        try:
            socket.create_connection((self.c["connect_host"], self.c["port"]), timeout=1).close()
            return True
        except OSError:
            return False

    def tail(self, n=15):
        try:
            self.log.flush()
            with open(self.c["log"], encoding="utf-8", errors="replace") as f:
                return "".join(f.readlines()[-n:])
        except (OSError, ValueError, AttributeError):
            return ""

    def ensure(self, client):
        c = self.c
        if self.listening():
            say(dim("server already running on port %d, using it (its own settings apply)" % c["port"]))
            return
        argv, extra_env = server_command(c)
        say(dim("starting server: " + " ".join(argv)))
        kw = {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)} if os.name == "nt" \
            else {"start_new_session": True}   # own group: Ctrl+C in our terminal must not hit it
        try:
            self.log = open(c["log"], "w", encoding="utf-8")
            self.proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=self.log,
                                         stderr=subprocess.STDOUT, env=dict(os.environ, **extra_env), **kw)
        except OSError as e:
            sys.exit("cannot start '%s': %s\nSet [server] command to the full path of the executable."
                     % (argv[0], e.strerror or e))
        atexit.register(self.stop)
        deadline = time.time() + c["timeout"]
        while time.time() < deadline:
            if self.proc.poll() is not None:
                sys.exit("server exited with code %s. Last log lines (%s):\n%s" %
                         (self.proc.returncode, c["log"], self.tail()))
            if client._json(client.base + "/models") is not None:
                say(dim("server ready (log: %s)" % c["log"]))
                info = offload_info(self.tail(400))
                if info:
                    say(dim("  " + info))
                    if re.search(r"offloaded 0/", info) and c["gpu_layers"] != "0" and gpu_info():
                        say(paint("33", "warning: a GPU exists but the model runs on the CPU. "
                                        "Is this llama.cpp build CPU-only? (CUDA/Vulkan build needed)"))
                return
            time.sleep(0.5)
        self.stop()
        sys.exit("server did not answer within %ds (log: %s)\n%s" % (c["timeout"], c["log"], self.tail()))

    def stop(self):
        p, self.proc = self.proc, None
        if p is None or p.poll() is not None:
            return
        try:
            if os.name == "nt":     # also kills child processes (e.g. Ollama runners)
                subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                os.killpg(p.pid, signal.SIGTERM)
            p.wait(timeout=15)
        except (OSError, subprocess.TimeoutExpired):
            p.kill()
        if self.log:
            self.log.close()


# ---------------------------------------------------------------- hardware
def _quiet():
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}


def parse_nvidia(text):
    """nvidia-smi csv (name, mem.used, mem.total, util) -> list of dicts."""
    gpus = []
    for line in text.strip().splitlines():
        f = [x.strip() for x in line.split(",")]
        try:
            gpus.append({"name": f[0], "used": float(f[1]), "total": float(f[2]),
                         "util": float(f[3]) if f[3].replace(".", "").isdigit() else None})
        except (IndexError, ValueError):
            continue
    return gpus


def gpu_info():
    """NVIDIA GPUs via nvidia-smi; [] when there is none (AMD/Intel/Apple: no live numbers)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True,
                             timeout=5, **_quiet()).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_nvidia(out)


def cpu_name():
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for ln in f:
                if ln.lower().startswith("model name"):
                    return ln.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True, timeout=3).stdout.strip() or platform.processor()
        except (OSError, subprocess.SubprocessError):
            pass
    return platform.processor() or platform.machine()


def apple_silicon():
    return sys.platform == "darwin" and platform.machine() == "arm64"


def cpu_sample():
    """(idle, total) system-wide CPU time counters, or None if the OS gives none (stdlib only)."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            if not ctypes.windll.kernel32.GetSystemTimes(
                    ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)):
                return None

            def t(f):
                return (f.dwHighDateTime << 32) | f.dwLowDateTime
            return t(idle), t(kern) + t(user)       # kernel time includes idle time
        with open("/proc/stat", encoding="utf-8") as f:
            v = [int(x) for x in f.readline().split()[1:9]]
        return v[3] + v[4], sum(v)                  # idle + iowait
    except (OSError, ValueError, IndexError, ImportError, AttributeError):
        return None


def offload_info(log_text):
    """What llama-server reported about GPU use in its log."""
    m = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", log_text)
    dev = re.findall(r"using device (\S+) \(([^)]*)\)", log_text)
    parts = []
    if m:
        parts.append("offloaded %s/%s layers to GPU" % m[-1])
    if dev:
        parts.append("device: " + ", ".join("%s (%s)" % d for d in dev[:2]))
    return " · ".join(parts)


class HwMonitor:
    """Samples CPU/GPU load while a request runs (system-wide, so it includes the server)."""

    def __init__(self):
        self.gpus = gpu_info()
        self.ok = bool(self.gpus) or cpu_sample() is not None
        self.stopper, self.thread = threading.Event(), None
        self.running, self.lc, self.lt, self.lcpu = False, None, 0.0, None

    def live(self):
        """Current load for the status bar (CPU refreshed about once a second)."""
        if not self.running:
            return ""
        now = time.time()
        if now - self.lt >= 1.0:
            c = cpu_sample()
            if self.lc and c and c[1] > self.lc[1]:
                self.lcpu = 100.0 * (1 - (c[0] - self.lc[0]) / (c[1] - self.lc[1]))
            self.lc, self.lt = c, now
        out = ["CPU %.0f%%" % self.lcpu] if self.lcpu is not None else []
        if self.util:
            out.append("GPU %.0f%% VRAM %.1f/%.1fG" % (self.util[-1], self.used / 1024, self.total / 1024))
        return " ".join(out)

    def start(self):
        self.running, self.lc, self.lt, self.lcpu = True, cpu_sample(), time.time(), None
        self.cpu0, self.util, self.used, self.total = cpu_sample(), [], 0.0, 0.0
        self.stopper.clear()
        if self.gpus:
            self.thread = threading.Thread(target=self.loop, daemon=True)
            self.thread.start()

    def loop(self):
        while True:
            g = gpu_info()
            if g:
                utils = [x["util"] for x in g if x["util"] is not None]
                if utils:
                    self.util.append(max(utils))
                self.used, self.total = sum(x["used"] for x in g), sum(x["total"] for x in g)
            if self.stopper.wait(1.0):
                return

    def stop(self):
        """-> short text like 'CPU 63% · GPU 91% (peak), VRAM 5.2/12.0 GB' (empty if unknown)."""
        self.running = False
        if self.thread:
            self.stopper.set()
            self.thread.join(timeout=6)
            self.thread = None
        out = []
        c1 = cpu_sample()
        if self.cpu0 and c1 and c1[1] > self.cpu0[1]:
            out.append("CPU %.0f%%" % (100.0 * (1 - (c1[0] - self.cpu0[0]) / (c1[1] - self.cpu0[1]))))
        elif hasattr(os, "getloadavg"):
            out.append("load %.1f/%d cores" % (os.getloadavg()[0], os.cpu_count() or 1))
        if self.util:
            out.append("GPU %.0f%% peak, VRAM %.1f/%.1f GB" %
                       (max(self.util), self.used / 1024, self.total / 1024))
        return " · ".join(out)

    def describe(self):
        lines = ["CPU: %s, %d threads" % (cpu_name() or "?", os.cpu_count() or 0)]
        for g in gpu_info():
            lines.append("GPU: %s, VRAM %.1f/%.1f GB used, %s%% load" %
                         (g["name"], g["used"] / 1024, g["total"] / 1024,
                          "%.0f" % g["util"] if g["util"] is not None else "?"))
        if apple_silicon():
            lines.append("GPU: Apple Silicon (Metal, shared memory)")
        if len(lines) == 1:
            lines.append("GPU: none detected (live numbers only for NVIDIA via nvidia-smi)")
        return lines


# ------------------------------------------------------- file mentions (@)
MENTION = re.compile(r'(?<!\S)@(?:"([^"]*)"|(\S*))')


def project_files(tools, limit=2000):
    """Relative paths of the (non-binary) files in the project folder."""
    out = []
    for f in tools.walk(tools.root):
        if f.suffix.lower() not in BINARY_EXT:
            out.append(tools.rel(f))
            if len(out) >= limit:
                break
    return out


def find_files(files, query):
    q = query.lower().replace("\\", "/")

    def rank(f):
        fl = f.lower()
        base = fl.rsplit("/", 1)[-1]
        for r, hit in enumerate((fl == q, base.startswith(q), fl.startswith(q), q in base, q in fl)):
            if hit:
                return r
        return None
    ranked = sorted((r, len(f), f) for f in files for r in [rank(f)] if r is not None)
    return [f for _, _, f in ranked]


def pick_files(tools, files, query, ask, limit=20):
    """Let the user choose files by number; typing text narrows the list. [] = cancelled."""
    while True:
        hits = find_files(files, query)
        if not hits:
            say(dim("no file matches '%s'" % query))
            return []
        if len(hits) == 1 and query:
            say(dim("@%s -> %s" % (query, hits[0])))
            return hits
        say(paint("36", "files%s:" % (" matching '%s'" % query if query else "")))
        for i, f in enumerate(hits[:limit], 1):
            say("  %2d) %s %s" % (i, f, dim("(%s)" % _size(tools.root / f))))
        if len(hits) > limit:
            say(dim("  ... %d more - type text to narrow down" % (len(hits) - limit)))
        try:
            ans = ask("number(s) to attach, text to filter, Enter = cancel: ").strip()
        except EOFError:
            return []
        if not ans:
            return []
        if re.fullmatch(r"[\d\s,]+", ans):
            nums = [int(n) for n in re.findall(r"\d+", ans)]
            return list(dict.fromkeys(hits[n - 1] for n in nums if 1 <= n <= min(limit, len(hits))))
        query = ans


def expand_mentions(text, tools, files, ask):
    """Replace @tokens by file paths; -> (new text, [relative paths to attach]).
    ask=None: only exact paths are resolved (no questions)."""
    rels = []

    def quote(p):
        return '"%s"' % p if " " in p else p

    def repl(m):
        tok = (m.group(1) if m.group(1) is not None else m.group(2)).replace("\\", "/")
        if tok:
            try:
                full = tools.resolve(tok)
            except ToolError:
                return m.group(0)
            if full.exists():
                r = tools.rel(full)
                rels.append(r)
                return quote(r)
        if ask is None:
            return m.group(0)
        picked = pick_files(tools, files, tok, ask)
        rels.extend(picked)
        return " ".join(quote(p) for p in picked) or m.group(0)
    return MENTION.sub(repl, text), list(dict.fromkeys(rels))


def attach_text(tools, rels, total_chars):
    """Contents of the chosen files/folders for the message, size-limited for the context window."""
    per = max(300, total_chars // max(1, len(rels)))
    parts = ["\n\n[Files attached by the user]"]
    for r in rels:
        try:
            body = tools.list_files(r) if tools.resolve(r).is_dir() else tools.read_text(r, 1, None, per)
        except (ToolError, OSError) as e:
            body = "ERROR: %s" % (getattr(e, "strerror", None) or e)
        parts.append("### %s\n%s" % (r, body))
    return "\n".join(parts)


def setup_completion(get_files):
    """Tab completion for @paths where a readline module exists (Linux/macOS)."""
    if readline is None:
        return

    def complete(text, state):
        if not text.startswith("@"):
            return None
        opts = ["@" + f for f in find_files(get_files(), text[1:]) if " " not in f]
        return opts[state] if state < len(opts) else None
    try:
        readline.set_completer_delims(" \t\n")
        readline.set_completer(complete)
        readline.parse_and_bind("bind ^I rl_complete" if "libedit" in (readline.__doc__ or "")
                                else "tab: complete")
    except (OSError, ValueError):
        pass


# ------------------------------------------------------------------ banner
LOGO = r"""
 __  __ _       _ _   _
|  \/  (_)_ __ (_) | | | __ _ _ __ _ __   ___  ___ ___
| |\/| | | '_ \| | |_| |/ _` | '__| '_ \ / _ \/ __/ __|
| |  | | | | | | |  _  | (_| | |  | | | |  __/\__ \__ \
|_|  |_|_|_| |_|_|_| |_|\__,_|_|  |_| |_|\___||___/___/
""".strip("\n")
TAGLINE = "for local LLM"


def banner_text(cols, color=False):
    """The start screen header: ASCII-art logo + tagline (plain one-liner on narrow terminals)."""
    width = max(len(ln) for ln in LOGO.split("\n"))
    if cols < width + 1:
        lines = ["MiniHarness - " + TAGLINE]
    else:
        lines = LOGO.split("\n") + [TAGLINE.rjust(width)]
    text = "\n".join(lines)
    return (("\033[1;36m%s\033[0m" % text) if color else text) + "\n"


def show_banner():
    """Clear the terminal (not the scrollback) and print the logo. Terminals only."""
    if not sys.stdout.isatty():
        return
    if os.name == "nt":
        os.system("")                   # enable VT sequences in the Windows console
    cols = shutil.get_terminal_size()[0]
    _w("\033[2J\033[H" + banner_text(cols, Term.color) + "\n")


# ----------------------------------------------------------- --init wizard
ENVIRONMENTS = [
    ("llama.cpp", "llama.cpp (llama-server with a .gguf model file)"),
    ("ollama", "Ollama"),
    ("vllm", "vLLM"),
    ("other", "A server that already runs (LM Studio, another machine, ...)"),
]


SHORT = {"llama.cpp": "llama.cpp", "ollama": "Ollama", "vllm": "vLLM", "other": "an already running server"}


def render_template(overrides, header=""):
    """TEMPLATE with some values filled in: overrides = {(section, key): value}."""
    out, section = [], ""
    for ln in TEMPLATE.split("\n"):
        m = re.match(r"\[(\w+)\]", ln)
        if m:
            section = m.group(1)
        kv = re.match(r"(\w+) =", ln)
        if kv and (section, kv.group(1)) in overrides:
            ln = ("%s = %s" % (kv.group(1), overrides[(section, kv.group(1))])).rstrip()
        out.append(ln)
    return (header + "\n" if header else "") + "\n".join(out)


def find_gguf(dirs=None):
    """First .gguf file in the usual places (current folder, ./models, ~/models, llama.cpp's cache)."""
    home = Path.home()
    for d in dirs or [Path.cwd(), Path.cwd() / "models", Path(__file__).resolve().parent / "models",
                      home / "models", home / ".cache" / "llama.cpp", home / "Downloads"]:
        try:
            hits = sorted(Path(d).glob("*.gguf"))
        except OSError:
            continue
        if hits:
            return str(hits[0])
    return ""


def ollama_models(base="http://127.0.0.1:11434"):
    """Names of the installed Ollama models (running server first, `ollama list` as fallback)."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(base + "/api/tags", timeout=1.5) as r:
            return [m["name"] for m in json.loads(r.read().decode("utf-8")).get("models", []) if m.get("name")]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    exe = shutil.which("ollama")
    if exe:
        try:
            out = subprocess.run([exe, "list"], capture_output=True, text=True, timeout=5, **_quiet()).stdout
            return [ln.split()[0] for ln in out.splitlines()[1:] if ln.strip()]
        except (OSError, subprocess.SubprocessError):
            pass
    return []


def choose_environment(choice, ask):
    """choice: name given on the command line ('' = ask). -> key from ENVIRONMENTS."""
    keys = [k for k, _ in ENVIRONMENTS]
    aliases = {"llama": "llama.cpp", "llamacpp": "llama.cpp", "llama-server": "llama.cpp", "lmstudio": "other",
               "server": "other", "existing": "other", "lm studio": "other"}
    while True:
        if not choice and ask:
            say("Which environment do you want to use?")
            for i, (_, label) in enumerate(ENVIRONMENTS, 1):
                say("  %d) %s" % (i, label))
            try:
                choice = ask("number or name [1]: ").strip().lower() or "1"
            except EOFError:
                choice = "1"
        choice = (choice or "1").strip().lower()
        if choice.isdigit() and 1 <= int(choice) <= len(keys):
            return keys[int(choice) - 1]
        choice = aliases.get(choice, choice)
        if choice in keys:
            return choice
        if not ask:
            sys.exit("unknown environment '%s' (use one of: %s)" % (choice, ", ".join(keys)))
        say("please enter 1-%d or a name" % len(keys))
        choice = ""


def build_config(env, ask=None, url=""):
    """-> (config text, notes) for the chosen environment, fields pre-filled so they only need tweaking."""
    notes, ov = [], {}
    ov[("harness", "ctx")] = "8192"
    if env == "llama.cpp":
        gguf = find_gguf()
        ov.update({("server", "start"): "true", ("server", "type"): "llama.cpp", ("server", "port"): "8080",
                   ("server", "model"): gguf or "/path/to/model.gguf"})
        notes.append("model: " + (gguf + " (found)" if gguf else "no .gguf found - set [server] model (or hf_repo)"))
        if not shutil.which("llama-server"):
            notes.append("llama-server is not in PATH - install llama.cpp or set [server] command")
    elif env == "ollama":
        models = ollama_models()
        ov.update({("server", "start"): "true", ("server", "type"): "ollama", ("server", "port"): "11434",
                   ("server", "model"): models[0] if models else "qwen2.5-coder:7b"})
        notes.append("model: " + (models[0] + " (installed)" + (", %d more" % (len(models) - 1) if len(models) > 1 else "")
                                  if models else "none installed yet - run: ollama pull qwen2.5-coder:7b"))
        notes.append("if Ollama is already running its own context setting applies "
                     "(set OLLAMA_CONTEXT_LENGTH there)")
        if not shutil.which("ollama") and not models:
            notes.append("Ollama was not found - install it from ollama.com")
    elif env == "vllm":
        ov.update({("server", "start"): "true", ("server", "type"): "vllm", ("server", "port"): "8000",
                   ("server", "model"): "Qwen/Qwen2.5-7B-Instruct", ("server", "timeout"): "600"})
        notes.append("model: Qwen/Qwen2.5-7B-Instruct (Hugging Face id, downloaded by vLLM) - change as needed")
        notes.append("tool_parser = hermes fits Qwen2.5/3; other models need another parser")
        if not shutil.which("vllm"):
            notes.append("vllm is not in PATH - install it, or set [server] command (e.g. wsl vllm)")
    else:
        default = "http://127.0.0.1:1234/v1"
        if not url and ask:
            try:
                url = ask("server URL [%s]: " % default).strip()
            except EOFError:
                url = ""
        url = url or default
        ov.update({("server", "start"): "false", ("harness", "url"): url, ("harness", "ctx"): "",
                   ("server", "model"): "", ("server", "port"): ""})
        notes.append("url: %s - context size is read from the server (set [harness] ctx to override)" % url)
    header = "# Created by `miniharness --init` for: %s\n#" % SHORT[env]
    return render_template(ov, header), notes


# --------------------------------------------------------------------- cli
HELP = """\
/ctx [n]    show / set context window (tokens)
/compact    summarize the conversation to free context
/clear      forget the conversation
/auto       toggle auto-approve of file changes
/think      hide / show the model's thinking
/scripts    list the scripts the model saved (/scripts rm NAME deletes one)
/hw         show CPU / GPU information and current load  (live values are in the status bar)
/files [x]  list the files in the folder, pick some to attach to your next message
@name       in a message: attach that file (@ alone or @part opens a picker, Tab completes)
/help       this help
/quit       exit  (Ctrl+C aborts a running reply)
End a line with \\ for multi-line input."""


def read_input():
    lines = []
    while True:
        line = input("› " if not lines else "… ")
        if line.endswith("\\"):
            lines.append(line[:-1])
            continue
        lines.append(line)
        return "\n".join(lines).strip()


def parse_args(argv=None):
    env = os.environ.get
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    conf = Config.find(pre.parse_known_args(argv)[0].config)

    def d(envname, key, builtin, conv=str):
        for v in (env(envname) if envname else None, conf.h.get(key)):
            if v not in (None, ""):
                try:
                    return conv(v)
                except ValueError:
                    sys.exit("bad value for '%s': %s" % (key, v))
        return builtin

    ap = argparse.ArgumentParser(
        prog="miniharness",
        description="Small agent harness for local LLMs (llama.cpp, Ollama, OpenAI-compatible APIs).")
    ap.add_argument("--config", help="config file (default: %s in the current folder or next to the script)"
                    % CONFIG_NAME)
    ap.add_argument("--init", nargs="?", const="", metavar="ENV",
                    help="write a pre-filled %s here and exit; ENV = llama.cpp | ollama | vllm | other "
                         "(asked if omitted)" % CONFIG_NAME)
    ap.add_argument("--no-server", action="store_true", help="don't start the server from the config")
    ap.add_argument("-d", "--dir", default=d(None, "dir", "."), help="project folder the model may read/edit (default: .)")
    ap.add_argument("-u", "--url", default=d("MINIHARNESS_URL", "url", ""),
                    help="OpenAI-compatible base URL (default: %s)" % DEFAULT_URL)
    ap.add_argument("-m", "--model", default=d("MINIHARNESS_MODEL", "model", ""),
                    help="model name (optional for llama.cpp)")
    ap.add_argument("--api-key", default=d("MINIHARNESS_API_KEY", "api_key", env("OPENAI_API_KEY", "")))
    ap.add_argument("-c", "--ctx", type=int, default=d("MINIHARNESS_CTX", "ctx", 0, int),
                    help="context window in tokens; default: read from server, else %d" % DEFAULT_CTX)
    ap.add_argument("--max-tokens", type=int, default=d(None, "max_tokens", 0, int),
                    help="tokens reserved for one reply (default: ctx/4, 256..2048)")
    ap.add_argument("--protocol", choices=["native", "text"], default=d(None, "protocol", "native"),
                    help="native: OpenAI tool calls (llama-server --jinja); text: plain-text tool protocol")
    ap.add_argument("--temperature", type=float, default=d(None, "temperature", 0.2, float))
    ap.add_argument("--max-steps", type=int, default=d(None, "max_steps", 20, int), help="max tool rounds per message")
    ap.add_argument("--no-summary", dest="summarize", action="store_false",
                    default=d(None, "summarize", True, _bool),
                    help="drop old messages without summarizing them")
    ap.add_argument("-y", "--yes", action="store_true", default=d(None, "auto_approve", False, _bool),
                    help="apply file changes without asking")
    ap.add_argument("--scripts", choices=["off", "ask", "auto"], default=d(None, "scripts", "ask"),
                    help="model-written scripts: off, ask (approve each run, default) or auto (run without asking)")
    ap.add_argument("--script-timeout", type=int, default=d(None, "script_timeout", 60, int))
    ap.add_argument("--hide-thinking", action="store_true", default=d(None, "hide_thinking", False, _bool),
                    help="don't print the model's thinking, just how long it thought")
    ap.add_argument("--check", default=d(None, "check", ""), metavar="CMD",
                    help="command to run after file changes (e.g. 'python -m pytest -q'); failures go back to the model")
    ap.add_argument("--check-rounds", type=int, default=d(None, "check_rounds", 3, int),
                    help="max fix attempts per message after failed checks (default 3)")
    ap.add_argument("--check-timeout", type=int, default=d(None, "check_timeout", 60, int))
    ap.add_argument("--no-syntax-check", dest="syntax_check", action="store_false",
                    default=d(None, "syntax_check", True, _bool), help="don't parse changed .py/.json/... files")
    ap.add_argument("--no-banner", dest="banner", action="store_false", default=d(None, "banner", True, _bool),
                    help="don't clear the screen / show the logo at start")
    ap.add_argument("--no-footer", dest="footer", action="store_false", default=d(None, "footer", True, _bool),
                    help="no pinned status bar (just a live line while waiting)")
    ap.add_argument("-p", "--prompt", help="run a single prompt and exit")
    args = ap.parse_args(argv)
    args.scripts_dir = conf.h.get("scripts_dir", "scripts")
    args.conf = conf
    return args


def main(argv=None):
    args = parse_args(argv)
    Term.setup()
    if args.init is not None:
        target = Path(CONFIG_NAME)
        if target.exists():
            sys.exit("%s already exists" % target)
        ask = input if sys.stdin.isatty() else None
        try:
            env = choose_environment(args.init, ask)
            text, notes = build_config(env, ask, args.url)
        except (KeyboardInterrupt, EOFError):
            sys.exit("\ncancelled")
        target.write_text(text, encoding="utf-8")
        say(paint("32", "created %s for %s" % (target, SHORT[env])))
        for n in notes:
            say("  - " + n)
        say("adjust what you need in the file, then just run: python %s" % Path(sys.argv[0]).name)
        return
    if args.banner and not args.prompt:
        show_banner()
    srv = None
    if not args.no_server:
        srv = server_settings(args.conf, args.url, args.ctx or DEFAULT_CTX, args.protocol)
    if srv:
        args.ctx = args.ctx or DEFAULT_CTX      # the server and the harness must agree on one size
        args.url = args.url or "http://%s:%d/v1" % (srv["connect_host"], srv["port"])
        if srv["type"] == "ollama":
            args.model = args.model or srv["model"]
    args.url = args.url or DEFAULT_URL
    if args.conf.path:
        say(dim("config: %s" % args.conf.path))
    root = Path(args.dir)
    if not root.is_dir():
        sys.exit("not a folder: %s" % args.dir)
    client = Client(args.url, args.api_key, args.model)
    if srv:
        proc = ServerProc(srv)
        for sig in ("SIGTERM", "SIGHUP"):   # make atexit cleanup run on termination too
            if hasattr(signal, sig):
                signal.signal(getattr(signal, sig), lambda *_: sys.exit(143))
        try:
            proc.ensure(client)
            run(args, client, root)
        finally:
            proc.stop()
    else:
        run(args, client, root)


def run(args, client, root):
    try:
        _run(args, client, root)
    finally:
        FOOTER.disable()


def _run(args, client, root):

    if not args.model:
        client.model = client.pick_model() or client.model
    detected, dsrc = client.server_ctx()
    n_ctx, src = args.ctx, "--ctx / MINIHARNESS_CTX"
    if not n_ctx:
        n_ctx, src = detected, dsrc
    if not n_ctx:
        n_ctx, src = DEFAULT_CTX, "default guess; use --ctx"
    if args.ctx and detected and detected < args.ctx:
        say(paint("33", "warning: server runs with only %d tokens (%s); input beyond that is lost. "
                        "Raise the server's context or lower --ctx." % (detected, dsrc)))

    state = {"auto": args.yes}

    ticker = Ticker()

    def confirm(title, preview):
        ticker.pause()                  # waiting for the user doesn't count
        try:
            say(paint("36", title))
            say(preview)
            if state["auto"]:
                return True
            try:
                ans = input("apply? [y/N/a=always] ").strip().lower()
            except EOFError:
                return False
            if ans in ("a", "always"):
                state["auto"] = True
            return ans in ("y", "yes", "j", "ja", "a", "always")
        finally:
            ticker.resume()

    agent = Agent(args, client, None, n_ctx)
    agent.ticker = ticker
    agent.tools = Tools(root, confirm, agent.tool_cap)
    script_state = {"all": args.scripts == "auto"}

    def confirm_script(title, code):
        ticker.pause()                  # waiting for the user doesn't count
        try:
            say(paint("36", title))
            say(code)
            if script_state["all"]:
                return True
            try:
                ans = input("run this script? [y/N/a=always this session] ").strip().lower()
            except EOFError:
                return False
            if ans in ("a", "always"):
                script_state["all"] = True
            return ans in ("y", "yes", "j", "ja", "a", "always")
        finally:
            ticker.resume()

    if args.scripts != "off":
        agent.tools.scripts = ScriptRunner(agent.tools, args.script_timeout, args.scripts_dir, confirm_script,
                                           ticker.phase, lambda message: say(paint("36", message)))
    agent.tools.protected = {Path(p).resolve() for p in (
        args.conf.path, args.conf.s.get("log") or args.conf.base / "miniharness-server.log") if p}
    say(paint("1", "miniharness") + dim(" · %s · model %s · folder %s · context %d tokens (%s) · reply reserve %d" %
                                        (args.url, client.model, agent.tools.root, n_ctx, src, agent.reserve)))
    agent.ctx_guess = not args.ctx and not detected
    if sys.stdout.isatty():
        _w(dim("measuring context use of the harness ...") )
    agent.measure_base()
    if sys.stdout.isatty():
        _w("\r\033[K")
    say(dim("context: " + agent.base_text()))
    if agent.base > 0.4 * agent.budget():
        say(paint("33", "warning: the harness takes a large part of the context; "
                        "try --protocol text or a larger context"))

    mon = HwMonitor()
    hw = mon.describe()
    say(dim("hardware: " + " | ".join(hw)))

    cache = {"t": 0.0, "files": []}
    pending = []                                # files chosen with /files for the next message

    def files():
        if time.time() - cache["t"] > 5:
            cache["files"], cache["t"] = project_files(agent.tools), time.time()
        return cache["files"]

    def compose(text, ask):
        """@mentions + files queued by /files -> the message text sent to the model."""
        text, rels = expand_mentions(text, agent.tools, files(), ask)
        rels = list(dict.fromkeys(pending + rels))
        del pending[:]
        if rels:
            say(dim("attached: " + ", ".join(rels)))
            text += attach_text(agent.tools, rels, int(agent.n_ctx * agent.ratio * 0.35))
        return text

    def timed_turn(text):
        """Run one turn with live timer and load sampling; -> status text (time, speed, CPU/GPU)."""
        ticker.start()
        mon.start()
        try:
            agent.run_turn(text)
        finally:
            load = mon.stop()
            secs = ticker.stop()
        perf = agent.perf_text()
        return " · ".join(x for x in (fmt_secs(secs) + (" (%s)" % perf if perf else ""), load) if x)

    last = {"stats": ""}

    def footer_text():
        ctx = "ctx %d/%d (%d%%)" % (agent.used, agent.n_ctx, 100 * agent.used // max(1, agent.n_ctx))
        if ticker.t0 is not None:
            left = "%s  %s" % (fmt_secs(ticker.elapsed()),
                               "waiting for you" if ticker.pause_at else ticker.label or "working")
            if ticker.chunks:
                left += "  ~%d tok" % ticker.chunks + ("  %.1f tok/s" % ticker.rate() if ticker.rate() else "")
        else:
            left = "ready" + ("  last: " + last["stats"] if last["stats"] else "")
        return " " + " | ".join(x for x in (left, ctx, mon.live()) if x)

    if args.footer and FOOTER.enable(footer_text):
        ticker.footer, ticker.live = FOOTER, False

    if args.prompt:
        say(dim("[%s]" % timed_turn(compose(args.prompt, None))))
        return
    setup_completion(files)
    names = files()
    say(dim("%d files in folder%s - @ attaches a file, /files lists them" %
            (len(names), ": " + ", ".join(names[:8]) + (", ..." if len(names) > 8 else "") if names else "")))
    say(dim("/help for commands, Ctrl+D to quit"))
    while True:
        try:
            line = read_input()
        except EOFError:
            say()
            break
        except KeyboardInterrupt:
            say(dim("\n(use /quit or Ctrl+D to exit)"))
            continue
        if not line:
            continue
        if line.startswith("/"):
            cmd, _, arg = line.partition(" ")
            if cmd in ("/quit", "/exit"):
                break
            elif cmd == "/help":
                say(HELP)
            elif cmd == "/clear":
                agent.clear()
                say(dim("cleared"))
            elif cmd == "/compact":
                agent.compact()
            elif cmd == "/auto":
                state["auto"] = not state["auto"]
                say("auto-approve " + ("on" if state["auto"] else "off"))
            elif cmd == "/scripts":
                sub, _, rest = arg.strip().partition(" ")
                if agent.tools.scripts is None:
                    say("scripts are disabled (scripts = off)")
                elif sub == "rm" and rest.strip():
                    say(agent.execute({"name": "run_script", "args": {"name": rest.strip(), "delete": True}}))
                else:
                    say(agent.tools.scripts.listing())
                    say(dim("saved in %s/ - /scripts rm NAME deletes one" % args.scripts_dir))
            elif cmd in ("/think", "/hidethinking"):
                args.hide_thinking = not args.hide_thinking
                say("thinking is now " + ("hidden" if args.hide_thinking else "shown"))
            elif cmd == "/files":
                cache["t"] = 0.0
                try:
                    chosen = pick_files(agent.tools, files(), arg.strip(), input, limit=100)
                except KeyboardInterrupt:
                    chosen = []
                    say(dim("\n(cancelled)"))
                pending.extend(chosen)
                if chosen:
                    say(dim("will be attached to your next message: " + ", ".join(pending)))
            elif cmd == "/hw":
                for ln in mon.describe():
                    say(ln)
                share = client.ollama_gpu()
                if share is not None:
                    say("Ollama model in GPU memory: %.0f%%%s" % (share, "" if share >= 99 else " (rest runs on the CPU)"))
            elif cmd == "/ctx":
                if arg.strip().isdigit():
                    agent.n_ctx = int(arg)
                say("context %d tokens, last request used ~%d (%d%%)" %
                    (agent.n_ctx, agent.used, 100 * agent.used // max(1, agent.n_ctx)))
                say(agent.base_text())
            else:
                say("unknown command, see /help")
            continue
        try:
            line = compose(line, input)
        except KeyboardInterrupt:
            say(dim("\n(cancelled)"))
            continue
        stats = timed_turn(line)
        last["stats"] = stats
        if FOOTER.on:
            FOOTER.draw()
        else:
            say(dim("[context %d/%d · %d%% · %s]" % (agent.used, agent.n_ctx,
                                                    100 * agent.used // max(1, agent.n_ctx), stats)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
