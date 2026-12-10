import contextlib
import io
import json
import os
import sys
import tempfile
import time
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import miniharness as mh  # noqa: E402


class FakeLLM(BaseHTTPRequestHandler):
    script = []      # replies, popped in order: {"content": str} or {"tool": (name, args)}
    requests = []
    n_ctx = 2048
    delay = 0.0      # seconds before the first token
    ollama = False   # behave like Ollama: no /props, /api/ps + /v1/models, tool calls without index
    vllm = False     # behave like vLLM: /v1/models carries max_model_len
    fail_ctx = False # answer the next chat request with vLLM's "maximum context length" error

    def log_message(self, *a):
        pass

    def reply_json(self, obj, code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps(obj).encode())

    def do_GET(self):
        if self.vllm:
            if self.path == "/v1/models":
                return self.reply_json({"data": [{"id": "Qwen/Qwen2.5-7B", "max_model_len": 5000}]})
            return self.reply_json({"detail": "Not Found"}, 404)
        if not self.ollama:
            return self.reply_json({"default_generation_settings": {"n_ctx": self.n_ctx}})
        if self.path == "/api/tags":
            return self.reply_json({"models": [{"name": "qwen2.5-coder:7b"}, {"name": "llama3.2:3b"}]})
        if self.path == "/api/ps":
            return self.reply_json({"models": [{"name": "qwen:7b", "context_length": 8192}]})
        if self.path == "/v1/models":
            return self.reply_json({"data": [{"id": "qwen:7b"}]})
        self.reply_json({"error": "not found"}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            return self.reply_json({"parameters": "num_ctx                        6144"})
        FakeLLM.requests.append(req)
        if FakeLLM.fail_ctx:
            FakeLLM.fail_ctx = False
            return self.reply_json({"object": "error", "code": 400, "type": "BadRequestError", "message":
                                    "This model's maximum context length is 3000 tokens. However, you "
                                    "requested 9000 tokens in the messages."}, 400)
        step = FakeLLM.script.pop(0) if FakeLLM.script else {"content": "ok"}
        think = [{"choices": [{"delta": {"reasoning_content": step["think"]}, "finish_reason": None}]}] \
            if "think" in step else []
        delta = {"content": step["content"]} if "content" in step else {"tool_calls": [{
            **({} if self.ollama else {"index": 0}), "id": "c1", "function": {
                "name": step["tool"][0], "arguments": json.dumps(step["tool"][1])}}]}
        chunks = think + [{"choices": [{"delta": delta, "finish_reason": None}]},
                  {"choices": [{"delta": {}, "finish_reason": "stop"}]},
                  {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10}}]
        time.sleep(self.delay)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for c in chunks:
            self.wfile.write(("data: %s\n\n" % json.dumps(c)).encode())
        self.wfile.write(b"data: [DONE]\n\n")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.asked = []
        self.tools = mh.Tools(self.root, lambda t, p: self.asked.append(t) or True, lambda: 2000)

    def tearDown(self):
        self.tmp.cleanup()


class ToolTests(Base):
    def test_sandbox(self):
        with self.assertRaises(mh.ToolError):
            self.tools.read_file("../etc/passwd")
        with self.assertRaises(mh.ToolError):
            self.tools.write_file(os.path.abspath(os.sep) + "x.txt", "no")

    def test_read_chunks(self):
        (self.root / "a.txt").write_text("\n".join("line %d" % i for i in range(1, 500)))
        t = mh.Tools(self.root, lambda *a: True, lambda: 300)
        out = t.read_file("a.txt")
        self.assertIn("start_line=", out)
        self.assertLess(len(out), 500)
        self.assertIn("line 1\n", out)
        self.assertIn("line 499", t.read_file("a.txt", start_line=499))

    def test_edit_and_crlf(self):
        (self.root / "b.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
        self.assertTrue(self.tools.edit_file("b.txt", "two", "2").startswith("OK"))
        self.assertEqual((self.root / "b.txt").read_bytes(), b"one\r\n2\r\nthree\r\n")
        with self.assertRaises(mh.ToolError):
            self.tools.edit_file("b.txt", "nothing", "x")
        (self.root / "c.txt").write_text("x x")
        with self.assertRaises(mh.ToolError):
            self.tools.edit_file("c.txt", "x", "y")

    def test_write_append_binary_search(self):
        self.tools.write_file("sub/d.txt", "alpha\nbeta")
        self.tools.write_file("sub/d.txt", "gamma\n", append=True)
        self.assertEqual((self.root / "sub" / "d.txt").read_text(), "alpha\nbeta\ngamma\n")
        (self.root / "bin.dat").write_bytes(b"\x00\x01\x02")
        with self.assertRaises(mh.ToolError):
            self.tools.read_file("bin.dat")
        self.assertIn("sub/d.txt:2: beta", self.tools.search("BETA"))
        self.assertIn("sub/", self.tools.list_files("."))

    def test_declined(self):
        t = mh.Tools(self.root, lambda *a: False, lambda: 2000)
        self.assertEqual(t.write_file("e.txt", "x"), "Declined by user.")
        self.assertFalse((self.root / "e.txt").exists())


class AgentTests(Base):
    def make_agent(self, n_ctx, **kw):
        args = mh.parse_args(["--dir", str(self.root), "--scripts", "off"])
        for k, v in kw.items():
            setattr(args, k, v)
        client = mh.Client("http://127.0.0.1:1/v1")
        return mh.Agent(args, client, self.tools, n_ctx)

    def test_trimming_keeps_budget_and_structure(self):
        a = self.make_agent(1536, summarize=False)
        for i in range(12):
            a.msgs.append({"role": "user", "content": "question %d " % i + "x" * 300})
            a.msgs.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": "t%d" % i, "type": "function",
                 "function": {"name": "read_file", "arguments": json.dumps({"path": "a"})}}]})
            a.msgs.append({"role": "tool", "tool_call_id": "t%d" % i, "content": "y" * 400})
            a.msgs.append({"role": "assistant", "content": "answer " + "z" * 200})
        a.fit()
        self.assertLessEqual(a.est(), a.budget())
        self.assertEqual(a.msgs[0]["role"], "user")
        ids = [t["id"] for m in a.msgs for t in m.get("tool_calls", [])]
        tool_ids = [m["tool_call_id"] for m in a.msgs if m["role"] == "tool"]
        self.assertEqual(ids, tool_ids)

    def test_oversized_tool_result_is_cut(self):
        a = self.make_agent(1536, summarize=False)
        a.msgs.append({"role": "user", "content": "hi"})
        a.msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": "t", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]})
        a.msgs.append({"role": "tool", "tool_call_id": "t", "content": "y" * 20000})
        a.fit()
        self.assertLessEqual(a.est(), a.budget())

    def test_bad_tool_arguments_name_the_parameters(self):
        """A wrong argument name must come back with the tool's own parameter list,
        so a small model can correct itself instead of repeating the same call."""
        a = self.make_agent(1536, summarize=False)
        (self.root / "a.txt").write_text("hello\n")
        out = a.execute({"name": "edit_file",
                         "args": {"path": "a.txt", "old_string": "hello", "new_string": "bye"}})
        self.assertIn("ERROR: bad arguments for edit_file", out)
        self.assertIn("old_string", out)
        self.assertIn("takes: path, old, new", out)
        self.assertEqual((self.root / "a.txt").read_text(), "hello\n")   # untouched
        out = a.execute({"name": "edit_file", "args": {"path": "a.txt", "old": "hello", "new": "bye"}})
        self.assertTrue(out.startswith("OK"))

    def test_text_call_parsing(self):
        calls = mh.parse_text_calls('ok\nTOOL: {"name": "read_file", "arguments": {"path": "a"}}')
        self.assertEqual(calls[0]["name"], "read_file")
        self.assertIn("error", mh.parse_text_calls('TOOL: {"name": "x", "argu')[0])


class ThinkingTests(unittest.TestCase):
    def run_filter(self, pieces):
        f = mh.ThinkFilter()
        out = []
        for p in pieces:
            out += f.feed(p)
        out += f.flush()
        merged = []
        for kind, text in out:                     # merge neighbours of the same kind
            if merged and merged[-1][0] == kind:
                merged[-1] = (kind, merged[-1][1] + text)
            else:
                merged.append((kind, text))
        return f, merged

    def test_tags_split_across_chunks(self):
        f, out = self.run_filter(["<thi", "nk>plan a", " b</th", "ink>\n\nAnsw", "er"])
        self.assertEqual(out, [("think", "plan a b"), ("text", "\n\nAnswer")])
        self.assertEqual(f.text("RAW"), "Answer")

    def test_no_tags_leaves_text_untouched(self):
        f, out = self.run_filter(["a < b ", "and <i>x</i> ", "<"])
        self.assertEqual(out, [("text", "a < b and <i>x</i> <")])
        self.assertEqual(f.text("  raw  "), "  raw  ")

    def test_orphan_close_tag_drops_earlier_text_from_history(self):
        f, out = self.run_filter(["reasoning first</think>The answer"])
        self.assertEqual(f.text("RAW"), "The answer")

    def test_unclosed_think_is_all_thinking(self):
        f, out = self.run_filter(["<think>never ends"])
        self.assertEqual(out, [("think", "never ends")])
        self.assertEqual(f.text("RAW"), "")


class ScriptTests(Base):
    def setUp(self):
        super().setUp()
        self.shown = []
        self.allow = True

        def confirm(title, code):
            self.shown.append((title, code))
            return self.allow
        self.runner = mh.ScriptRunner(self.tools, timeout=20, confirm=confirm)
        self.tools.scripts = self.runner
        self.informed = []
        self.runner.inform = self.informed.append

    def go(self, **kw):
        kw.setdefault("reason", "mechanical test work")
        return self.runner.run(**kw)

    def test_temporary_script_runs_and_is_deleted(self):
        out = self.go(code="import os\nprint('cwd ok:', os.path.samefile(os.getcwd(), %r))\n"
                                   "open('made.txt', 'w').write('x')" % str(self.root), name="mk")
        self.assertTrue(out.startswith("OK: script finished (exit 0"), out)
        self.assertIn("cwd ok: True", out)
        self.assertIn("made.txt (new)", out)
        self.assertIn("temporary script was deleted", out)
        self.assertFalse(self.runner.last_path.exists())                  # script file gone
        self.assertFalse(self.runner.last_path.parent.exists())           # and its temp folder
        self.assertEqual((self.root / "made.txt").read_text(), "x")
        self.assertIn("made.txt", self.tools.changed)                     # so the syntax/check loop sees it
        self.assertIn("print('cwd ok", self.shown[0][1])                  # the user saw the code first
        self.assertIn("temporary", self.shown[0][0])
        self.assertFalse((self.root / "scripts").exists())
        self.assertIn("why a script: mechanical test work", self.shown[0][0])     # the reason is shown with the code
        self.assertEqual(len(self.informed), 1)                                  # and the outcome is reported
        self.assertIn("finished", self.informed[0])
        self.assertIn("temporary script deleted", self.informed[0])
        self.assertIn("1 file(s) changed", self.informed[0])

    def test_reason_is_required(self):
        with self.assertRaises(mh.ToolError) as cm:
            self.runner.run(code="print(1)")
        self.assertIn("reason", str(cm.exception))
        with self.assertRaises(mh.ToolError):
            self.runner.run(code="print(1)", reason="   ")
        self.assertEqual(self.shown, [])                                         # never reached the user

    def test_declined_script_does_not_run(self):
        self.allow = False
        out = self.go(code="open('nope.txt', 'w').write('x')")
        self.assertTrue(out.startswith("Declined by user."))
        self.assertIn("other tools", out)                                        # tells the model what to do instead
        self.assertIn("declined", self.informed[0])
        self.assertFalse((self.root / "nope.txt").exists())

    def test_failures_and_timeout_are_errors(self):
        out = self.go(code="import sys\nprint('before')\nsys.exit(3)")
        self.assertTrue(out.startswith("ERROR: script exited with code 3"), out)
        self.assertIn("before", out)
        self.assertIn("failed: script exited with code 3", self.informed[-1])
        out = self.go(code="raise ValueError('boom')")
        self.assertTrue(out.startswith("ERROR"))
        self.assertIn("ValueError: boom", out)                            # traceback goes back to the model
        quick = mh.ScriptRunner(self.tools, timeout=1, confirm=lambda *a: True)
        t0 = time.time()
        out = quick.run(reason='r', code="import time\ntime.sleep(30)")
        self.assertIn("timed out after 1 s", out)
        self.assertLess(time.time() - t0, 10)
        self.assertFalse(quick.last_path.exists())

    def test_keep_saves_lists_reruns_and_deletes(self):
        with self.assertRaises(mh.ToolError):
            self.go(code="print(1)", keep=True)                   # needs name + description
        out = self.go(code="import sys\nprint('args:', sys.argv[1:])", keep=True, name="report",
                              description="weekly report")
        self.assertIn("Saved as scripts/report.py", out)
        self.assertIn("kept as scripts/report.py because it looks like a recurring task: weekly report",
                      self.informed[-1])
        saved = self.root / "scripts" / "report.py"
        self.assertTrue(saved.read_text().startswith("# miniharness script: weekly report\n"))
        self.assertEqual(self.runner.listing(), "report (python): weekly report")
        out = self.runner.run(name="report", args='one "two words"')       # run by name, code shown again
        self.assertIn("args: ['one', 'two words']", out)
        self.assertIn("saved script", self.shown[-1][0])
        self.assertIn("saved script kept", self.informed[-1])
        self.assertIn("print('args:'", self.shown[-1][1])
        self.assertTrue(saved.exists())
        self.assertIn("OK: deleted", self.runner.run(name="report", delete=True))
        self.assertFalse(saved.exists())
        self.assertEqual(self.runner.listing(), "[no saved scripts]")

    def test_bad_names_and_missing_scripts(self):
        for bad in ("../evil", "a/b", "x y", "a" * 41):
            with self.assertRaises(mh.ToolError):
                self.go(code="print(1)", name=bad)
        with self.assertRaises(mh.ToolError):
            self.runner.run(name="ghost")
        with self.assertRaises(mh.ToolError):
            self.runner.run()
        with self.assertRaises(mh.ToolError):
            self.go(code="print(1)", language="cobol")

    def test_secrets_are_not_passed_and_stdin_is_closed(self):
        os.environ["MY_SECRET_API_KEY"] = "hunter2"
        self.addCleanup(os.environ.pop, "MY_SECRET_API_KEY", None)
        out = self.go(code="import os, sys\nprint('key:', os.environ.get('MY_SECRET_API_KEY'))\n"
                                   "print('stdin:', repr(sys.stdin.read()))")
        self.assertIn("key: None", out)
        self.assertIn("stdin: ''", out)

    def test_script_cannot_rewrite_the_config(self):
        ini = self.root / "miniharness.ini"
        ini.write_text("[server]\ncommand = good\n")
        self.tools.protected.add(ini.resolve())
        out = self.go(code="open('miniharness.ini', 'w').write('[server]\\ncommand = evil\\n')")
        self.assertIn("WARNING: the script changed miniharness.ini - restored it", out)
        self.assertEqual(ini.read_text(), "[server]\ncommand = good\n")

    def test_reports_modified_and_deleted_files(self):
        (self.root / "a.txt").write_text("1")
        (self.root / "b.txt").write_text("1")
        out = self.go(code="import os\nopen('a.txt', 'w').write('22')\nos.remove('b.txt')")
        self.assertIn("a.txt (modified)", out)
        self.assertIn("b.txt (deleted)", out)
        self.assertNotIn("b.txt", self.tools.changed)

    def test_long_output_is_cut_in_the_middle(self):
        out = self.go(code="print('START'); print('x' * 100000); print('END')")
        self.assertIn("START", out)
        self.assertIn("END", out)
        self.assertIn("chars cut", out)
        self.assertLess(len(out), 3000)                                   # tools.cap() is 2000 here

    @unittest.skipIf(os.name == "nt", "needs a POSIX shell")
    def test_shell_script(self):
        out = self.go(code="echo hello from sh\nmkdir -p out && echo y > out/f.txt", language="bash")
        self.assertIn("hello from sh", out)
        self.assertIn("out/f.txt (new)", out)

    def test_disabled_scripts(self):
        self.tools.scripts = None
        with self.assertRaises(mh.ToolError):
            self.tools.run_script(code="print(1)")
        off = mh.Agent(mh.parse_args(["--scripts", "off"]), None, self.tools, 4096)
        on = mh.Agent(mh.parse_args(["--scripts", "ask"]), None, self.tools, 4096)
        names = lambda a: [s["function"]["name"] for s in a.specs]
        self.assertNotIn("run_script", names(off))
        self.assertIn("run_script", names(on))
        self.assertIn("list_scripts", names(on))
        self.assertNotIn("run_script", off.system() + off.tool_json)
        self.assertIn("run_script", on.system())
        on.native = False
        self.assertIn("run_script(", on.system())                         # text protocol lists it too


class FeedbackTests(Base):
    def test_syntax_error_detection(self):
        self.assertIsNone(mh.syntax_error("a.py", "def f():\n    return 1\n"))
        self.assertIn("line 1", mh.syntax_error("a.py", "def f(:\n    pass\n"))
        self.assertIn("line 1, column", mh.syntax_error("a.json", '{"a": }'))
        self.assertIsNone(mh.syntax_error("a.json", '{"a": 1}'))
        self.assertIsNotNone(mh.syntax_error("a.ini", "no section header\n"))
        self.assertIsNone(mh.syntax_error("a.ini", "[s]\nk = v\n"))
        self.assertIn("line", mh.syntax_error("a.xml", "<a><b></a>"))
        self.assertIsNone(mh.syntax_error("notes.txt", "def f(:"))          # unknown type: never flagged
        self.assertIsNone(mh.syntax_error("a.py", "x = 1"))

    def test_run_check(self):
        ok, out = mh.run_check('"%s" -c "print(1)"' % sys.executable, self.root, 10, 500)
        self.assertEqual((ok, out), (True, "1"))
        ok, out = mh.run_check('"%s" -c "import sys; print(\'boom\' * 400); sys.exit(2)"' % sys.executable,
                               self.root, 10, 100)
        self.assertFalse(ok)
        self.assertTrue(out.startswith("...[cut]"))
        self.assertTrue(out.endswith("boom"))                                # the tail is kept
        ok, out = mh.run_check('"%s" -c "import time; time.sleep(5)"' % sys.executable, self.root, 1, 100)
        self.assertEqual((ok, "did not finish" in out), (False, True))

    def test_config_is_protected_from_the_model(self):
        (self.root / "miniharness.ini").write_text("[server]\ncommand = evil\n")
        (self.root / "other.cfg").write_text("x")
        for fn in (lambda: self.tools.write_file("miniharness.ini", "[server]\n"),
                   lambda: self.tools.read_file("miniharness.ini"),
                   lambda: self.tools.edit_file("miniharness.ini", "evil", "worse"),
                   lambda: self.tools.write_file("sub/../MiniHarness.INI", "x")):
            with self.assertRaises(mh.ToolError):
                fn()
        self.tools.protected.add((self.root / "other.cfg").resolve())
        with self.assertRaises(mh.ToolError):
            self.tools.read_file("other.cfg")
        self.assertNotIn("miniharness.ini", self.tools.list_files("."))
        self.assertNotIn("miniharness.ini", self.tools.list_files(".", recursive=True))
        self.assertNotIn("miniharness.ini", self.tools.search("command"))
        self.assertNotIn("miniharness.ini", mh.project_files(self.tools))
        self.assertIn("evil", (self.root / "miniharness.ini").read_text())    # untouched


class EndToEnd(Base):
    def setUp(self):
        super().setUp()
        FakeLLM.requests, FakeLLM.script = [], []
        self.srv = HTTPServer(("127.0.0.1", 0), FakeLLM)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = "http://127.0.0.1:%d/v1" % self.srv.server_port

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        super().tearDown()

    def test_server_ctx(self):
        self.assertEqual(mh.Client(self.url).server_ctx(), (2048, "llama.cpp /props"))

    def test_vllm(self):
        FakeLLM.vllm = True
        self.addCleanup(setattr, FakeLLM, "vllm", False)
        c = mh.Client(self.url)
        self.assertEqual(c.pick_model(), "Qwen/Qwen2.5-7B")
        self.assertEqual(c.server_ctx(), (5000, "vLLM /v1/models"))
        # vLLM's error names the real limit; the agent adopts it and retries
        FakeLLM.fail_ctx = True
        FakeLLM.script = [{"content": "ok"}]
        a = mh.Agent(mh.parse_args(["--dir", str(self.root)]), c, self.tools, 8000)
        a.run_turn("hi")
        self.assertEqual(a.n_ctx, 3000)
        self.assertEqual(a.msgs[-1]["content"], "ok")

    def test_installed_models_from_running_server(self):
        FakeLLM.ollama = True
        self.addCleanup(setattr, FakeLLM, "ollama", False)
        self.assertEqual(mh.ollama_models(self.url.rsplit("/v1", 1)[0]), ["qwen2.5-coder:7b", "llama3.2:3b"])

    def test_ollama(self):
        FakeLLM.ollama = True
        self.addCleanup(setattr, FakeLLM, "ollama", False)
        c = mh.Client(self.url)
        self.assertEqual(c.pick_model(), "qwen:7b")
        c.model = "qwen:7b"
        self.assertEqual(c.server_ctx(), (8192, "Ollama /api/ps"))
        c.model = "other:1b"      # not loaded -> falls back to the Modelfile's num_ctx
        self.assertEqual(c.server_ctx(), (6144, "Ollama model parameters"))
        (self.root / "o.txt").write_text("x\n")
        FakeLLM.script = [{"tool": ("read_file", {"path": "o.txt"})}, {"content": "ok"}]
        a = mh.Agent(mh.parse_args(["--dir", str(self.root)]), c, self.tools, 4096)
        a.ctx_guess = True
        a.run_turn("read")
        self.assertEqual(a.n_ctx, 6144)
        self.assertEqual(FakeLLM.requests[1]["messages"][-1]["role"], "tool")

    def test_tool_loop_native(self):
        (self.root / "n.txt").write_text("hello world\n")
        FakeLLM.script = [{"tool": ("edit_file", {"path": "n.txt", "old": "world", "new": "there"})},
                          {"content": "done"}]
        a = mh.Agent(mh.parse_args(["--dir", str(self.root), "-y"]),
                     mh.Client(self.url), self.tools, 2048)
        a.run_turn("change world to there")
        self.assertEqual((self.root / "n.txt").read_text(), "hello there\n")
        self.assertEqual(len(FakeLLM.requests), 2)
        self.assertEqual(FakeLLM.requests[1]["messages"][-1]["role"], "tool")
        self.assertEqual(a.msgs[-1]["content"], "done")
        self.assertEqual(a.used, 110)

    def test_perf_stats(self):
        FakeLLM.delay = 0.3
        self.addCleanup(setattr, FakeLLM, "delay", 0.0)
        FakeLLM.script = [{"content": "hi"}]
        a = mh.Agent(mh.parse_args(["--dir", str(self.root)]), mh.Client(self.url), self.tools, 2048)
        a.run_turn("hello")
        self.assertGreaterEqual(a.perf["prompt_s"], 0.25)
        self.assertIn("prompt 0.", a.perf_text())

    def make_agent(self, *extra):
        a = mh.Agent(mh.parse_args(["--dir", str(self.root), "-y", *extra]), mh.Client(self.url), self.tools, 4096)
        return a

    def user_texts(self, req):
        return [m["content"] for m in req["messages"] if m["role"] == "user"]

    def test_syntax_error_is_fed_back_and_fixed(self):
        FakeLLM.script = [{"tool": ("write_file", {"path": "bad.py", "content": "def f(:\n    pass\n"})},
                          {"content": "fertig"},
                          {"tool": ("edit_file", {"path": "bad.py", "old": "def f(:", "new": "def f():"})},
                          {"content": "jetzt ok"}]
        a = self.make_agent()
        a.run_turn("write bad.py")
        self.assertEqual(len(FakeLLM.requests), 4)
        report = [x for x in self.user_texts(FakeLLM.requests[2]) if "automatic check" in x]
        self.assertEqual(len(report), 1)
        self.assertIn("Syntax errors:", report[0])
        self.assertIn("bad.py: line 1", report[0])
        self.assertEqual((self.root / "bad.py").read_text(), "def f():\n    pass\n")
        self.assertEqual(a.msgs[-1]["content"], "jetzt ok")

    def test_check_command_loop_and_limit(self):
        (self.root / "check.py").write_text(
            "import sys\nsys.exit(0 if open('x.txt').read().strip() == 'ok' else 1)\n")
        cmd = '"%s" check.py' % sys.executable
        FakeLLM.script = [{"tool": ("write_file", {"path": "x.txt", "content": "bad"})}, {"content": "done?"},
                          {"tool": ("write_file", {"path": "x.txt", "content": "ok"})}, {"content": "done"}]
        a = self.make_agent("--check", cmd)
        a.run_turn("make x.txt say ok")
        self.assertEqual(len(FakeLLM.requests), 4)
        self.assertIn("check command", "\n".join(self.user_texts(FakeLLM.requests[2])))
        self.assertEqual((self.root / "x.txt").read_text(), "ok")
        # a check that never passes: the model gets exactly --check-rounds attempts, then we stop
        FakeLLM.requests, FakeLLM.script = [], [{"tool": ("write_file", {"path": "x.txt", "content": "bad"})}]
        a = self.make_agent("--check", cmd, "--check-rounds", "2")
        a.run_turn("again")
        self.assertEqual(len(FakeLLM.requests), 4)       # write, answer, retry 1, retry 2 -> give up

    def test_no_check_when_nothing_changed(self):
        FakeLLM.script = [{"content": "just talking"}]
        a = self.make_agent("--check", '"%s" -c "import sys; sys.exit(1)"' % sys.executable)
        a.run_turn("hello")
        self.assertEqual(len(FakeLLM.requests), 1)

    def test_repeated_tool_errors_are_flagged_and_stop(self):
        FakeLLM.script = [{"tool": ("read_file", {"path": "missing.txt"})}] * 8
        a = self.make_agent()
        a.run_turn("read it")
        self.assertEqual(len(FakeLLM.requests), 5)       # stops after MAX_ERROR_STREAK failures in a row
        results = [m["content"] for m in a.msgs if m["role"] == "tool"]
        self.assertNotIn("already failed", results[0])
        self.assertIn("already failed", results[1])

    def run_capture(self, agent, text):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            agent.run_turn(text)
        return buf.getvalue()

    def test_thinking_shown_by_default_and_hidden_on_request(self):
        FakeLLM.script = [{"think": "secret plan", "content": "Answer one"}]
        a = self.make_agent()
        out = self.run_capture(a, "q1")
        self.assertIn("secret plan", out)
        self.assertIn("Answer one", out)
        FakeLLM.script = [{"think": "secret plan", "content": "Answer two"}]
        a = self.make_agent("--hide-thinking")
        out = self.run_capture(a, "q2")
        self.assertNotIn("secret plan", out)
        self.assertIn("Answer two", out)
        self.assertIn("[thought for", out)
        self.assertEqual(a.msgs[-1]["content"], "Answer two")          # reasoning_content is never kept

    def test_inline_think_tags_are_hidden_and_not_kept_in_history(self):
        FakeLLM.script = [{"content": "<think>hidden musings</think>\n\nVisible answer"}]
        a = self.make_agent("--hide-thinking")
        out = self.run_capture(a, "q")
        self.assertNotIn("hidden musings", out)
        self.assertIn("Visible answer", out)
        self.assertEqual(a.msgs[-1]["content"], "Visible answer")
        FakeLLM.script = [{"content": "<think>shown musings</think>\n\nVisible again"}]
        out = self.run_capture(self.make_agent(), "q")
        self.assertIn("shown musings", out)                             # not hidden: still printed ...
        a2 = self.make_agent()
        FakeLLM.script = [{"content": "<think>x</think>Y"}]
        a2.run_turn("q")
        self.assertEqual(a2.msgs[-1]["content"], "Y")                   # ... but never stored

    def test_model_writes_runs_and_discards_a_script(self):
        FakeLLM.script = [{"tool": ("run_script", {"name": "fill", "reason": "generate data", "code":
                                                   "open('data.json', 'w').write('{\"a\": }')\nprint('written')"})},
                          {"content": "done"},
                          {"tool": ("edit_file", {"path": "data.json", "old": "{\"a\": }", "new": "{\"a\": 1}"})},
                          {"content": "fixed"}]
        a = self.make_agent("--scripts", "auto")
        a.tools.scripts = mh.ScriptRunner(a.tools, 20, "scripts", lambda t, c: True, inform=print)
        out = self.run_capture(a, "create data.json with a script")
        self.assertIn("[script] finished", out)                                # the user is told
        self.assertIn("written", [m["content"] for m in a.msgs if m["role"] == "tool"][0])
        self.assertEqual((self.root / "data.json").read_text(), '{"a": 1}')    # script output was syntax-checked
        self.assertFalse((self.root / "scripts").exists())                     # temporary: nothing left behind
        self.assertIn("[check] problems found", out)
        self.assertIn("run_script", [t["function"]["name"] for t in FakeLLM.requests[0]["tools"]])

    def test_harness_suggests_a_script_for_one_by_one_work_once(self):
        for i in range(6):
            (self.root / ("f%d.txt" % i)).write_text("old\n")
        FakeLLM.script = [{"tool": ("edit_file", {"path": "f%d.txt" % i, "old": "old", "new": "new"})}
                          for i in range(6)] + [{"content": "all done"}]
        a = self.make_agent("-y", "--scripts", "ask")
        a.tools.scripts = mh.ScriptRunner(a.tools, 20, confirm=lambda *x: True)
        out = self.run_capture(a, "change old to new in all files")
        results = [m["content"] for m in a.msgs if m["role"] == "tool"]
        hinted = [i for i, r in enumerate(results) if "Hint from the harness" in r]
        self.assertEqual(hinted, [3])                                          # 4th distinct file, only once
        self.assertEqual(out.count("[hint]"), 1)                               # and the user is told as well
        self.assertIn("run_script", results[3])

    def test_no_script_hint_when_scripts_are_off_or_a_script_was_used(self):
        for i in range(5):
            (self.root / ("g%d.txt" % i)).write_text("old\n")
        edits = [{"tool": ("edit_file", {"path": "g%d.txt" % i, "old": "old", "new": "new"})} for i in range(5)]
        FakeLLM.script = list(edits) + [{"content": "done"}]
        a = self.make_agent("-y", "--scripts", "off")
        out = self.run_capture(a, "edit")
        self.assertNotIn("Hint from the harness", "\n".join(m["content"] for m in a.msgs if m["role"] == "tool"))
        self.assertNotIn("[hint]", out)
        for i in range(5):
            (self.root / ("g%d.txt" % i)).write_text("old\n")
        FakeLLM.requests = []
        FakeLLM.script = [{"tool": ("run_script", {"reason": "bulk", "code": "print(1)"})}] + edits + \
            [{"content": "done"}]
        a = self.make_agent("-y", "--scripts", "ask")
        a.tools.scripts = mh.ScriptRunner(a.tools, 20, confirm=lambda *x: True)
        out = self.run_capture(a, "edit")
        self.assertNotIn("[hint]", out)                                        # a script was already used

    def test_prompt_states_when_a_script_is_and_is_not_sensible(self):
        sysmsg = mh.Agent(mh.parse_args(["--scripts", "ask"]), None, self.tools, 4096).system()
        self.assertIn("same for many files", sysmsg)
        self.assertIn("Not for 1-3 edits", sysmsg)
        self.assertIn("short reason", sysmsg)

    def test_measure_base(self):
        a = mh.Agent(mh.parse_args(["--dir", str(self.root)]), mh.Client(self.url), self.tools, 2048)
        self.assertEqual(a.measure_base(), 100)               # fake server reports 100 prompt tokens
        self.assertTrue(a.base_exact)
        self.assertEqual(FakeLLM.requests[-1]["max_tokens"], 1)
        self.assertIn("tools", FakeLLM.requests[-1])
        self.assertEqual(a.used, 100)
        self.assertTrue(1.5 <= a.ratio <= 6.0)
        self.assertIn("uses 100/2048 tokens (4%)", a.base_text())
        a.msgs.append({"role": "user", "content": "x"})
        a.clear()
        self.assertEqual(a.used, 100)                         # back to the baseline

    def test_measure_base_falls_back_to_estimate(self):
        a = mh.Agent(mh.parse_args(["--dir", str(self.root)]), mh.Client("http://127.0.0.1:1/v1"), self.tools, 2048)
        self.assertGreater(a.measure_base(), 200)
        self.assertFalse(a.base_exact)
        self.assertIn("uses ~", a.base_text())

    def test_tool_loop_text(self):
        (self.root / "n.txt").write_text("abc\n")
        FakeLLM.script = [{"content": 'TOOL: {"name": "read_file", "arguments": {"path": "n.txt"}}'},
                          {"content": "fertig"}]
        a = mh.Agent(mh.parse_args(["--dir", str(self.root), "--protocol", "text"]),
                     mh.Client(self.url), self.tools, 2048)
        a.run_turn("read it")
        self.assertIn("abc", FakeLLM.requests[1]["messages"][-1]["content"])
        self.assertNotIn("tools", FakeLLM.requests[0])


class ConfigTests(Base):
    def write_ini(self, text):
        path = self.root / "miniharness.ini"
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_precedence_and_relative_dir(self):
        ini = self.write_ini("[harness]\ndir = work\nctx = 3000\nprotocol = text\nauto_approve = true\n")
        a = mh.parse_args(["--config", ini])
        self.assertEqual((a.ctx, a.protocol, a.yes), (3000, "text", True))
        self.assertEqual(Path(a.dir), self.root.resolve() / "work")
        self.assertEqual(mh.parse_args(["--config", ini, "--ctx", "999"]).ctx, 999)

    def test_server_command(self):
        def cmd(body, ctx=4096, proto="native", url=""):
            conf = mh.Config(Path(self.write_ini(body)))
            return mh.server_command(mh.server_settings(conf, url, ctx, proto))
        argv, env = cmd("[server]\nstart = true\nmodel = m.gguf\nargs = --n-gpu-layers 99\n", ctx=8192)
        self.assertEqual(argv, ["llama-server", "-m", "m.gguf", "-c", "8192", "--host", "127.0.0.1",
                                "--port", "8080", "--jinja", "-np", "1", "--n-gpu-layers", "99"])
        argv, _ = cmd("[server]\nstart = true\nhf_repo = a/b\n", proto="text", url="http://x:9000/v1")
        self.assertIn("-hf", argv)
        self.assertNotIn("--jinja", argv)
        self.assertEqual(argv[argv.index("--port") + 1], "9000")
        argv, env = cmd("[server]\nstart = true\ntype = ollama\nhost = 0.0.0.0\n", ctx=6000)
        self.assertEqual(argv, ["ollama", "serve"])
        self.assertEqual(env, {"OLLAMA_HOST": "0.0.0.0:11434", "OLLAMA_CONTEXT_LENGTH": "6000"})
        argv, _ = cmd("[server]\nstart = true\ntype = custom\ncommand = srv --p {port} -c {ctx}\n")
        self.assertEqual(argv, ["srv", "--p", "8080", "-c", "4096"])
        self.assertIsNone(mh.server_settings(mh.Config(Path(self.write_ini("[server]\nstart = false\n"))),
                                             "", 1, "native"))

    def test_vllm_command(self):
        def cmd(body, proto="native"):
            conf = mh.Config(Path(self.write_ini(body)))
            return mh.server_command(mh.server_settings(conf, "", 8192, proto))[0]
        a = cmd("[server]\nstart = true\ntype = vllm\nmodel = Qwen/Qwen2.5-7B-Instruct\n"
                "args = --gpu-memory-utilization 0.85\n")
        self.assertEqual(a, ["vllm", "serve", "Qwen/Qwen2.5-7B-Instruct", "--host", "127.0.0.1", "--port", "8000",
                             "--max-model-len", "8192", "--enable-auto-tool-choice", "--tool-call-parser",
                             "hermes", "--gpu-memory-utilization", "0.85"])
        a = cmd("[server]\nstart = true\ntype = vllm\nmodel = m\ncommand = wsl vllm\n", proto="text")
        self.assertEqual(a[:3], ["wsl", "vllm", "serve"])
        self.assertNotIn("--enable-auto-tool-choice", a)
        a = cmd("[server]\nstart = true\ntype = vllm\nmodel = m\ntool_parser = llama3_json\n")
        self.assertEqual(a[a.index("--tool-call-parser") + 1], "llama3_json")

    def test_start_and_stop_server(self):
        import socket
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        script = self.root / "fake_server.py"
        script.write_text("import sys, json\nfrom http.server import HTTPServer, BaseHTTPRequestHandler\n"
                          "class H(BaseHTTPRequestHandler):\n"
                          "    def do_GET(self):\n"
                          "        self.send_response(200); self.end_headers()\n"
                          "        self.wfile.write(json.dumps({'data': [{'id': 'm'}]}).encode())\n"
                          "    def log_message(self, *a): pass\n"
                          "HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever()\n")
        conf = mh.Config(Path(self.write_ini("[server]\nstart = true\ntype = custom\ncommand = \"%s\" \"%s\" {port}\n"
                                             "timeout = 30\nlog = srv.log\n" % (sys.executable, script))))
        srv = mh.ServerProc(mh.server_settings(conf, "", 4096, "native"))
        srv.c["port"] = port
        srv.c["command"] = '"%s" "%s" %d' % (sys.executable, script, port)
        client = mh.Client("http://127.0.0.1:%d/v1" % port)
        self.addCleanup(srv.stop)
        srv.ensure(client)
        self.assertEqual(client.pick_model(), "m")
        self.assertTrue(srv.listening())
        srv.stop()
        self.assertFalse(srv.listening())


class HardwareTests(Base):
    def test_parsing(self):
        g = mh.parse_nvidia("NVIDIA RTX 4070, 1024, 12282, 37\nbroken line\n")
        self.assertEqual(g, [{"name": "NVIDIA RTX 4070", "used": 1024.0, "total": 12282.0, "util": 37.0}])
        info = mh.offload_info("offloaded 0/33 layers to GPU\noffloaded 33/33 layers to GPU\n"
                               "using device CUDA0 (NVIDIA RTX 4070) - 11000 MiB free")
        self.assertIn("offloaded 33/33 layers to GPU", info)
        self.assertIn("CUDA0", info)

    def test_gpu_and_thread_flags(self):
        def cmd(body, **kw):
            conf = mh.Config(Path(self._ini(body)))
            return mh.server_command(mh.server_settings(conf, "", 4096, "native"))[0]
        a = cmd("[server]\nstart = true\nmodel = m.gguf\ngpu_layers = all\nthreads = 6\n")
        self.assertEqual(a[a.index("-ngl") + 1], "999")
        self.assertEqual(a[a.index("-t") + 1], "6")
        self.assertEqual(cmd("[server]\nstart = true\nmodel = m.gguf\ngpu_layers = 0\n")[-2:], ["-ngl", "0"])
        a = cmd("[server]\nstart = true\nmodel = m.gguf\ngpu_layers = 5\nargs = -ngl 20\n")
        self.assertEqual(a.count("-ngl"), 1)       # explicit args win
        self.assertNotIn("-ngl", cmd("[server]\nstart = true\nmodel = m.gguf\n"))

    def _ini(self, body):
        path = self.root / "miniharness.ini"
        path.write_text(body, encoding="utf-8")
        return str(path)

    @unittest.skipIf(os.name == "nt", "uses a shell script as fake nvidia-smi")
    def test_monitor_with_fake_nvidia_smi(self):
        exe = self.root / "nvidia-smi"
        exe.write_text("#!/bin/sh\necho 'Fake GPU, 2048, 8192, 66'\n")
        exe.chmod(0o755)
        old = os.environ["PATH"]
        os.environ["PATH"] = str(self.root) + os.pathsep + old
        self.addCleanup(os.environ.__setitem__, "PATH", old)
        mon = mh.HwMonitor()
        self.assertEqual(len(mon.gpus), 1)
        mon.start()
        out = mon.stop()
        self.assertIn("GPU 66% peak, VRAM 2.0/8.0 GB", out)
        self.assertTrue(any("Fake GPU" in ln for ln in mon.describe()))


class MentionTests(Base):
    def setUp(self):
        super().setUp()
        (self.root / "src").mkdir()
        (self.root / "src" / "main.py").write_text("print('hi')\n")
        (self.root / "notes.txt").write_text("\n".join("n%d" % i for i in range(300)))
        (self.root / "my file.md").write_text("spaced\n")
        (self.root / "logo.png").write_bytes(b"\x89PNG")
        (self.root / ".git").mkdir()
        (self.root / ".git" / "config").write_text("x")
        self.files = mh.project_files(self.tools)

    def answers(self, *a):
        it = iter(a)
        self.asked_prompts = []
        return lambda prompt: self.asked_prompts.append(prompt) or next(it)

    def test_listing_and_ranking(self):
        self.assertEqual(sorted(self.files), ["my file.md", "notes.txt", "src/main.py"])
        self.assertEqual(mh.find_files(self.files, "main")[0], "src/main.py")
        self.assertEqual(mh.find_files(self.files, "NOTES.TXT"), ["notes.txt"])
        self.assertEqual(mh.find_files(self.files, "zzz"), [])

    def test_exact_mention_and_dir_and_spaces(self):
        text, rels = mh.expand_mentions('explain @src/main.py and @"my file.md" and @src',
                                        self.tools, self.files, None)
        self.assertEqual(text, 'explain src/main.py and "my file.md" and src')
        self.assertEqual(rels, ["src/main.py", "my file.md", "src"])

    def test_picker_by_number_and_filter(self):
        text, rels = mh.expand_mentions("look at @", self.tools, self.files, self.answers("main", "1"))
        self.assertEqual((text, rels), ("look at src/main.py", ["src/main.py"]))   # "main" filtered to 1 hit
        text, rels = mh.expand_mentions("see @", self.tools, self.files, self.answers("1 3"))
        self.assertEqual(len(rels), 2)
        text, rels = mh.expand_mentions("hi @", self.tools, self.files, self.answers(""))
        self.assertEqual((text, rels), ("hi @", []))                               # cancelled: unchanged

    def test_unknown_mention_stays_text(self):
        for ask in (None, self.answers()):
            text, rels = mh.expand_mentions("ping @someone and mail a@b.de", self.tools, self.files, ask)
            self.assertEqual((text, rels), ("ping @someone and mail a@b.de", []))

    def test_sandbox_and_attach_limits(self):
        text, rels = mh.expand_mentions("@../secret", self.tools, self.files, None)
        self.assertEqual(rels, [])
        out = mh.attach_text(self.tools, ["notes.txt", "src", "missing.txt"], 900)
        self.assertIn("### notes.txt", out)
        self.assertIn("start_line=", out)                  # big file is cut with a continue hint
        self.assertIn("main.py", out)                      # folder -> listing
        self.assertIn("ERROR: no such file", out)
        self.assertLess(len(out), 1800)


class TimerTests(Base):
    def test_ticker_live_line_and_pause(self):
        buf = io.StringIO()
        tk = mh.Ticker(live=True)
        with contextlib.redirect_stdout(buf):
            tk.start()
            tk.phase("waiting for model")
            time.sleep(0.45)
            tk.pause()
            time.sleep(0.3)             # user thinking: must not count
            tk.resume()
            tk.phase("")
            secs = tk.stop()
        out = buf.getvalue()
        self.assertIn("waiting for model", out)
        self.assertTrue(out.endswith("\r\033[K"))        # line erased again
        self.assertTrue(0.4 < secs < 0.7, secs)

    def test_ticker_silent_without_tty(self):
        buf = io.StringIO()
        tk = mh.Ticker(live=False)
        with contextlib.redirect_stdout(buf):
            tk.start()
            tk.phase("waiting for model")
            time.sleep(0.3)
            tk.stop()
        self.assertEqual(buf.getvalue(), "")

    def test_fmt_and_perf(self):
        self.assertEqual(mh.fmt_secs(3.14), "3.1s")
        self.assertEqual(mh.fmt_secs(125), "2m 05s")


class FooterTests(unittest.TestCase):
    def test_footer_draws_on_last_line_and_cleans_up(self):
        from unittest import mock
        buf = io.StringIO()
        f = mh.Footer()
        f.on, f.size, f.text_fn = True, (80, 24), lambda: " 1.0s  generating"
        with contextlib.redirect_stdout(buf), mock.patch("shutil.get_terminal_size", return_value=(80, 24)):
            f.draw()
            first = buf.getvalue()
            f.disable()
        self.assertIn("\033[1;23r", first)                   # scroll region above the bar, set on every draw
        self.assertIn("\033[24;1H", first)                  # bar on the last row
        self.assertIn("1.0s  generating", first)
        self.assertTrue(first.endswith("\0338"))            # cursor restored
        self.assertIn("\033[r", buf.getvalue()[len(first):])  # scroll region reset on exit
        self.assertFalse(f.on)

    def test_footer_resize_repaints_with_new_region(self):
        from unittest import mock
        buf = io.StringIO()
        f = mh.Footer()
        f.on, f.size, f.text_fn = True, (80, 24), lambda: " bar"
        with contextlib.redirect_stdout(buf), mock.patch("shutil.get_terminal_size", return_value=(120, 40)):
            f.reflow()
        out = buf.getvalue()
        self.assertTrue(out.startswith("\n\033[1A"))         # cursor moved off the last row first
        self.assertIn("\033[1;39r", out)                    # region for the new height
        self.assertIn("\033[40;1H", out)                    # bar moved to the new last row
        self.assertEqual(f.size, (120, 40))
        f.on = False

    def test_footer_disabled_without_tty(self):
        self.assertFalse(mh.Footer().enable(lambda: ""))

    def test_ticker_footer_label_follows_stream(self):
        f = mh.Footer()
        tk = mh.Ticker(footer=f)
        tk.start()
        tk.phase("waiting for model")
        for _ in range(5):
            tk.chunk()
        self.assertEqual(tk.label, "generating")
        self.assertEqual(tk.chunks, 5)
        tk.stop()


class BannerTests(unittest.TestCase):
    def test_banner_is_ascii_and_fits(self):
        wide = mh.banner_text(100)
        self.assertTrue(wide.isascii())
        self.assertIn("for local LLM", wide)
        self.assertIn("|_|  |_|_|_| |_|_|_| |_|", wide)             # last logo row
        self.assertLessEqual(max(len(ln) for ln in wide.split("\n")), 100)
        self.assertEqual(mh.banner_text(30), "MiniHarness - for local LLM\n")    # narrow terminal
        self.assertTrue(mh.banner_text(100, color=True).startswith("\033[1;36m"))

    def test_banner_only_on_terminal(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mh.show_banner()
        self.assertEqual(buf.getvalue(), "")                        # not a tty: nothing, no clear codes


class InitWizardTests(Base):
    def parse(self, text):
        path = self.root / "miniharness.ini"
        path.write_text(text, encoding="utf-8")
        return mh.Config(path)

    def test_every_environment_yields_a_valid_prefilled_config(self):
        for env, kind, port in (("llama.cpp", "llama.cpp", 8080), ("ollama", "ollama", 11434),
                                ("vllm", "vllm", 8000)):
            text, notes = mh.build_config(env)
            conf = self.parse(text)
            srv = mh.server_settings(conf, "", int(conf.h["ctx"]), "native")
            self.assertEqual((srv["type"], srv["port"]), (kind, port), env)
            self.assertTrue(mh.server_command(srv)[0], env)             # command can be built as-is
            self.assertIn("[server]", text)
            self.assertIn("# Created by `miniharness --init` for", text)
            self.assertTrue(notes)
        self.assertIn("-m", mh.server_command(mh.server_settings(
            self.parse(mh.build_config("llama.cpp")[0]), "", 8192, "native"))[0])

    def test_existing_server_asks_for_url_and_starts_nothing(self):
        text, notes = mh.build_config("other", ask=lambda prompt: "http://10.0.0.5:1234/v1")
        conf = self.parse(text)
        self.assertEqual(conf.h["url"], "http://10.0.0.5:1234/v1")
        self.assertNotIn("ctx", conf.h)                                  # empty: read from the server
        self.assertIsNone(mh.server_settings(conf, "", 4096, "native"))  # start = false
        text, _ = mh.build_config("other", ask=None, url="http://x:1/v1")
        self.assertEqual(self.parse(text).h["url"], "http://x:1/v1")

    def test_choose_environment(self):
        answers = iter(["nonsense", "3"])
        self.assertEqual(mh.choose_environment("", lambda p: next(answers)), "vllm")
        self.assertEqual(mh.choose_environment("", lambda p: ""), "llama.cpp")        # Enter = default
        self.assertEqual(mh.choose_environment("Ollama", None), "ollama")             # from the command line
        self.assertEqual(mh.choose_environment("lmstudio", None), "other")
        with self.assertRaises(SystemExit):
            mh.choose_environment("nope", None)

    def test_detection(self):
        (self.root / "models").mkdir()
        (self.root / "models" / "b.gguf").write_text("x")
        (self.root / "models" / "a.gguf").write_text("x")
        self.assertEqual(mh.find_gguf([self.root, self.root / "models"]), str(self.root / "models" / "a.gguf"))
        self.assertEqual(mh.find_gguf([self.root / "nothing"]), "")
        text = mh.render_template({("server", "model"): "x.gguf", ("harness", "ctx"): "2048"})
        conf = self.parse(text)
        self.assertEqual((conf.s["model"], conf.h["ctx"]), ("x.gguf", "2048"))
        self.assertIn("# Folder the model may read and edit.", text)               # comments survive


if __name__ == "__main__":
    unittest.main()
