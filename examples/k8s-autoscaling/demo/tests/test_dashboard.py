"""scripts/dashboard.py: the measuring commands' lines are kept unchanged, and
`make dashboard ROW=n` prints, per row, exactly the lines the room page's paste
box reads.

The fixtures in fixtures/dashboard/ are real command output from two walks:
w3 is the 1-team walk of 2026-11-23 (sample-slemify v0.3.0), t1 is team 1 of
the five-team walk of 2026-11-21. The key test runs the content repo's own
parser (scoreboard/web/parse.js, with node) over each row's block and checks
the cells against facts/runs.yaml. Point SCOREBOARD_CONTENT_DIR at a checkout
of the content repo (default: a sibling folder of this repository named
build-multi-agent-ai-system-eks-cpu-inference); without it, or without node,
those tests are skipped.
"""
import ast
import http.server
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

import yaml

from tests import _path

DEMO = _path.DEMO_DIR
SCRIPT = os.path.join(DEMO, "scripts", "dashboard.py")
FIX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "dashboard")
REPO_ROOT = os.path.abspath(os.path.join(DEMO, "..", "..", ".."))
CONTENT = os.environ.get("SCOREBOARD_CONTENT_DIR") or os.path.join(
    os.path.dirname(REPO_ROOT), "build-multi-agent-ai-system-eks-cpu-inference")
PARSE_JS = os.path.join(CONTENT, "scoreboard", "web", "parse.js")
DEFN = os.path.join(CONTENT, "scoreboard", "definition.json")
RUNS = os.path.join(CONTENT, "facts", "runs.yaml")
HAVE_PARSER = os.path.exists(PARSE_JS) and shutil.which("node") is not None
# The make to run; TEST_MAKE overrides it (for example "arch -arm64 make" on a
# Mac whose Python runs under Rosetta).
MAKE = shlex.split(os.environ.get("TEST_MAKE", "make"))


def make_works():
    try:
        return subprocess.run(MAKE + ["--version"], capture_output=True, timeout=30).returncode == 0
    except OSError:
        return False

ROW_CONFIG = {
    "0": {"triage": "off", "embed": "bedrock", "rerank": "off", "analyst": "llm", "gate": "off"},
    "1": {"triage": "classifier", "embed": "bedrock", "rerank": "off", "analyst": "llm", "gate": "off"},
    "2": {"triage": "classifier", "embed": "slemify", "rerank": "on", "analyst": "llm", "gate": "off"},
    "4": {"triage": "classifier", "embed": "slemify", "rerank": "on", "analyst": "slm", "gate": "llm"},
    "5": {"triage": "classifier", "embed": "slemify", "rerank": "on", "analyst": "slm", "gate": "decision"},
}
COST_RE = re.compile(r"^(\d+) Bedrock calls, (\S+) USD, (\S+) s(?:, by purpose: (\{.*\}))?$")
FIRST_RE = re.compile(r"^first-pass rate: (\S+) \((\d+)/(\d+) small-model drafts accepted first time\)$")


def fx(run, name):
    with open(os.path.join(FIX, run, name), encoding="utf-8") as f:
        return f.read()


def cost_event(line):
    """The orchestrator's cost event behind a printed cost line. A line printed
    without by purpose (the module 1 loop) gets the module 0 split: the
    frontier call plus the embedding call at $0."""
    n, usd, secs, purposes = COST_RE.match(line.strip()).groups()
    usd = ast.literal_eval(usd)
    by = ast.literal_eval(purposes) if purposes else ({"analyst": usd, "embed": 0.0} if int(n) else {})
    return {"type": "cost", "bedrock_calls": int(n), "usd": usd,
            "total_ms": float(secs) * 1000, "by_purpose": by}


def stats_for(counters_text, steps):
    first, outcomes = counters_text.strip().splitlines()
    rate, a, b = FIRST_RE.match(first).groups()
    return {"steps": steps, "slm_first_pass_rate": ast.literal_eval(rate),
            "slm_first_pass": int(a), "slm_first_checks": int(b),
            "outcomes": ast.literal_eval(outcomes[len("outcomes: "):])}


class FakeOrchestrator:
    """/stats and the SSE /query on localhost, answering from a fixture."""

    def __init__(self):
        self.stats, self.event = {}, {}
        owner = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = json.dumps(owner.stats).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"type": "step", "name": "x"}\n\n')
                self.wfile.write(("data: " + json.dumps(owner.event) + "\n\n").encode())

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class Store(unittest.TestCase):
    """Each test gets its own store file and fake orchestrator."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = os.path.join(self.tmp, "dashboard-results.jsonl")
        self.orch = FakeOrchestrator()
        self.addCleanup(self.orch.close)
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def dash(self, *args, cwd=None, env=None):
        e = dict(os.environ, DASHBOARD_FILE=self.store, ORCHESTRATOR_URL=self.orch.url)
        e.update(env or {})
        return subprocess.run([sys.executable, SCRIPT, *args], capture_output=True,
                              text=True, cwd=cwd or self.tmp, env=e, timeout=60)

    def run_cmd(self, run, name, code=0):
        """`make <target>` through the wrapper: the fixture is the command's output."""
        path = os.path.join(FIX, run, name)
        cmd = [sys.executable, "-c", f"import sys; sys.stdout.write(open({path!r}).read()); sys.exit({code})"]
        r = self.dash("run", *cmd)
        self.assertEqual(r.returncode, code)
        self.assertEqual(r.stdout, " ".join(cmd) + "\n" + fx(run, name), "output must pass through unchanged")
        return r

    def cost(self, run, row, q):
        line = fx(run, f"m{row}-cost-{q}.txt").strip()
        self.orch.stats = {"steps": ROW_CONFIG[row]}
        self.orch.event = cost_event(line)
        r = self.dash("cost", q)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout.strip(), line

    def counters(self, run, row, name=None):
        text = fx(run, name or f"m{row}-counters.txt")
        self.orch.stats = stats_for(text, ROW_CONFIG[row])
        r = self.dash("counters")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout, text, "make counters prints the page's counters lines")

    def walk(self, run):
        """Every measuring command of one walk, in page order."""
        self.cost(run, "0", "minvalues")
        self.cost(run, "0", "dentist")
        self.run_cmd(run, "m0-eval.txt")
        self.run_cmd(run, "m1-triage-acc-llm.txt")
        self.run_cmd(run, "m1-triage-acc-classifier.txt")
        self.run_cmd(run, "m1-bench-triage.txt")
        self.cost(run, "1", "minvalues")
        self.cost(run, "1", "dentist")
        self.run_cmd(run, "m2-recall.txt")
        self.cost(run, "2", "minvalues")
        self.run_cmd(run, "m3-eval-incluster.txt")
        self.run_cmd(run, "m4-eval-incluster.txt")
        self.counters(run, "4")
        self.run_cmd(run, "m5-eval-incluster.txt")
        self.counters(run, "5")

    def show(self, row):
        r = self.dash("show", row)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout


def parse(text, row):
    js = ("const fs=require('fs');const {parsePaste}=require(process.argv[1]);"
          "const d=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));"
          "process.stdout.write(JSON.stringify(parsePaste(fs.readFileSync(0,'utf8'),process.argv[3],{},d)));")
    out = subprocess.run(["node", "-e", js, PARSE_JS, DEFN, row], input=text,
                         capture_output=True, text=True, check=True, timeout=60).stdout
    return json.loads(out)


# The cells each walk's blocks must fill. Values the runs.yaml record holds are
# checked against it too (see test_cells_match_runs_yaml).
EXPECTED = {
    "w3": {
        "0": {"quality": 8, "usd": 0.0198, "latency_s": 9.6, "calls": 1, "offtopic_calls": 1},
        "1": {"acc_frontier": 42, "acc_classifier": 41, "classifier_pod_usd": 0.087,
              "triage_breakeven": 27, "calls": 1, "offtopic_calls": 0},
        "2": {"calls": 1, "recall_hosted": 0.49, "recall_tuned": 0.43, "recall_rerank": 0.65},
        "3": {"quality": 8, "usd": 0, "latency_s": 43.4, "calls": 0},
        "4": {"quality": 8, "usd": 0.019, "latency_s": 13.0, "first_pass_pct": 86.67, "calls": 1},
        "5": {"quality": 8, "usd": 0.0122, "latency_s": 22.9, "first_pass_pct": 41.18, "calls": 0},
    },
    "t1": {
        "0": {"quality": 8, "usd": 0.0188, "latency_s": 9.2, "calls": 1, "offtopic_calls": 1},
        "1": {"acc_frontier": 42, "acc_classifier": 41, "classifier_pod_usd": 0.087,
              "triage_breakeven": 27, "calls": 1, "offtopic_calls": 0},
        "2": {"calls": 1, "recall_hosted": 0.48, "recall_tuned": 0.48, "recall_rerank": 0.66},
        "3": {"quality": 8, "usd": 0, "latency_s": 43.1, "calls": 0},
        "4": {"quality": 8, "usd": 0.0144, "latency_s": 13.0, "first_pass_pct": 100, "calls": 1},
        "5": {"quality": 8, "usd": 0.0087, "latency_s": 28.3, "first_pass_pct": 62.5, "calls": 0},
    },
}
# runs.yaml metric -> (row, cell). first_pass is recorded to one decimal.
RUNS_CELLS = {
    "recall2_hosted": ("2", "recall_hosted"), "recall2_tuned": ("2", "recall_tuned"),
    "recall2_rerank": ("2", "recall_rerank"),
    "triage_acc_frontier": ("1", "acc_frontier"), "triage_acc_classifier": ("1", "acc_classifier"),
    "first_pass_row4": ("4", "first_pass_pct"), "first_pass_row5": ("5", "first_pass_pct"),
    "row4_usd": ("4", "usd"), "row5_usd": ("5", "usd"), "row4_p50_s": ("4", "latency_s"),
    "row5_p50_s": ("5", "latency_s"), "row3_quality": ("3", "quality"),
    "row4_quality": ("4", "quality"), "row5_quality": ("5", "quality"),
}


class CostAndCounters(Store):
    def test_make_cost_prints_the_pages_cost_line(self):
        # Module 0 and module 2 print the minValues line with by purpose, and
        # module 0 prints the dentist line without it, as make cost does.
        for run, row, q in [("w3", "0", "minvalues"), ("w3", "0", "dentist"), ("w3", "2", "minvalues"),
                            ("t1", "0", "minvalues"), ("t1", "0", "dentist"), ("t1", "2", "minvalues"),
                            ("w3", "1", "dentist"), ("t1", "1", "dentist")]:
            printed, page = self.cost(run, row, q)
            self.assertEqual(printed, page, (run, row, q))

    def test_make_cost_module_1_minvalues_has_by_purpose(self):
        # The module 1 loop printed no by purpose; make cost prints module 0's form.
        printed, page = self.cost("w3", "1", "minvalues")
        self.assertEqual(page, "2 Bedrock calls, 0.028323 USD, 11.0 s")
        self.assertEqual(printed, page + ", by purpose: {'analyst': 0.028323, 'embed': 0.0}")

    def test_make_cost_rejects_an_unknown_question(self):
        r = self.dash("cost", "weather")
        self.assertEqual(r.returncode, 2)
        self.assertIn("Q=minvalues|dentist", r.stderr)


class Wrapper(Store):
    def test_exit_status_passes_through(self):
        self.run_cmd("w3", "m0-eval.txt", code=3)
        # The line is still kept: the attendee could paste it from the terminal too.
        self.assertIn("=== Scoreboard [triage=off", self.show("0"))

    def test_only_the_final_eval_line_of_a_run_is_kept(self):
        # After a dropped stream, run-eval-incluster.sh prints the result lines again.
        line = fx("t1", "m4-eval-incluster.txt")
        twice = line + "=== Log stream ended before the Job did; waiting for the Job to finish ===\n" + line
        path = os.path.join(self.tmp, "twice.txt")
        with open(path, "w") as f:
            f.write(twice)
        self.dash("run", sys.executable, "-c", f"import sys; sys.stdout.write(open({path!r}).read())")
        self.assertEqual(self.show("4").count("=== Scoreboard ["), 1)


@unittest.skipUnless(HAVE_PARSER, f"needs node and the content repo at {CONTENT}")
class Rows(Store):
    def test_each_row_block_fills_the_walks_cells(self):
        for run in ("w3", "t1"):
            with self.subTest(run=run):
                self.setUp()
                self.walk(run)
                for row, want in EXPECTED[run].items():
                    out = self.show(row)
                    self.assertTrue(out.splitlines()[0].endswith(": complete ==="), out)
                    got = parse(out, row)
                    self.assertEqual(got["refused"], [], (run, row, out))
                    self.assertEqual(set(got["fills"]), set(want), (run, row))
                    for k, v in want.items():
                        self.assertAlmostEqual(got["fills"][k], v, places=6, msg=(run, row, k))

    def test_cells_match_runs_yaml(self):
        with open(RUNS, encoding="utf-8") as f:
            runs = {r["id"]: r["metrics"] for r in yaml.safe_load(f)["runs"]}
        for run, rid in (("w3", "W3"), ("t1", "T1")):
            with self.subTest(run=run):
                self.setUp()
                self.walk(run)
                fills = {row: parse(self.show(row), row)["fills"] for row in "012345"}
                checked = 0
                for metric, (row, cell) in RUNS_CELLS.items():
                    if metric in runs[rid]:
                        self.assertAlmostEqual(fills[row][cell], runs[rid][metric], delta=0.05,
                                               msg=(rid, metric))
                        checked += 1
                self.assertGreaterEqual(checked, 12)

    def test_missing_lines_fill_nothing(self):
        for row in "012345":
            out = self.show(row)
            got = parse(out, row)
            self.assertEqual(got, {"fills": {}, "notes": [], "refused": []}, out)


class Dashboard(Store):
    def test_missing_pieces_name_the_command(self):
        self.run_cmd("w3", "m1-triage-acc-classifier.txt")
        out = self.show("1")
        lines = out.splitlines()
        self.assertEqual(lines[0], "=== Dashboard row 1, Triage classifier on CPU: MISSING the frontier "
                                   "triage accuracy, the make bench-triage result, the minValues cost line, "
                                   "the dentist cost line ===")
        self.assertIn("MISSING the frontier triage accuracy: run TRIAGE=llm make triage-acc, "
                      "then run make dashboard ROW=1 again.", lines)
        self.assertIn("MISSING the make bench-triage result: run make bench-triage, "
                      "then run make dashboard ROW=1 again.", lines)
        self.assertIn("MISSING the minValues cost line: run make cost Q=minvalues, "
                      "then run make dashboard ROW=1 again.", lines)
        self.assertIn(next(x for x in fx("w3", "m1-triage-acc-classifier.txt").splitlines()
                           if x.startswith("=== Triage accuracy")), lines)

    def test_row_2_without_recall_is_missing(self):
        self.cost("w3", "2", "minvalues")
        out = self.show("2")
        self.assertEqual(out.splitlines(), [
            "=== Dashboard row 2, Retrieval models on CPU: MISSING the make recall table ===",
            fx("w3", "m2-cost-minvalues.txt").strip(),
            "MISSING the make recall table: run make recall, then run make dashboard ROW=2 again.",
        ])
        self.assertNotIn("optional", out)
        fills = parse(out, "2")["fills"]
        self.assertTrue(fills, "the cost block still fills its cells")
        self.assertFalse([c for c in fills if "recall" in c], fills)

    def test_row_2_with_recall_is_complete(self):
        self.cost("w3", "2", "minvalues")
        self.run_cmd("w3", "m2-recall.txt")
        out = self.show("2")
        self.assertTrue(out.startswith("=== Dashboard row 2, Retrieval models on CPU: complete ==="), out)
        self.assertNotIn("MISSING", out)
        self.assertIn("  row 2: 2 of 2 saved", self.dash("show").stdout)

    def test_rerun_replaces_the_older_line(self):
        self.run_cmd("t1", "m5-eval-incluster.txt")
        self.counters("t1", "5")
        self.run_cmd("t1", "m5t-eval-incluster.txt")
        self.counters("t1", "5", "m5t-counters.txt")
        out = self.show("5")
        self.assertEqual(out.count("=== Scoreboard ["), 1)
        self.assertIn("latency p50 14.1s", out)
        self.assertIn("first-pass rate: 0.6429", out)
        self.assertNotIn("first-pass rate: 0.625 ", out)

    def test_two_configurations_do_not_collide(self):
        self.cost("w3", "0", "minvalues")
        self.cost("w3", "1", "minvalues")
        self.cost("w3", "2", "minvalues")
        self.assertIn("0.025668 USD", self.show("0"))
        self.assertIn("0.028323 USD", self.show("1"))
        self.assertIn("0.024684 USD", self.show("2"))
        self.run_cmd("w3", "m4-eval-incluster.txt")
        self.run_cmd("w3", "m5-eval-incluster.txt")
        self.assertIn("gate=llm]", self.show("4"))
        self.assertNotIn("gate=decision]", self.show("4"))
        self.assertIn("gate=decision]", self.show("5"))

    def test_output_order_follows_the_page(self):
        self.walk("w3")
        out = self.show("1").splitlines()
        idx = [next(i for i, x in enumerate(out) if x.startswith(p)) for p in (
            "=== Triage accuracy [llm]", "=== Triage accuracy [classifier]", "=== Bench [triage",
            "    one pod at its", "  one classifier pod", "2 Bedrock calls", "0 Bedrock calls")]
        self.assertEqual(idx, sorted(idx))
        self.assertEqual(self.show("0").splitlines()[1:], [
            next(x for x in fx("w3", "m0-eval.txt").splitlines() if x.startswith("=== Scoreboard")),
            fx("w3", "m0-cost-minvalues.txt").strip(), fx("w3", "m0-cost-dentist.txt").strip()])
        self.assertEqual(self.show("4").splitlines()[1:], [
            next(x for x in fx("w3", "m4-eval-incluster.txt").splitlines() if x.startswith("=== Scoreboard")),
            *fx("w3", "m4-counters.txt").splitlines()])

    def test_invalid_row(self):
        for bad in ("6", "x", "-1"):
            r = self.dash("show", bad)
            self.assertEqual(r.returncode, 2)
            self.assertIn("ROW must be 0 to 5", r.stderr)

    def test_no_row_prints_usage_and_what_is_saved(self):
        self.walk("w3")
        r = self.dash("show")
        self.assertEqual(r.returncode, 0)
        self.assertIn("usage: make dashboard ROW=n", r.stdout)
        for row, n in zip("012345", (3, 5, 2, 1, 2, 2)):
            self.assertIn(f"  row {row}: {n} of {n} saved", r.stdout)


class StoreDamage(Store):
    def test_a_torn_last_line_does_not_swallow_the_next_record(self):
        with open(self.store, "w") as f:
            f.write('{"when": "x", "kind": "eval", "key"')
        printed, _ = self.cost("w3", "0", "dentist")
        self.assertIn(printed, self.dash("show", "0").stdout)
    def test_an_unreadable_store_prints_one_line(self):
        os.makedirs(self.store)
        r = self.dash("show", "0")
        self.assertEqual(r.returncode, 0)
        self.assertIn("could not read the saved results", r.stderr)
        self.assertNotIn("Traceback", r.stderr)
@unittest.skipUnless(make_works(), "needs a working make (set TEST_MAKE)")
class ShellSafety(Store):
    """Q and ROW reach dashboard.py as one argument, never as shell."""
    def test_a_shell_payload_is_rejected_and_does_not_run(self):
        marker = os.path.join(self.tmp, "ran")
        env = dict(os.environ, DASHBOARD_FILE=self.store, ORCHESTRATOR_URL=self.orch.url)
        for target, var, error in (("dashboard", "ROW", "ROW must be 0 to 5"),
                                   ("cost", "Q", "usage: make cost Q=minvalues|dentist")):
            # make expands $(...) itself, as an empty make variable, so that
            # value reaches the script empty; it must still run nothing.
            for value, rejected in ((f"0; touch {marker}", True), (f"minvalues; touch {marker}", True),
                                    (f"`touch {marker}`", True), ("*", True), (f"$(touch {marker})", False)):
                r = subprocess.run(MAKE + ["--no-print-directory", "-C", DEMO, target, f"{var}={value}"],
                                   env=env, capture_output=True, text=True, timeout=60)
                if rejected:
                    self.assertEqual(r.returncode, 2, (target, value, r.stdout, r.stderr))
                    self.assertIn(error, r.stderr, (target, value))
                self.assertFalse(os.path.exists(marker), f"make {target} {var}={value!r} ran the payload")
@unittest.skipUnless(make_works(), "needs a working make (set TEST_MAKE)")
class StoreLocation(Store):
    """The store sits next to the Makefile, whatever folder a command runs in."""

    def test_save_from_one_folder_and_read_from_another(self):
        demo = os.path.join(self.tmp, "k8s-autoscaling", "demo")
        os.makedirs(os.path.join(demo, "scripts"))
        shutil.copy(os.path.join(DEMO, "Makefile"), demo)
        shutil.copy(SCRIPT, os.path.join(demo, "scripts"))
        elsewhere = os.path.join(self.tmp, "elsewhere")
        os.makedirs(elsewhere)
        env = {k: v for k, v in os.environ.items() if k != "DASHBOARD_FILE"}
        path = os.path.join(FIX, "w3", "m3-eval-incluster.txt")
        cmd = [sys.executable, os.path.join(demo, "scripts", "dashboard.py"), "run",
               "cat", path]
        for _ in range(2):
            subprocess.run(cmd, cwd=elsewhere, env=env, check=True, capture_output=True)
        store = os.path.join(demo, "dashboard-results.jsonl")
        with open(store) as f:
            self.assertEqual(len([x for x in f if x.strip()]), 2, "a rerun appends; nothing is deleted")
        for args, cwd in ((MAKE + ["--no-print-directory", "-C", "k8s-autoscaling/demo"], self.tmp),
                          (MAKE + ["-C", demo], elsewhere), (MAKE, demo)):
            r = subprocess.run(args + ["dashboard", "ROW=3"], cwd=cwd, env=env,
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("=== Dashboard row 3, Analyst on CPU, unchecked: complete ===", r.stdout)
            self.assertIn("analyst=slm gate=off]: quality 8/8", r.stdout)


if __name__ == "__main__":
    unittest.main()
