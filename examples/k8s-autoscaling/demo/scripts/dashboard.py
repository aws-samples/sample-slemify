#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""Keep the lines each measuring command prints, and print them per scoreboard row.

Behind `make dashboard ROW=n`, `make cost Q=...`, `make counters`, and the
wrapper around make eval, eval-incluster, triage-acc, bench-triage and recall.

  dashboard.py run CMD...        run CMD, pass its output through unchanged and
                                 with its exit status, and save the lines the
                                 room page reads
  dashboard.py cost minvalues|dentist
                                 send the page's question, print its cost line
  dashboard.py counters          print the gate's first-pass counters
  dashboard.py show [ROW]        print one row's saved lines, or the usage

The store is one append-only file, dashboard-results.jsonl next to the
Makefile (override with DASHBOARD_FILE). Each record holds a kind, a key (the
step configuration, or the model for triage accuracy) and the raw lines. The
latest record for a kind and key wins; nothing is ever deleted. The printed
lines are the commands' own lines, so the page's paste box reads them as is.
"""
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STORE = os.environ.get("DASHBOARD_FILE") or os.path.join(os.path.dirname(HERE), "dashboard-results.jsonl")
ORCHESTRATOR_URL = os.environ.get("ORCHESTRATOR_URL", "http://localhost:8000")

# The two questions the pages send through the cost line.
QUESTIONS = {
    "minvalues": "What does minValues do in a Karpenter NodePool requirement, and what happens if it cannot be satisfied?",
    "dentist": "can someone move the 3pm standup, I have a dentist appointment",
}

SCOREBOARD_RE = re.compile(r"^=== Scoreboard \[([^\]]*)\]:")
ACC_RE = re.compile(r"^=== Triage accuracy \[(llm|classifier)\]:")
RECALL_HEAD_RE = re.compile(r"^\s*mode\s+recall@2\b")


# ---- the store -------------------------------------------------------------

def config_key(steps: dict) -> str:
    """The step configuration as the eval's Scoreboard line prints it."""
    return " ".join(f"{k}={v}" for k, v in steps.items())


def save(kind: str, key: str, lines: list) -> None:
    rec = {"when": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, "key": key, "lines": lines}
    try:
        with open(STORE, "a", encoding="utf-8") as f:
            # The leading newline ends a line an earlier write left cut off,
            # so that torn line cannot swallow this record.
            f.write("\n" + json.dumps(rec) + "\n")
    except OSError as e:
        print(f"(could not save this result for make dashboard: {e})", file=sys.stderr)


def load() -> dict:
    """{(kind, key): record}, the latest record for each kind and key."""
    latest = {}
    try:
        with open(STORE, encoding="utf-8") as f:
            for n, raw in enumerate(f):
                if not raw.strip():
                    continue
                try:
                    rec = json.loads(raw)
                    rec["_n"] = n
                    latest[(rec["kind"], rec["key"])] = rec
                except (ValueError, KeyError, TypeError):
                    continue
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f"(could not read the saved results for make dashboard: {e})", file=sys.stderr)
    return latest


# ---- recognising the lines a command printed --------------------------------

def extract(text: str) -> list:
    """[(kind, key, lines)] for the lines the room page reads, in output order.

    eval         the === Scoreboard [...] === line, keyed by its configuration
    triage-acc   the === Triage accuracy [llm|classifier] === line
    bench        make bench-triage from its === Bench [...] line to the end,
                 without the Saved: and === Done lines
    recall       the make recall table, header to the last comparison line
    """
    lines = text.splitlines()
    found = []
    i = 0
    while i < len(lines):
        line = lines[i]
        m = SCOREBOARD_RE.match(line)
        if m:
            found.append(("eval", m.group(1).strip(), [line]))
        elif (m := ACC_RE.match(line)):
            found.append(("triage-acc", m.group(1), [line]))
        elif line.startswith("=== Bench ["):
            block = [x for x in lines[i:] if not x.startswith(("Saved:", "=== Done"))]
            while block and not block[-1].strip():
                block.pop()
            found.append(("bench", "", block))
            break
        elif RECALL_HEAD_RE.match(line):
            block = [line]
            j = i + 1
            while j < len(lines) and not lines[j].startswith("Wrote "):
                block.append(lines[j])
                j += 1
            while block and not block[-1].strip():
                block.pop()
            found.append(("recall", "", block))
            i = j
            continue
        i += 1
    # Latest wins within one run as well: the eval-incluster rerun of its final
    # lines after a dropped stream replaces the streamed copy.
    out = {}
    for kind, key, block in found:
        out.pop((kind, key), None)
        out[(kind, key)] = block
    return [(k, key, block) for (k, key), block in out.items()]


def run(cmd: list) -> int:
    """Run cmd, copy its stdout to ours as it arrives, save what it printed."""
    # make echoes a recipe line; the recipe is silent so this prints the same line.
    print(" ".join(cmd), flush=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    # Ctrl-C reaches the child too (same process group); wait for it to exit.
    signal.signal(signal.SIGINT, lambda *_: None)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, env=env)
    out = sys.stdout.buffer
    chunks = []
    fd = proc.stdout.fileno()
    while True:
        try:
            chunk = os.read(fd, 65536)
        except InterruptedError:
            continue
        if not chunk:
            break
        out.write(chunk)
        out.flush()
        chunks.append(chunk)
    rc = proc.wait()
    for kind, key, block in extract(b"".join(chunks).decode("utf-8", "replace")):
        save(kind, key, block)
    return rc if rc >= 0 else 128 - rc


# ---- make cost and make counters ---------------------------------------------

def get_json(path: str) -> dict:
    with urllib.request.urlopen(ORCHESTRATOR_URL + path, timeout=30) as r:
        return json.load(r)


def cost(which: str) -> int:
    if which not in QUESTIONS:
        print("usage: make cost Q=minvalues|dentist", file=sys.stderr)
        return 2
    try:
        steps = get_json("/stats")["steps"]
        req = urllib.request.Request(
            ORCHESTRATOR_URL + "/query", method="POST",
            data=json.dumps({"text": QUESTIONS[which]}).encode(),
            headers={"Content-Type": "application/json"})
        d = None
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if '"type": "cost"' in line:
                    d = json.loads(line[len("data: "):] if line.startswith("data: ") else line)
    except (OSError, ValueError, KeyError) as e:
        print(f"Could not reach the orchestrator at {ORCHESTRATOR_URL} ({e}). "
              "Run make forward-check, then run this again.", file=sys.stderr)
        return 1
    if d is None:
        print("The query ended without a cost line. Send it again.", file=sys.stderr)
        return 1
    # The same print as the page's one-liners: module 0's minValues line (with
    # by purpose) and its dentist line (without).
    if which == "minvalues":
        line = " ".join(str(x) for x in (d["bedrock_calls"], "Bedrock calls,", d["usd"], "USD,",
                                         round(d["total_ms"] / 1000, 1), "s, by purpose:", d["by_purpose"]))
    else:
        line = " ".join(str(x) for x in (d["bedrock_calls"], "Bedrock calls,", d["usd"], "USD,",
                                         round(d["total_ms"] / 1000, 1), "s"))
    print(line)
    save("cost-" + which, config_key(steps), [line])
    return 0


def counters() -> int:
    try:
        d = get_json("/stats")
        lines = [
            " ".join(str(x) for x in ("first-pass rate:", d["slm_first_pass_rate"],
                                      "(%d/%d small-model drafts accepted first time)"
                                      % (d["slm_first_pass"], d["slm_first_checks"]))),
            " ".join(str(x) for x in ("outcomes:", d["outcomes"])),
        ]
        key = config_key(d["steps"])
    except (OSError, ValueError, KeyError) as e:
        print(f"Could not read the counters from {ORCHESTRATOR_URL}/stats ({e}). "
              "Run make forward-check, then run this again.", file=sys.stderr)
        return 1
    print("\n".join(lines))
    save("first-pass", key, lines)
    return 0


# ---- make dashboard ----------------------------------------------------------

def row_of(key: str):
    """The scoreboard row of a step configuration. Rows 0, 3, 4 and 5 follow the
    room page's rowFromSteps (scoreboard/web/parse.js); rows 1 and 2 are the
    classifier triage with the hosted and the tuned embedder."""
    s = dict(kv.split("=", 1) for kv in key.split() if "=" in kv)
    gate, analyst, triage, embed = s.get("gate", "off"), s.get("analyst"), s.get("triage", "off"), s.get("embed")
    if gate == "decision":
        return "5"
    if gate == "llm":
        return "4"
    if analyst == "slm":
        return "3"
    if analyst == "llm" and triage == "off":
        return "0"
    if analyst == "llm" and triage == "classifier":
        return "2" if embed == "slemify" else "1"
    return None


EVAL0 = ("the make eval Scoreboard line", "make eval REPEAT=2")
EVALN = ("the make eval-incluster Scoreboard line", "make eval-incluster REPEAT=2")
MINV = ("the minValues cost line", "make cost Q=minvalues")
DENT = ("the dentist cost line", "make cost Q=dentist")
FIRST = ("the first-pass counters", "make counters")

# Per row, in the order the page's "Write row N" callout lists them:
# (kind, fixed key or None for the row's configuration, what, command, optional)
PIECES = {
    "0": [("eval", None) + EVAL0, ("cost-minvalues", None) + MINV, ("cost-dentist", None) + DENT],
    "1": [("triage-acc", "llm", "the frontier triage accuracy", "TRIAGE=llm make triage-acc"),
          ("triage-acc", "classifier", "the classifier triage accuracy", "TRIAGE=classifier make triage-acc"),
          ("bench", "", "the make bench-triage result", "make bench-triage"),
          ("cost-minvalues", None) + MINV, ("cost-dentist", None) + DENT],
    "2": [("cost-minvalues", None) + MINV,
          ("recall", "", "the make recall table", "make recall", True)],
    "3": [("eval", None) + EVALN],
    "4": [("eval", None) + EVALN, ("first-pass", None) + FIRST],
    "5": [("eval", None) + EVALN, ("first-pass", None) + FIRST],
}
TITLES = {"0": "Monolith", "1": "Triage classifier on CPU", "2": "Retrieval models on CPU",
          "3": "Analyst on CPU, unchecked", "4": "The gate", "5": "The gate on a decision model (optional)"}


def find(latest: dict, row: str, kind: str, key):
    """The latest record of kind for the row: a fixed key, or any configuration of the row."""
    if key is not None:
        return latest.get((kind, key))
    recs = [r for (k, cfg), r in latest.items() if k == kind and row_of(cfg) == row]
    return max(recs, key=lambda r: r["_n"], default=None)


def block(row: str, latest: dict):
    """(header, body lines, number of required pieces missing)."""
    body, missing = [], []
    for piece in PIECES[row]:
        kind, key, what, command = piece[:4]
        optional = len(piece) > 4 and piece[4]
        rec = find(latest, row, kind, key)
        if rec:
            body.extend(rec["lines"])
        elif optional:
            body.append(f"{command}: not run (optional, row {row} recall cells stay blank)")
        else:
            missing.append(what)
            body.append(f"MISSING {what}: run {command}, then run make dashboard ROW={row} again.")
    state = "complete" if not missing else "MISSING " + ", ".join(missing)
    return f"=== Dashboard row {row}, {TITLES[row]}: {state} ===", body, len(missing)


def show(row) -> int:
    latest = load()
    if row in (None, ""):
        print("usage: make dashboard ROW=n   (n is 0 to 5; row 5 is optional)")
        print("Prints every line row n needs. Paste the whole output into row n on your")
        print("scoreboard page, press Fill cells, then Save row n.")
        print(f"Saved results: {STORE}")
        for r in PIECES:
            required = [p for p in PIECES[r] if not (len(p) > 4 and p[4])]
            have = sum(1 for p in required if find(latest, r, p[0], p[1]))
            print(f"  row {r}: {have} of {len(required)} saved")
        return 0
    if row not in PIECES:
        print(f"ROW must be 0 to 5, not {row!r}. Example: make dashboard ROW=0", file=sys.stderr)
        return 2
    header, body, _ = block(row, latest)
    print(header)
    print("\n".join(body))
    return 0


def main(argv: list) -> int:
    if len(argv) >= 2 and argv[0] == "run":
        return run(argv[1:])
    if len(argv) == 2 and argv[0] == "cost":
        return cost(argv[1])
    if argv == ["counters"]:
        return counters()
    if argv and argv[0] == "show" and len(argv) <= 2:
        return show(argv[1] if len(argv) == 2 else None)
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
