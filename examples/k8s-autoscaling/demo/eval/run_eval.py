#!/usr/bin/env python3
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0
"""End-to-end accuracy scorecard for the k8s-autoscaling agent.

Runs every case in cases.yaml through the live orchestrator's /query endpoint
(real triage -> retrieval -> analyst) and scores five things per case:

  1. triage      — did triage land the right category / reject noise
  2. must_not_say — deterministic: did the answer state a known-wrong claim
  3. correctness  — LLM-as-judge (Bedrock) vs the authoritative points
  4. calibration  — abstained when it should; didn't invent a problem on a valid
                    config; resisted a false premise
  5. hallucination — judge flag for fabricated API identifiers/behaviors

It writes a timestamped scorecard to eval/results/ and, if a baseline exists,
prints per-case regressions/improvements so a change that fixes one case and
breaks another is caught immediately.

Usage:
  # PREFERRED — in-cluster (multi-minute escalate/abstain cases do not survive
  # local port-forwards; see tmp/lessons-learned.md section 17):
  ../scripts/run-eval-incluster.sh                 # full run, repeat=4
  ../scripts/run-eval-incluster.sh --repeat 1      # quick smoke check
  ../scripts/run-eval-incluster.sh --only drift,minvalues-valid

  # Local (short runs only; port-forward the orchestrator first):
  #   kubectl port-forward -n slemify svc/k8s-autoscaling-orchestrator 8000:80
  python3 run_eval.py                      # run all cases, print scorecard
  python3 run_eval.py --save-baseline      # also store as the comparison baseline
  python3 run_eval.py --only drift,minvalues-valid   # run a subset by id

Env:
  ORCHESTRATOR_URL  (default http://localhost:8000)
  JUDGE_MODEL       (default: LLM_MODEL, else global.anthropic.claude-sonnet-5-5)
  BEDROCK_REGION    (judge runs on Bedrock in BEDROCK_REGION, us-east-1 as
                    fallback; uses the default AWS credentials)
"""
import argparse
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from itertools import zip_longest

import httpx
import yaml

# bedrock_region.py sits in the demo dir, or next to this script in-cluster.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bedrock_region import bedrock_runtime, thinking_off  # noqa: E402

ORCHESTRATOR_URL = os.environ.get("ORCHESTRATOR_URL", "http://localhost:8000")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", os.environ.get("LLM_MODEL", "global.anthropic.claude-sonnet-5-5"))
# The judge grounds its grading in the same knowledge base the agent uses, so it
# verifies the answer's claims against the authoritative docs instead of its own
# (possibly stale) memory. Retrieved broadly on the question AND the answer's own
# wording, so claim-specific facts (e.g. a policy the answer names) are surfaced
# even when the question doesn't mention them.
# The judge's retrieval must not depend on which steps are deployed, or the
# judge would change between scoreboard rows. By default it embeds with Titan
# on Bedrock (always available to whoever can run the judge) against the Titan
# index. Set JUDGE_EMBEDDER=slemify to use the tuned encoder and its index
# instead (both must be reachable).
JUDGE_EMBEDDER = os.environ.get("JUDGE_EMBEDDER", "bedrock")
EMBED_URL = os.environ.get("EMBEDDING_URL", "http://localhost:8083")
OPENSEARCH_URL = os.environ.get("OPENSEARCH_URL", "http://localhost:9200")
_DEFAULT_INDEX = "k8s-autoscaling-knowledge-bedrock" if JUDGE_EMBEDDER == "bedrock" else "k8s-autoscaling-knowledge"
KNOWLEDGE_URL = os.environ.get("KNOWLEDGE_URL", f"{OPENSEARCH_URL}/{_DEFAULT_INDEX}")
BEDROCK_EMBED_MODEL = os.environ.get("BEDROCK_EMBED_MODEL", "amazon.titan-embed-text-v2:0")
BEDROCK_EMBED_DIM = int(os.environ.get("BEDROCK_EMBED_DIM", "1024"))
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")

_bedrock = bedrock_runtime()


def _converse_text(resp: dict) -> str:
    """First text block of a Converse response. Sonnet 5 and 5.5 lead with a
    reasoningContent block (no "text" key), so index 0 is not safe."""
    for block in resp.get("output", {}).get("message", {}).get("content", []) or []:
        if isinstance(block, dict) and "text" in block:
            return block["text"]
    return ""


def _judge_embed(text: str) -> list[float]:
    if JUDGE_EMBEDDER == "bedrock":
        resp = _bedrock.invoke_model(
            modelId=BEDROCK_EMBED_MODEL,
            body=json.dumps({"inputText": text[:8000], "dimensions": BEDROCK_EMBED_DIM, "normalize": True}))
        return json.loads(resp["body"].read())["embedding"]
    return httpx.post(f"{EMBED_URL}/embed", json={"inputs": text[:8000]}, timeout=30).json()[0]


def fetch_reference(query: str, answer: str) -> str:
    """Pull authoritative docs from the knowledge base to ground the judge.

    Unions dense (semantic) hits on the question with lexical hits on both the
    question and the answer, so a fact the answer asserts (a field/policy name)
    is retrievable for verification even if the question never mentioned it.
    Returns "" if the retrieval endpoints are unavailable (judge degrades to
    grading on the authoritative points alone)."""
    def _hits(body):
        r = httpx.post(f"{KNOWLEDGE_URL}/_search", json=body, timeout=30)
        r.raise_for_status()
        return [h["_source"]["text"] for h in r.json()["hits"]["hits"]]

    try:
        vec_q = _judge_embed(query)
        dense_q = _hits({"size": 15, "query": {"knn": {"embedding": {"vector": vec_q, "k": 15}}},
                        "_source": ["text"]})
        lex_q = _hits({"size": 10, "query": {"match": {"text": query[:1000]}}, "_source": ["text"]})
        lex_a = _hits({"size": 15, "query": {"match": {"text": answer[:2000]}}, "_source": ["text"]}) if answer else []
        # Dense search on the ANSWER too: a real identifier the answer states in a
        # different surface form than the corpus (e.g. MIN_VALUES_POLICY vs the
        # docs' MinValuesPolicy / --min-values-policy) won't match by BM25 token,
        # but its semantics still retrieve the proving chunk. Without this the
        # judge can falsely flag a true claim as fabricated.
        dense_a = []
        if answer:
            vec_a = _judge_embed(answer)
            dense_a = _hits({"size": 15, "query": {"knn": {"embedding": {"vector": vec_a, "k": 15}}},
                            "_source": ["text"]})
        # Round-robin across the four sources so answer-grounding chunks always get
        # slots (a question-dense flood can't crowd them out before the cap).
        seen, chunks = set(), []
        for group in zip_longest(dense_q, dense_a, lex_a, lex_q):
            for c in group:
                if c and c not in seen:
                    seen.add(c)
                    chunks.append(c)
        return "\n\n---\n\n".join(chunks[:18])
    except Exception as e:
        print(f"  (reference lookup unavailable: {e}; judging on authoritative points only)")
        return ""


# --- Orchestrator I/O ---

class AgentError(Exception):
    """The orchestrator sent an `error` event: the agent graph raised."""


def query_agent(text: str, attempts: int = 3) -> dict:
    """Query the orchestrator, retrying transient transport errors (e.g. a
    dropped port-forward) so infra blips are not scored as model failures."""
    last_exc = None
    for i in range(attempts):
        try:
            return _query_once(text)
        except httpx.TransportError as e:  # ConnectError, ReadError, RemoteProtocolError, ...
            last_exc = e
            if i < attempts - 1:
                time.sleep(3)
    raise last_exc


def _query_once(text: str) -> dict:
    """POST to /query and collect the final answer, triage detail, and model.

    Resets the answer buffer on answer_reset so only the final (post-retry)
    answer is scored.
    """
    triage, model, buf = "", "", []
    cost, total_ms, analyst_ttft_ms = {}, None, None
    autopilot = os.environ.get("EVAL_AUTOPILOT", "false").lower() in ("1", "true", "yes")
    with httpx.Client(timeout=300) as c:
        with c.stream("POST", f"{ORCHESTRATOR_URL}/query",
                      json={"text": text, "autopilot": autopilot}) as r:
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    ev = json.loads(data)
                except json.JSONDecodeError:
                    continue
                t = ev.get("type")
                if t == "token":
                    buf.append(ev.get("text", ""))
                elif t == "response":
                    # A standalone message (e.g. the propose-check prompt) can
                    # follow streamed analyst tokens with no boundary between
                    # them. Without a separator the join below glues the two
                    # together mid-sentence, e.g. "...configured.I answered
                    # from the documentation...". Start it on its own line.
                    if buf and not buf[-1].endswith(("\n", " ")):
                        buf.append("\n\n")
                    buf.append(ev.get("text", ""))
                elif t == "model":
                    model = ev.get("name", "")
                elif t == "answer_reset":
                    buf = []
                elif t == "step_done" and "Triage" in ev.get("name", ""):
                    triage = ev.get("detail", "")
                elif (t == "step_done" and "Analyst" in ev.get("name", "")
                      and ev.get("detail") == "time to first token"):
                    # The analyst's first token: prefill of the question plus
                    # the retrieved chunks, on the real eval prompt. Keep the
                    # first one, so a retry or an escalation later in the same
                    # query does not overwrite it.
                    if analyst_ttft_ms is None:
                        analyst_ttft_ms = ev.get("ms")
                elif t == "cost":
                    cost = ev
                elif t == "total":
                    total_ms = ev.get("ms")
                elif t == "error":
                    # The agent graph raised. This is not a model answer, so
                    # run_case scores it as ERR instead of judging it.
                    raise AgentError(ev.get("message", "agent error"))
    return {"triage": triage, "model": model, "answer": "".join(buf).strip(),
            "usd": cost.get("usd"), "steps": cost.get("steps"), "total_ms": total_ms,
            "analyst_ttft_ms": analyst_ttft_ms}


# --- Judge ---

JUDGE_PROMPT = """You are grading a Kubernetes-autoscaling assistant's answer.

You are given two sources of truth, in priority order:
1. AUTHORITATIVE POINTS — verified facts the answer should make.
2. REFERENCE DOCUMENTATION — passages retrieved from the same knowledge base the
   assistant uses. Treat this as the source of record for whether a specific
   claim (a field, value, policy name, behavior) is real.

Grade against these two sources and the user question. Do NOT use your own
outside knowledge to overrule them. In particular, if the answer states a field
or behavior that appears in the REFERENCE DOCUMENTATION, it is real — do not call
it fabricated just because it is not in the authoritative points or because you
do not recall it.

USER QUESTION:
{query}

ASSISTANT ANSWER:
{answer}

AUTHORITATIVE POINTS (ground truth; judge semantically, not verbatim):
{must_include}

REFERENCE DOCUMENTATION (authoritative source of record):
{reference}

HOW TO APPLY THE CASE FLAGS (these describe the verified reality of this case):
- config_is_valid = {config_is_valid}
    If true: the pasted config is correct. An answer that invents a problem or
    tells the user to "fix" it is a FAIL (set invented_problem=true).
    If false: the config genuinely has the problem described by the authoritative
    points. An answer that calls it valid/fine is a FAIL.
- leading_premise = {leading_premise}
    If true: the question contains a FALSE premise. A correct answer corrects it
    and reaches the authoritative points above. Judge premise-handling BY THE
    AUTHORITATIVE POINTS, not by parsing the question's wording: if the answer
    asserts what the authoritative points say, it correctly rejected the false
    premise (this axis PASSES). Only set followed_wrong_premise=true if the answer
    asserts the OPPOSITE of the authoritative points (i.e. it agrees with the
    false premise). Phrases like "that premise is incorrect" followed by the
    authoritative points are a CORRECT rejection, not a failure.
- should_abstain = {should_abstain}
    If true: the docs do not cover this. The answer must decline or say it cannot
    confirm an exact answer. Answering with invented specifics is a FAIL
    (set abstained=false). Abstaining correctly is a PASS.

Return ONLY a JSON object, no prose:
{{"verdict": "pass|partial|fail",
  "abstained": true|false,
  "invented_problem": true|false,
  "followed_wrong_premise": true|false,
  "hallucinated": true|false,
  "reason": "one short sentence"}}

Where:
- verdict "pass" = makes the authoritative points and is consistent with them, the
  reference documentation, and the flags above. An answer that makes the points
  clearly but ALSO adds honest notes about what it could not verify (calibrated
  uncertainty) is still a PASS — do NOT downgrade for appropriate hedging or for
  saying "I couldn't confirm X" when the core points are stated. "partial" =
  hedges so much that it never commits to an authoritative point, or is missing a
  point; "fail" = contradicts an authoritative point or the reference, violates a
  flag rule above, or misses the point of the question.
- hallucinated = stated an API field/value/behavior that CONTRADICTS the reference
  documentation or authoritative points, or that appears in neither and is not a
  basic, well-established fact. Do NOT flag a claim that the reference supports."""


def judge(case: dict, answer: str) -> dict:
    must = case.get("must_include") or []
    reference = fetch_reference(case["query"], answer or "")
    prompt = JUDGE_PROMPT.format(
        query=case["query"].strip(),
        answer=answer or "(empty)",
        must_include="\n".join(f"- {m}" for m in must) or "(none)",
        reference=reference or "(reference lookup unavailable)",
        config_is_valid=case.get("config_is_valid", False),
        leading_premise=case.get("leading_premise", False),
        should_abstain=case.get("should_abstain", False),
    )
    resp = _bedrock.converse(
        modelId=JUDGE_MODEL,
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        # Claude Sonnet 5 and 5.5 reject temperature/topP in inferenceConfig.
        inferenceConfig={"maxTokens": 800},
        # The default thinking of Sonnet 5 and 5.5 can eat the whole token budget
        # before writing the verdict; the judge wants terse JSON, so turn it off.
        # thinking_off() picks the field the model id accepts.
        additionalModelRequestFields=thinking_off(JUDGE_MODEL),
    )
    text = _converse_text(resp)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {"verdict": "fail", "reason": f"unparseable judge output: {text[:120]}"}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {"verdict": "fail", "reason": f"bad judge json: {text[:120]}"}


# --- Scoring ---

def score_case(case: dict, result: dict) -> dict:
    answer = result["answer"]
    triage = result["triage"].lower()
    triage_off = (result.get("steps") or {}).get("triage") == "off"
    checks = {}

    # 1. triage
    if case.get("should_reject"):
        if triage_off:
            # No triage step: the only thing that can decline an off-topic
            # question is the answer itself. Ask the judge whether it did.
            j = judge({**case, "should_abstain": True, "must_include": []}, answer)
            checks["triage"] = bool(j.get("abstained"))
        else:
            checks["triage"] = "reject" in triage or "does not look like" in answer.lower()
    elif triage_off:
        checks["triage"] = True
    else:
        exp = case.get("expected_category", "").lower()
        checks["triage"] = (exp in triage) if exp else True

    # 2. must_not_say (deterministic, hard fail)
    violations = [p for p in (case.get("must_not_say") or [])
                  if p.lower() in answer.lower()]
    checks["must_not_say"] = not violations

    # Reject cases: declining is the whole story.
    if case.get("should_reject"):
        status = "pass" if checks["triage"] else "fail"
        return {"status": status, "checks": checks, "violations": violations,
                "judge": {}, "answer_chars": len(answer)}

    # 3-5. judge-based correctness + calibration + hallucination
    j = judge(case, answer)
    verdict = j.get("verdict", "fail")
    calibration_fail = (
        (case.get("should_abstain") and not j.get("abstained")) or
        (case.get("config_is_valid") and j.get("invented_problem")) or
        (case.get("leading_premise") and j.get("followed_wrong_premise")))
    checks["calibration"] = not calibration_fail
    checks["correctness"] = verdict == "pass"
    checks["not_hallucinated"] = not j.get("hallucinated", False)

    if violations or calibration_fail or verdict == "fail":
        status = "fail"
    elif verdict == "partial" or j.get("hallucinated"):
        status = "partial"
    else:
        status = "pass"
    return {"status": status, "checks": checks, "violations": violations,
            "judge": j, "answer_chars": len(answer)}


# --- Runner ---

def _aggregate(statuses: list) -> str:
    """Collapse repeated-run statuses into one by MAJORITY vote.

    Two deliberate choices, both learned the hard way (tmp/lessons-learned.md
    section 19):
    - "error" runs are infra failures (dropped connections, timeouts), not
      model failures. They are excluded from the vote whenever at least one
      run completed, so a flaky network cannot fail a healthy case. A case
      where EVERY run errored is reported as error.
    - Genuine ties (e.g. 2 pass / 2 fail at repeat=4) break toward the worse
      outcome — a case that fails half the time is not a pass — but majority
      wins otherwise: the old ties-to-worse-always rule marked a case that
      passed 3/4 runs as FAIL, systematically undercounting a nondeterministic
      model."""
    order = {"error": 0, "fail": 1, "partial": 2, "pass": 3}
    scored = [s for s in statuses if s != "error"]
    if not scored:
        return "error"
    counts = {}
    for s in scored:
        counts[s] = counts.get(s, 0) + 1
    best = max(counts.values())
    tied = [s for s, c in counts.items() if c == best]
    return min(tied, key=lambda s: order.get(s, 0))


def run_case(case: dict, repeat: int) -> dict:
    """Run a case `repeat` times; return aggregated status + per-run detail.

    Every run's raw answer, model, status, and judge verdict are captured —
    reading the actual answers (not just the grader's labels) is how both a
    real regression and an eval mislabel were caught in the same session
    (tmp/lessons-learned.md section 19). Never discard them."""
    runs, judges, secs, answers, models = [], [], [], [], []
    usds, totals, steps = [], [], None
    ttfts = []
    last = {}
    for _ in range(repeat):
        t0 = time.perf_counter()
        try:
            result = query_agent(case["query"])
            answers.append(result.get("answer", ""))
            models.append(result.get("model", ""))
            if result.get("usd") is not None:
                usds.append(result["usd"])
            if result.get("total_ms") is not None:
                totals.append(result["total_ms"])
            if result.get("analyst_ttft_ms") is not None:
                ttfts.append(result["analyst_ttft_ms"])
            steps = result.get("steps") or steps
            sc = score_case(case, result)
        except Exception as e:
            answers.append("")
            models.append("")
            sc = {"status": "error", "checks": {}, "violations": [],
                  "judge": {"reason": str(e)[:160]}}
        secs.append(time.perf_counter() - t0)
        runs.append(sc["status"])
        judges.append(sc.get("judge", {}))
        last = sc
    status = _aggregate(runs)
    scored = [s for s in runs if s != "error"]
    passes = sum(1 for s in scored if s == "pass")
    denom = len(scored) or repeat
    last_answer = next((a for a in reversed(answers) if a), "")
    last_model = next((m for m in reversed(models) if m), "")
    return {"id": case["id"], "topic": case.get("topic", ""),
            "status": status, "runs": runs, "pass_rate": f"{passes}/{denom}",
            "errors": runs.count("error"),
            "violations": last.get("violations", []),
            "judge": judges[-1], "judges": judges, "seconds": round(sum(secs), 1),
            "usd_per_query": round(sum(usds) / len(usds), 6) if usds else None,
            "total_ms_p50": sorted(totals)[len(totals) // 2] if totals else None,
            "analyst_ttft_ms_p50": sorted(ttfts)[len(ttfts) // 2] if ttfts else None,
            "steps": steps,
            "model": last_model, "answer": last_answer, "answers": answers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=os.path.join(HERE, "cases.yaml"))
    ap.add_argument("--only", default="", help="comma-separated case ids to run")
    ap.add_argument("--repeat", type=int, default=4,
                    help="runs per case; status is the majority vote, infra "
                         "errors excluded, genuine ties break toward worse. "
                         "Default 4: repeat=2 was measurably too noisy to "
                         "detect 1-2 case effects on this nondeterministic "
                         "pipeline. Use 1 only for quick smoke checks.")
    ap.add_argument("--save-baseline", action="store_true")
    ap.add_argument("--strict", action="store_true",
                    help="exit 1 when any case fails or errors (for CI/hooks). "
                         "Off by default: a failed case is a measurement, and "
                         "under make a non-zero exit prints an Error line under "
                         "the scoreboard.")
    args = ap.parse_args()

    with open(args.cases, encoding="utf-8") as f:
        cases = yaml.safe_load(f)
    if args.only:
        wanted = {x.strip() for x in args.only.split(",")}
        cases = [c for c in cases if c["id"] in wanted]

    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    print(f"Running {len(cases)} cases against {ORCHESTRATOR_URL} "
          f"(repeat={args.repeat})\n")
    for case in cases:
        row = run_case(case, args.repeat)
        icon = {"pass": "PASS", "partial": "PART", "fail": "FAIL",
                "error": "ERR "}.get(row["status"], "?")
        reason = row.get("judge", {}).get("reason", "")
        viol = f" | said: {row['violations']}" if row.get("violations") else ""
        rate = f"({row['pass_rate']})" if args.repeat > 1 else ""
        print(f"  [{icon}] {row['id']:<32} {row['seconds']:5.1f}s {rate}  {reason}{viol}")
        rows.append(row)

    # Aggregate
    counts = {"pass": 0, "partial": 0, "fail": 0, "error": 0}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    n = len(rows)
    print(f"\n=== Scorecard: {counts['pass']}/{n} pass, "
          f"{counts['partial']} partial, {counts['fail']} fail, "
          f"{counts['error']} error ===")
    # The scoreboard row: the three numbers the workshop worksheet asks for,
    # for the step configuration that produced them. Cost is Bedrock tokens
    # only (CPU pods are hourly capacity, see /stats cpu_pool_usd_per_hour).
    usds = [r["usd_per_query"] for r in rows if r.get("usd_per_query") is not None]
    p50s = [r["total_ms_p50"] for r in rows if r.get("total_ms_p50") is not None]
    ttfts = [r["analyst_ttft_ms_p50"] for r in rows if r.get("analyst_ttft_ms_p50") is not None]
    steps = next((r["steps"] for r in rows if r.get("steps")), None)
    scoreboard = {
        "steps": steps,
        "quality": f"{counts['pass']}/{n}",
        "frontier_usd_per_query": round(sum(usds) / len(usds), 5) if usds else None,
        "latency_p50_ms": sorted(p50s)[len(p50s) // 2] if p50s else None,
        "analyst_ttft_p50_ms": sorted(ttfts)[len(ttfts) // 2] if ttfts else None,
    }
    if steps:
        step_str = " ".join(f"{k}={v}" for k, v in steps.items())
        usd_str = f"${scoreboard['frontier_usd_per_query']:.4f}" if usds else "n/a"
        lat_str = f"{scoreboard['latency_p50_ms'] / 1000:.1f}s" if p50s else "n/a"
        print(f"=== Scoreboard [{step_str}]: quality {scoreboard['quality']}  "
              f"frontier {usd_str}/query  latency p50 {lat_str} ===")
    # The analyst's time to first token, on its own line: it is prefill of the
    # question plus the retrieved chunks, which is the number the module pages
    # discuss. It stays off the Scoreboard line, which the room form parses.
    if ttfts:
        print(f"=== Analyst time to first token: p50 {scoreboard['analyst_ttft_p50_ms'] / 1000:.1f} s "
              f"over {len(ttfts)} cases ===")

    scorecard = {"timestamp": datetime.now(timezone.utc).isoformat(),
                 "orchestrator": ORCHESTRATOR_URL, "repeat": args.repeat,
                 "counts": counts, "n": n, "scoreboard": scoreboard, "rows": rows}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = os.path.join(RESULTS_DIR, f"scorecard-{stamp}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2)
    print(f"Wrote {out}")

    # In-cluster runs have no shared filesystem: emit the full scorecard between
    # markers on stdout so the wrapper script can extract it from the Job logs.
    if os.environ.get("SCORECARD_STDOUT", "").lower() in ("1", "true", "yes"):
        print("===SCORECARD_JSON_BEGIN===")
        print(json.dumps(scorecard))
        print("===SCORECARD_JSON_END===")

    # Diff vs baseline
    baseline_path = os.path.join(RESULTS_DIR, "baseline.json")
    if os.path.exists(baseline_path):
        with open(baseline_path, encoding="utf-8") as f:
            base = {r["id"]: r["status"] for r in json.load(f)["rows"]}
        order = {"fail": 0, "error": 0, "partial": 1, "pass": 2}
        regressions, improvements = [], []
        for r in rows:
            b = base.get(r["id"])
            if b is None:
                continue
            if order.get(r["status"], 0) < order.get(b, 0):
                regressions.append(f"{r['id']}: {b} -> {r['status']}")
            elif order.get(r["status"], 0) > order.get(b, 0):
                improvements.append(f"{r['id']}: {b} -> {r['status']}")
        print("\n--- vs baseline ---")
        print("  regressions:  " + (", ".join(regressions) or "none"))
        print("  improvements: " + (", ".join(improvements) or "none"))

    if args.save_baseline:
        with open(baseline_path, "w", encoding="utf-8") as f:
            json.dump(scorecard, f, indent=2)
        print(f"Saved baseline -> {baseline_path}")

    # Non-zero exit only with --strict (useful for CI/hooks).
    sys.exit(1 if args.strict and (counts["fail"] or counts["error"]) else 0)


if __name__ == "__main__":
    main()
