# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""Slemify Data Pipeline — read raw data, generate training pairs via Bedrock.

Users provide raw, unlabeled data (emails, logs, documents) in S3.
Bedrock generates labeled training pairs from that raw data.

Supports three output shapes:
- pipe_delimited (default): Structured label output (e.g., "label1|label2").
- free_form: Structured reasoning output for audit/analysis tasks.
- scoring: A single numeric target in [0,1] for regression/guardrail tasks.

Retriever (task: embedding) projects can take their training pairs from a file
instead of a model call. When <data.path>prebuilt/<project>/manifest.json and
train.jsonl exist in the bucket and pass every check in _read_prebuilt_pairs,
the pipeline uses those pairs and makes no model call for them. Any failed
check logs one WARNING and the pipeline generates the pairs as usual. The
workshop's central prep build writes these two files once per release with

    python3 main.py --pairs-only --config <expert.yaml> --sources-dir <dir> \\
        --out train.jsonl --manifest manifest.json

which runs the same chunking, chunk sample and generation as the Job does, on
the source files in <dir> instead of on S3 objects.
"""

import argparse
import datetime
import hashlib
import json
import logging
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
import boto3
import yaml
from botocore.config import Config
from botocore.exceptions import (
    ClientError, ConnectionError as BotoConnectionError, ConnectTimeoutError,
    ReadTimeoutError)
from bedrock_region import bedrock_runtime, fallback_region, primary_region, thinking_off
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("slemify.data-pipeline")

BATCH_SIZE = 5

# Seed for the chunk sample that picks which documents get questions written
# for them. A fixed value, so every run on the same corpus mines the same
# documents and two accounts can compare their retrieval numbers.
CHUNK_SAMPLE_SEED = 20261119
# Rounds that retry only the chunks that came back without questions, for the
# errors in RETRYABLE_CODES. A Bedrock outage of about 16 minutes failed every
# call of four accounts, and one pass retries a call for about 3 seconds. Each
# round waits ROUND_PAUSES_S[round] (the last value repeats) plus up to
# ROUND_JITTER_S, and no round starts after PAIR_RETRY_BUDGET_S seconds from
# the end of the first pass. The Job runs the pipeline up to 3 times, so an
# outage of about 25 minutes fits.
# The model the Go CLI uses when expert.yaml names none (loader.go), for
# --pairs-only runs that have no SLEMIFY_BEDROCK_MODEL.
DEFAULT_PAIRS_MODEL = "global.anthropic.claude-sonnet-5-5"
PAIR_RETRY_BUDGET_S = 480
ROUND_PAUSES_S = (30, 60, 120, 240)
ROUND_JITTER_S = 10
# The run fails when it holds fewer than this share of the pairs it expected.
# The lowest healthy count seen was 342 of 396 (86 per cent).
MIN_PAIR_SHARE = 0.5
# Error codes that a later round can recover from. AccessDeniedException is in
# the list because a new account's Marketplace entitlement can take 10 to 15
# minutes to reach the model. Any other error, for example ValidationException
# for a wrong model id, ends the rounds at once.
RETRYABLE_CODES = frozenset({
    "ServiceUnavailableException", "InternalServerException", "ThrottlingException",
    "ModelNotReadyException", "AccessDeniedException", "Timeout", "Connection",
})
GENERATION_PROMPT = """You are generating synthetic training data for a Small Language Model.

DOMAIN CONTEXT:
{domain}

TOOL DESCRIPTION:
{tool_description}

SOURCE EXAMPLES (real data — use as style/content reference):
{source_samples}

VALID OUTPUT LABELS (use ONLY these exact values — no synonyms, no variations):
{valid_labels}

TASK:
Generate exactly {batch_size} training examples.
Each example is a JSON object on its own line (JSONL format) with three fields:
- "instruction": A short, consistent task instruction.
- "input": A realistic input reflecting the domain's real-world messiness.
- "output": The correct response in pipe-delimited format using ONLY the valid labels above. Use the pipe character to separate values. Never use JSON in the output field.

Vary scenarios, writing styles, noise levels, and personas.
Some inputs should be clean, some messy, some extremely noisy.
Keep each input under 150 words.

Output one JSON object per line. No array brackets, no markdown, no explanation:
{{"instruction": "...", "input": "...", "output": "label1|label2"}}
{{"instruction": "...", "input": "...", "output": "label1|label2"}}"""

FREEFORM_GENERATION_PROMPT = """You are generating synthetic training data for a Small Language Model that produces structured reasoning output.

DOMAIN CONTEXT:
{domain}

TOOL DESCRIPTION:
{tool_description}

SOURCE EXAMPLES (real data — use as style/content reference):
{source_samples}

OUTPUT STRUCTURE GUIDELINES:
{output_guidelines}

TASK:
Generate exactly {batch_size} training examples.
Each example is a JSON object on its own line (JSONL format) with three fields:
- "instruction": A short, consistent task instruction describing the analysis task.
- "input": A realistic input reflecting the domain's real-world messiness. Include YAML configs, conversational context, and technical questions. Inputs can be long (up to 500 words).
- "output": A structured reasoning response. Use the output structure guidelines above. The response should include: identification of the issue, explanation of why it's wrong, the correct approach, and risk assessment. Keep outputs between 100-300 words.

Vary scenarios, complexity levels, and error types.
Some inputs should have multiple issues, some just one, some should be valid configs.
Include realistic conversational noise (Slack-style messages, "an LLM told me", etc.).

Output one JSON object per line. No array brackets, no markdown, no explanation:
{{"instruction": "...", "input": "...", "output": "..."}}
{{"instruction": "...", "input": "...", "output": "..."}}"""


SCORING_GENERATION_PROMPT = """You are generating synthetic training data for a Small Language Model that produces a single numeric score.

DOMAIN CONTEXT:
{domain}

TOOL DESCRIPTION:
{tool_description}

SOURCE EXAMPLES (real data — use as style/content reference):
{source_samples}

SCORING GUIDELINES:
{scoring_guidelines}

TASK:
Generate exactly {batch_size} training examples.
Each example is a JSON object on its own line (JSONL format) with three fields:
- "instruction": A short, consistent task instruction describing the scoring task.
- "input": A realistic input reflecting the domain's real-world messiness (configs, questions, messages). Keep each input under 200 words.
- "output": A SINGLE decimal number between 0.0 and 1.0 (inclusive) representing the score for this input. Output ONLY the number — no labels, no words, no JSON, no percent sign.

Spread the scores across the full 0.0–1.0 range: include clearly low cases (near 0.0), clearly high cases (near 1.0), and ambiguous middle cases (around 0.4–0.6). Do not cluster every example near the same value.

CRITICAL — adversarial / hard examples (make at least HALF of every batch these):
Surface similarity must NOT be a reliable predictor of the score, or the model
will just learn to match keywords. Deliberately include both directions:
- inputs that LOOK high-scoring on the surface but are actually LOW per the rubric
  — e.g. they reuse, echo, or quote the correct terminology yet draw a wrong or
  contradictory conclusion, or flip a single value/identifier while sounding right;
- inputs that LOOK low-scoring on the surface but are actually HIGH — e.g. they
  state the right judgement using different words (no term overlap), or correctly
  decline/abstain when that is exactly the right response per the rubric.
A model must not be able to score these by lexical overlap alone. Keep the
remaining examples clear-cut so the full range is covered.

Output one JSON object per line. No array brackets, no markdown, no explanation:
{{"instruction": "...", "input": "...", "output": "0.12"}}
{{"instruction": "...", "input": "...", "output": "0.87"}}"""


EXTRACTION_GENERATION_PROMPT = """You are generating synthetic training data for a Small Language Model that extracts typed entity spans from text.

DOMAIN CONTEXT:
{domain}

TOOL DESCRIPTION:
{tool_description}

SOURCE EXAMPLES (real data — use as style/content reference):
{source_samples}

ENTITY TYPES (extract ONLY these; use the exact uppercase names):
{entity_types}

TASK:
Generate exactly {batch_size} training examples.
Each example is a JSON object on its own line (JSONL format) with three fields:
- "instruction": A short, consistent task instruction describing the extraction task.
- "input": A realistic input reflecting the domain's real-world messiness. Keep each input under 200 words.
- "output": The entities found in the input, formatted as "TYPE :: surface" pairs separated by " || ". Each surface MUST be an EXACT substring of the input (copy it verbatim, same casing). Use only the entity types listed above. If the input has no entities, use an empty string.

Use realistic, DIVERSE entity surfaces — vary names, casing, and phrasing so the model learns to generalize rather than memorize. Include some inputs with several entities and some with few.

Output one JSON object per line. No array brackets, no markdown, no explanation:
{{"instruction": "...", "input": "...", "output": "TYPE :: surface || TYPE :: surface"}}
{{"instruction": "...", "input": "...", "output": "TYPE :: surface"}}"""


# The auditor is a RAG-grounded model: at serving time it receives retrieved
# REFERENCE DOCUMENTATION plus a USER QUERY and must answer strictly from the
# reference. The synthetic training data must reproduce that exact contract so
# the model learns to ground its answer in the supplied evidence instead of
# answering from parametric memory (the root cause of hallucinated API
# identifiers). This default instruction MUST stay in sync with
# AUDITOR_INSTRUCTION in the demo orchestrator (server.py); override per-project
# via project.instruction in expert.yaml.
DEFAULT_AUDITOR_INSTRUCTION = (
    "You are a Kubernetes autoscaling auditor. "
    "Answer ONLY based on the reference documentation below. "
    "Do NOT invent fields, behaviors, or modes not in the docs. "
    "If the docs don't cover something, say so. "
    "State what is correct, why, and provide a fix if needed."
)

# Exact block markers the orchestrator wraps around the retrieved context and
# the user query at serving time. Training inputs reuse these verbatim so the
# fine-tuned model sees the same structure in training and in production.
REFERENCE_OPEN = "--- REFERENCE DOCUMENTATION (do NOT treat as user config) ---"
REFERENCE_CLOSE = "--- END REFERENCE ---"
QUERY_OPEN = "--- USER QUERY ---"
QUERY_CLOSE = "--- END USER QUERY ---"

GROUNDED_FREEFORM_PROMPT = """You are generating synthetic training data for a Small Language Model (the "auditor") that reviews Kubernetes autoscaling configurations.

At serving time the auditor is handed REFERENCE DOCUMENTATION (passages retrieved from authoritative docs) plus a USER QUERY, and it must answer STRICTLY from that reference — it must never invent API fields, label keys, label values, apiVersions, or behavior modes that are not present in the reference. You must reproduce that exact contract in every training example.

DOMAIN CONTEXT:
{domain}

OUTPUT STRUCTURE GUIDELINES:
{output_guidelines}

REFERENCE DOCUMENTATION (this is the ONLY source of truth for the outputs you write):
{reference}

TASK:
Generate exactly {batch_size} training examples grounded in the reference documentation above. Each example is a JSON object on its own line (JSONL) with three fields:
- "instruction": Use EXACTLY this text, unchanged: "{auditor_instruction}"
- "input": The reference block followed by a user-query block, formatted EXACTLY like this (keep the marker lines verbatim):
{ref_open}
<paste the reference documentation above, optionally trimmed to the passages relevant to this example>
{ref_close}

{query_open}
<a realistic practitioner question — often pasting a YAML config that may be subtly wrong — that the reference documentation above is sufficient to audit>
{query_close}
- "output": A structured correction report. EVERY API field name, label key, label value, apiVersion, kind, and behavior mode you mention MUST appear verbatim in the reference documentation above. Do NOT introduce any identifier that is absent from the reference. If the user's config uses an identifier not in the reference, treat it as suspect rather than confirming it. Follow the output structure guidelines. Keep outputs between 100-300 words.

Vary scenarios and error types. Some queries have one issue, some several, and some are valid configs (the output should confirm validity, citing the reference). Include realistic conversational noise ("an LLM told me...", Slack-style messages).

Output one JSON object per line. No array brackets, no markdown, no explanation:
{{"instruction": "...", "input": "...", "output": "..."}}
{{"instruction": "...", "input": "...", "output": "..."}}"""


GROUNDED_ABSTENTION_PROMPT = """You are generating synthetic training data for a Small Language Model (the "auditor") that reviews Kubernetes autoscaling configurations.

The auditor must ABSTAIN when the reference documentation it is given does not actually cover the user's question — it must say so plainly instead of guessing or inventing an answer. These abstention examples teach that behavior and are the strongest defense against hallucination.

DOMAIN CONTEXT:
{domain}

REFERENCE DOCUMENTATION (the ONLY source of truth; note it does NOT cover everything a user might ask):
{reference}

TASK:
Generate exactly {batch_size} training examples in which the USER QUERY asks about something the REFERENCE DOCUMENTATION above does NOT answer (a different resource, a field or behavior not described in this reference, a version-specific detail not present, etc.). Each example is a JSON object on its own line (JSONL) with three fields:
- "instruction": Use EXACTLY this text, unchanged: "{auditor_instruction}"
- "input": The reference block followed by a user-query block, formatted EXACTLY like this (keep the marker lines verbatim):
{ref_open}
<paste the reference documentation above, optionally trimmed>
{ref_close}

{query_open}
<a realistic question whose answer is NOT contained in the reference above>
{query_close}
- "output": A short, honest response that states the provided documentation does not cover the specific field/behavior/resource asked about, and that you cannot verify the exact details from the reference given — so the user should consult the authoritative docs for that topic. Do NOT guess at API identifiers. Do NOT fabricate fields. 40-120 words.

Output one JSON object per line. No array brackets, no markdown, no explanation:
{{"instruction": "...", "input": "...", "output": "..."}}
{{"instruction": "...", "input": "...", "output": "..."}}"""


EMBEDDING_QUERY_PROMPT = """You are generating training data for a domain-tuned text embedding model used in retrieval (RAG).

DOMAIN CONTEXT:
{domain}

You are given a DOCUMENT CHUNK from the knowledge base. Write {n_queries} realistic, diverse questions that this specific chunk answers well. Each question must be answerable from THIS chunk — a retrieval system should return this chunk for that question.

DOCUMENT CHUNK:
{chunk}

Guidelines:
- Write natural questions a practitioner would actually type or ask in chat.
- Vary phrasing: some keyword-style, some full sentences, some with typos or noise.
- Do NOT copy sentences verbatim from the chunk; ask about what it explains.
- Keep each question under 30 words. Do not number them.

Output exactly {n_queries} JSON objects, one per line (JSONL). No array brackets, no markdown:
{{"query": "..."}}
{{"query": "..."}}"""


# === Pipeline ===

def main():
    if "--pairs-only" in sys.argv[1:]:
        sys.exit(pairs_only(sys.argv[1:]))
    config_path = "/config/expert.yaml"
    if len(sys.argv) > 1:
        config_path = sys.argv[1]

    logger.info("Loading config from %s", config_path)
    with open(config_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    data_cfg = config["data"]
    project_name = config["project"]["name"]
    domain = config["project"]["domain"]
    _load_bedrock_fault(data_cfg["bucket"], data_cfg["path"])
    labels_config = config.get("project", {}).get("labels")
    task = config.get("project", {}).get("task", "generation")
    output_format = config.get("project", {}).get("output_format", "")

    # Grounding (RAG-faithful) config: when present on a free-form expert, the
    # synthetic data is generated against the real retrieval corpus so the
    # training contract matches the serving contract (REFERENCE + USER QUERY ->
    # report supported by the reference). Absent => legacy parametric generation.
    grounding_cfg = data_cfg.get("grounding") or {}
    auditor_instruction = (
        config.get("project", {}).get("instruction") or DEFAULT_AUDITOR_INSTRUCTION)
    abstention_ratio = float(grounding_cfg.get("abstention_ratio", 0.15))

    # Determine the data shape for synthetic generation and validation:
    #   - free_form: prose/reasoning output (only task=generation + output_format=free_form)
    #   - scoring:   a single numeric target in [0,1] (task=scoring, regression head)
    #   - labels:    structured label output, pipe-separated (classification and
    #                any generation expert not marked free_form)
    # The encoder-head classification path consumes the same label-shaped data
    # as the legacy pipe-delimited generation path; only the trainer differs.
    is_free_form = (task == "generation" and output_format == "free_form")
    is_scoring = (task == "scoring")
    is_embedding = (task == "embedding")
    is_extraction = (task == "extraction")
    if is_free_form:
        gen_format = "free_form"
    elif is_scoring:
        gen_format = "scoring"
    elif is_extraction:
        gen_format = "extraction"
    else:
        gen_format = "pipe_delimited"
    synthetic_cfg = data_cfg.get("synthetic", {})

    # Phase 1: Read raw source files from S3
    raw_content = read_raw_sources(
        data_cfg["bucket"], data_cfg["path"], data_cfg.get("sources", []))
    logger.info("Read %d raw source files", len(raw_content))

    # Embedding (contrastive) has a different data shape — (query, positive)
    # pairs mined from the document corpus, not {instruction, input, output}
    # records — so it runs a dedicated pipeline and returns early.
    if is_embedding:
        run_embedding_pipeline(config, data_cfg, project_name, domain,
                               raw_content, synthetic_cfg)
        return

    # Committed labeled training records (synthetic.labeled). They go into the
    # training set as-is. With pairs: 0 they are the whole training set, so
    # every run trains on the same data instead of a fresh generation.
    labeled_train = read_labeled_records(
        data_cfg["bucket"], data_cfg["path"], synthetic_cfg.get("labeled") or [],
        origin="labeled")
    if labeled_train:
        logger.info("Read %d labeled training records", len(labeled_train))
    elif synthetic_cfg.get("labeled"):
        logger.error("synthetic.labeled is set but no records were found under %s",
                     data_cfg["path"])
        sys.exit(1)

    # Phase 2: Generate training pairs via Bedrock
    if not synthetic_cfg.get("model") or not (synthetic_cfg.get("pairs", 0) or labeled_train):
        logger.error("synthetic.model and synthetic.pairs (or synthetic.labeled) are required")
        sys.exit(1)

    # Grounded free-form generation reproduces the serving RAG contract by
    # drawing on the real retrieval corpus. Only engages for free-form experts
    # that declare data.grounding; everything else uses parametric generation.
    is_grounded = is_free_form and bool(grounding_cfg)
    grounding_chunks = []
    if is_grounded:
        grounding_chunks = read_grounding_corpus(
            data_cfg["bucket"], data_cfg["path"], grounding_cfg)
        if not grounding_chunks:
            logger.error(
                "data.grounding is set but no corpus found under %s/%s — run "
                "index-knowledge.py --export-s3 to populate it first",
                data_cfg["path"], grounding_cfg.get("path", "knowledge/"))
            sys.exit(1)
        logger.info("Loaded %d grounding chunks for RAG-faithful generation",
                    len(grounding_chunks))

    if not synthetic_cfg.get("pairs", 0):
        logger.info("synthetic.pairs is 0: training on the labeled records only")
        records = []
    elif is_grounded:
        records = generate_grounded_freeform(
            grounding_chunks=grounding_chunks,
            model=synthetic_cfg["model"],
            endpoint=synthetic_cfg.get("endpoint", ""),
            target_pairs=synthetic_cfg["pairs"],
            domain=domain,
            labels=labels_config,
            auditor_instruction=auditor_instruction,
            abstention_ratio=abstention_ratio,
        )
    else:
        records = generate_synthetic(
            records=raw_content,
            model=synthetic_cfg["model"],
            endpoint=synthetic_cfg.get("endpoint", ""),
            target_pairs=synthetic_cfg["pairs"],
            domain=domain,
            tools=config.get("project", {}).get("domain", ""),
            labels=labels_config,
            output_format=gen_format,
        )
    logger.info("Generated %d training records", len(records))
    records = labeled_train + records

    if not records:
        logger.error("No training records generated")
        sys.exit(1)

    # Validate output format
    if is_grounded:
        # Grounded path: drop empty outputs, then run the hallucination filter
        # (every API identifier the output asserts must appear in its reference).
        nonempty = [r for r in records if r.get("output", "").strip()]
        before = _hallucination_rate(nonempty)
        valid = _validate_grounded(nonempty)
        after = _hallucination_rate(valid)
        dropped = len(records) - len(valid)
        logger.info(
            "Grounded validation: %d/%d kept; ungrounded-identifier rate "
            "%.1f%% -> %.1f%% after filtering",
            len(valid), len(records), before * 100, after * 100)
        if dropped:
            logger.warning("Dropped %d records (empty or ungrounded)", dropped)
    elif is_free_form:
        # For free-form, only drop empty outputs
        valid = [r for r in records if r.get("output", "").strip()]
        dropped = len(records) - len(valid)
        if dropped:
            logger.warning("Dropped %d records with empty output", dropped)
    elif is_scoring:
        # For scoring, keep only records whose output parses as a number in [0,1].
        valid = _validate_scoring(records)
        dropped = len(records) - len(valid)
        if dropped:
            logger.warning("Dropped %d records with non-numeric or out-of-range score", dropped)
    elif is_extraction:
        # For extraction, keep records with at least one well-formed entity whose
        # surface is an exact substring of the input.
        valid = _validate_extraction(records, _extract_entity_types(labels_config))
        dropped = len(records) - len(valid)
        if dropped:
            logger.warning("Dropped %d records with no valid entity spans", dropped)
    else:
        # For label output, require a non-empty label. Single-dimension
        # classification emits a bare label (no pipe); multi-dimension emits
        # pipe-separated labels. Both are valid as long as output is non-empty.
        valid = [r for r in records if r.get("output", "").strip()]
        dropped = len(records) - len(valid)
        if dropped:
            logger.warning("Dropped %d records with empty label output", dropped)
    records = valid

    if not records:
        logger.error("No valid records after validation")
        sys.exit(1)

    # Check label distribution (only meaningful for single-label output)
    if not is_free_form and not is_scoring and not is_extraction:
        _check_label_balance(records, labels_config)
    elif is_scoring:
        _check_score_distribution(records)
    elif is_extraction:
        _check_entity_coverage(records)

    # Phase 3: Generate eval data and write to S3
    bucket = data_cfg["bucket"]
    eval_cfg = data_cfg.get("evaluation") or {}

    if eval_cfg.get("model") and eval_cfg.get("pairs", 0):
        # Independent eval generation: different model, optionally different source data
        train_records = records  # all synthetic records go to training
        logger.info("Generating independent eval data with %s (%d pairs)...",
                     eval_cfg["model"], eval_cfg["pairs"])

        if is_grounded:
            # Mirror the training contract for eval, then measure the
            # hallucination rate on held-out data without filtering it away
            # (the metric is the signal we report).
            eval_records = generate_grounded_freeform(
                grounding_chunks=grounding_chunks,
                model=eval_cfg["model"],
                endpoint="",
                target_pairs=eval_cfg["pairs"],
                domain=domain,
                labels=labels_config,
                auditor_instruction=auditor_instruction,
                abstention_ratio=abstention_ratio,
            )
            eval_records = [r for r in eval_records if r.get("output", "").strip()]
            logger.info("Eval ungrounded-identifier rate: %.1f%% (%d records)",
                        _hallucination_rate(eval_records) * 100, len(eval_records))
        else:
            # Read eval-specific source data if configured, otherwise reuse training sources
            eval_sources = eval_cfg.get("sources", data_cfg.get("sources", []))
            eval_raw = read_raw_sources(data_cfg["bucket"], data_cfg["path"], eval_sources)
            if not eval_raw:
                eval_raw = raw_content  # fallback to training sources
            logger.info("Eval source files: %d", len(eval_raw))

            eval_records = generate_synthetic(
                records=eval_raw,
                model=eval_cfg["model"],
                endpoint="",
                target_pairs=eval_cfg["pairs"],
                domain=domain,
                tools=config.get("project", {}).get("domain", ""),
                labels=labels_config,
                output_format=gen_format,
            )
            # Both free-form and label output are valid when non-empty.
            if is_scoring:
                eval_valid = _validate_scoring(eval_records)
            elif is_extraction:
                eval_valid = _validate_extraction(eval_records, _extract_entity_types(labels_config))
            else:
                eval_valid = [r for r in eval_records if r.get("output", "").strip()]
            eval_dropped = len(eval_records) - len(eval_valid)
            if eval_dropped:
                logger.warning("Dropped %d eval records with empty output", eval_dropped)
            eval_records = eval_valid
        logger.info("Generated %d independent eval records", len(eval_records))
        if len(eval_records) < eval_cfg["pairs"]:
            logger.warning("The generated held-out set has %d of %d records; the rest failed or were dropped",
                           len(eval_records), eval_cfg["pairs"])
    else:
        # Fallback: split training data into train/eval
        split_ratio = data_cfg.get("split_ratio", 0.9)
        split_idx = int(len(records) * split_ratio)
        train_records = records[:split_idx]
        eval_records = records[split_idx:]

    # Every eval record says where it came from, so the report can score the
    # generated held-out set and any human-labeled set separately. A gap
    # between the two is the synthetic distribution drifting from real usage.
    for r in eval_records:
        r.setdefault("origin", "synthetic")
    labeled = read_labeled_records(bucket, data_cfg["path"], eval_cfg.get("labeled") or [])
    if labeled:
        instruction = next((r.get("instruction") for r in eval_records if r.get("instruction")), "")
        for r in labeled:
            r.setdefault("instruction", instruction)
        logger.info("Appending %d human-labeled eval records (origin=real)", len(labeled))
        eval_records = eval_records + labeled

    logger.info("Writing %d train / %d eval records to s3://%s/",
                len(train_records), len(eval_records), bucket)
    write_jsonl_to_s3(bucket, f"{project_name}/processed/train.jsonl", train_records)
    write_jsonl_to_s3(bucket, f"{project_name}/processed/eval.jsonl", eval_records)

    # Compute and store output token stats for serving configuration
    _write_output_stats(bucket, project_name, train_records)

    logger.info("Data pipeline complete")


# === Embedding (contrastive) pipeline ===

def _chunk_documents(raw_content, chunk_chars=1200, overlap=150, min_chars=200):
    """Split raw source files into retrieval-sized chunks.

    Each chunk becomes a "positive" document; Bedrock writes the queries it
    answers. Chunks are paragraph-aware (split on blank lines) and then packed
    to roughly chunk_chars so they fit comfortably under the encoder's token cap.
    """
    chunks = []
    for rec in raw_content:
        content = rec.get("content", "").strip()
        source = rec.get("source", "unknown")
        if len(content) < min_chars:
            if content:
                chunks.append({"text": content, "source": source})
            continue
        paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
        buf = ""
        for para in paragraphs:
            if len(buf) + len(para) + 2 > chunk_chars and len(buf) >= min_chars:
                chunks.append({"text": buf.strip(), "source": source})
                buf = buf[-overlap:] + "\n\n" + para
            else:
                buf = (buf + "\n\n" + para) if buf else para
        if len(buf.strip()) >= min_chars:
            chunks.append({"text": buf.strip(), "source": source})
    return chunks


def _generate_queries_for_chunk(backend, domain, chunk_text, n_queries):
    """Ask the backend for n_queries questions answerable by this chunk."""
    prompt = EMBEDDING_QUERY_PROMPT.format(
        domain=domain, chunk=chunk_text[:4000], n_queries=n_queries)
    response = _call_with_retry(backend, prompt)
    if not response:
        return []
    queries = []
    for line in response.strip().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            q = str(obj.get("query", "")).strip()
            if q:
                queries.append(q)
        except json.JSONDecodeError:
            continue
    return queries


def _expected_pairs(n_chunks, target_pairs, queries_per_chunk=3):
    """The most pairs a corpus of n_chunks gives for this target."""
    needed = min(n_chunks, (target_pairs + queries_per_chunk - 1) // queries_per_chunk)
    return min(needed * queries_per_chunk, target_pairs)
def _monotonic():
    return time.monotonic()
def _pause(seconds):
    time.sleep(seconds)
# Jitter for the round pauses. Its own generator, so the global random state
# stays as the caller left it.
_JITTER = random.Random()
def _generate_pairs(raw_content, model, endpoint, target_pairs, domain, queries_per_chunk=3):
    """Generate (query, positive) pairs by writing queries for each doc chunk.
    Returns the pairs and the full chunk corpus. See _generate_pairs_stats for
    the counts that go with them."""
    pairs, chunks, _ = _generate_pairs_stats(
        raw_content, model, endpoint, target_pairs, domain, queries_per_chunk)
    return pairs, chunks
def _generate_pairs_stats(raw_content, model, endpoint, target_pairs, domain, queries_per_chunk=3):
    """_generate_pairs plus a dict of what the run did: expected (the most pairs
    this corpus and target can give), chunks, rounds, seconds and the error
    tally of this run."""
    backend = _select_backend(model, endpoint)
    concurrency = _calculate_concurrency(model) if not endpoint else 20
    chunks = _chunk_documents(raw_content)
    stats = {"expected": 0, "chunks": len(chunks), "rounds": 0, "seconds": 0.0, "errors": {}}
    if not chunks:
        return [], [], stats
    logger.info("Chunked corpus into %d document chunks", len(chunks))
    # Only process as many chunks as needed to hit the target pair count.
    needed_chunks = min(len(chunks), (target_pairs + queries_per_chunk - 1) // queries_per_chunk)
    stats["expected"] = _expected_pairs(len(chunks), target_pairs, queries_per_chunk)
    # Fixed seed, so the same corpus always yields the same chunks in the same
    # order. Two accounts running this pipeline then mine the same documents in
    # the same order, which is what makes their recall numbers comparable. The
    # questions still come from a model call per chunk, so how many pairs each
    # chunk yields varies, and with it where the train/eval split lands.
    selected = random.Random(CHUNK_SAMPLE_SEED).sample(chunks, needed_chunks)
    # Results are collected by selection order, not by completion order, so the
    # pair order (and with it the train/eval split below) does not depend on
    # which thread finishes first. A round fills the same slots.
    per_chunk = [[] for _ in selected]
    def run_pass(indices):
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {
                pool.submit(_generate_queries_for_chunk, backend, domain,
                            selected[i]["text"], queries_per_chunk): i
                for i in indices
            }
            done = 0
            for future in as_completed(futures):
                index = futures[future]
                done += 1
                try:
                    queries = future.result()
                except Exception as e:
                    logger.warning("Query generation failed: %s", e)
                    continue
                per_chunk[index] = queries
                if done % 25 == 0:
                    logger.info("  %d/%d chunks processed, %d pairs so far",
                                done, len(futures), sum(len(q) for q in per_chunk))
    started = _monotonic()
    errors_at_start = ERROR_TALLY.snapshot()
    run_pass(range(len(selected)))
    # Rounds: only the chunks without questions, and only while the errors
    # since the last pass include one that waiting can fix.
    deadline = _monotonic() + PAIR_RETRY_BUDGET_S
    since = errors_at_start
    while True:
        missing = [i for i, queries in enumerate(per_chunk) if not queries]
        recent = _tally_since(since, ERROR_TALLY.snapshot())
        if not missing or not (set(recent) & RETRYABLE_CODES):
            break
        remaining = deadline - _monotonic()
        if remaining <= 0:
            break
        pause = ROUND_PAUSES_S[min(stats["rounds"], len(ROUND_PAUSES_S) - 1)]
        pause = min(pause + _JITTER.uniform(0, ROUND_JITTER_S), remaining)
        stats["rounds"] += 1
        logger.info("round %d: %d of %d chunks still without questions; last errors %s; "
                    "next try in %ds", stats["rounds"], len(missing), len(selected),
                    _format_tally(recent), pause)
        _pause(pause)
        since = ERROR_TALLY.snapshot()
        run_pass(missing)
    stats["seconds"] = _monotonic() - started
    stats["errors"] = _tally_since(errors_at_start, ERROR_TALLY.snapshot())
    pairs = [{"query": q, "positive": chunk["text"], "source": chunk.get("source", "")}
             for chunk, queries in zip(selected, per_chunk) for q in queries]
    # Return both the pairs and the full chunk corpus (used as the retrieval
    # index for eval recall@k).
    return pairs[:target_pairs], chunks, stats
def _chunk_split_index(pairs, index):
    """Move a train/eval split point back to a chunk boundary.

    The pairs arrive grouped by the chunk their queries were written for, and
    one chunk yields as many queries as the model returned for it. Splitting
    between chunks keeps every query for a chunk on the same side of the line.
    A chunk on both sides would put a training document in the test set, and
    the recall measured on it would read high for the wrong reason.
    """
    if index <= 0 or index >= len(pairs):
        return index
    start = index
    while index > 0 and pairs[index]["positive"] == pairs[index - 1]["positive"]:
        index -= 1
    # A corpus that produced a single chunk has no boundary to split on.
    return index if index > 0 else start


# The trainer locates a held-out pair's answer document by exact chunk text
# (there is no chunk id), and it appends an answer it cannot find to the
# retrieval index. A committed pair whose document was edited since the pair
# was written would therefore still be scored, against text no source holds
# any more, and recall would drift without a word. So the pipeline counts the
# committed pairs it cannot match and fails above this share of them.
#
# The unit is pairs, not documents. For the shipped retriever set, 42 pairs
# over 14 documents, each document answers three pairs, so one edited document
# is 7.1 per cent and fails the stage. That is the intended reading: once a
# document has changed, recall measured on the pairs that point at it cannot
# be compared with another account's run. A share below the limit means a pair
# or two lost their text to a small edit, which is reported and allowed.
COMMITTED_PAIR_DRIFT_LIMIT = 0.05


def _check_committed_positives(labeled, chunks, bucket, data_cfg, eval_cfg):
    """Fail when too many committed pairs no longer match a chunk of the
    configured sources. The answer documents of a committed set usually come
    from data.evaluation.sources, which the committed path does not otherwise
    read, so those documents are chunked here as well."""
    known = {c["text"] for c in chunks}
    eval_sources = eval_cfg.get("sources") or []
    if eval_sources:
        known |= {c["text"] for c in
                  _chunk_documents(read_raw_sources(bucket, data_cfg["path"], eval_sources))}
    missing = sum(1 for r in labeled if r["positive"] not in known)
    if not missing:
        logger.info("All %d committed eval pairs match a chunk of the current corpus", len(labeled))
        return
    share = missing / len(labeled)
    where = "data.sources" + (" or data.evaluation.sources" if eval_sources else "")
    msg = (f"{missing} of {len(labeled)} committed eval pairs ({share:.1%}) have no matching chunk "
           f"under {where}: those documents changed since the pairs were written")
    if share > COMMITTED_PAIR_DRIFT_LIMIT:
        logger.error("%s. Regenerate the committed pairs or restore the documents; recall measured "
                     "now would not be comparable with any other run.", msg)
        sys.exit(1)
    logger.warning("%s. Their recall is measured against the committed text, not against any "
                   "current document.", msg)


PREBUILT_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
def _corpus_sha256(chunks):
    """Hash of the chunk texts, one per line, in chunk order."""
    return hashlib.sha256("\n".join(c["text"] for c in chunks).encode("utf-8")).hexdigest()
def _prebuilt_keys(data_path, project_name):
    base = f"{data_path.rstrip('/')}/prebuilt/{project_name}/"
    return base + "manifest.json", base + "train.jsonl"
def _positive_int(value):
    return isinstance(value, int) and not isinstance(value, bool) and value > 0
def _read_prebuilt_pairs(bucket, data_path, project_name, chunks, expected, target_pairs):
    """Return the prebuilt training pairs, or None to generate them.
    The pairs sit at <data_path>prebuilt/<project>/{manifest.json,train.jsonl}.
    Every check that fails logs one WARNING (an absent manifest logs INFO) and
    returns None, so a bad file never stops the run. The checks, in order: the
    manifest is version 1 for this project with positive counts and 64-digit
    hashes; train.jsonl has the stated size and sha256; its chunks are the
    chunks of the sources this run just read; every line is a pair; the line
    count is the stated count; every positive is one of those chunks; and the
    count is at least MIN_PAIR_SHARE of the expected pairs."""
    manifest_key, train_key = _prebuilt_keys(data_path, project_name)
    s3 = boto3.client("s3")
    def warn(reason):
        logger.warning("Prebuilt pairs at s3://%s/%s not used (%s); generating", bucket, train_key, reason)
    def fetch(key):
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    try:
        raw_manifest = fetch(manifest_key)
    except ClientError as e:
        code = e.response.get("Error", {}).get("Code", "")
        if code in ("NoSuchKey", "404", "NotFound"):
            logger.info("No prebuilt pairs at s3://%s/%s; generating", bucket, manifest_key)
        else:
            warn(f"reading the manifest failed: {code or 'ClientError'}")
        return None
    except Exception as e:
        warn(f"reading the manifest failed: {type(e).__name__}")
        return None
    try:
        manifest = json.loads(raw_manifest)
    except ValueError:
        warn("the manifest is not JSON")
        return None
    if not isinstance(manifest, dict) or manifest.get("version") != PREBUILT_VERSION:
        warn("the manifest version is not 1")
        return None
    if manifest.get("project") != project_name:
        warn("the manifest is for another project")
        return None
    for field in ("pairs", "bytes", "chunks"):
        if not _positive_int(manifest.get(field)):
            warn(f"manifest {field} is not a positive integer")
            return None
    for field in ("sha256", "corpus_sha256"):
        value = manifest.get(field)
        if not isinstance(value, str) or not _SHA256_RE.match(value):
            warn(f"manifest {field} is not 64 lowercase hex digits")
            return None
    try:
        body = fetch(train_key)
    except Exception as e:
        code = e.response.get("Error", {}).get("Code", "") if isinstance(e, ClientError) else type(e).__name__
        warn(f"reading train.jsonl failed: {code}")
        return None
    if len(body) != manifest["bytes"]:
        warn("train.jsonl size differs from the manifest")
        return None
    if hashlib.sha256(body).hexdigest() != manifest["sha256"]:
        warn("train.jsonl sha256 differs from the manifest")
        return None
    if _corpus_sha256(chunks) != manifest["corpus_sha256"]:
        warn("the pairs were written for other source documents")
        return None
    known = {c["text"] for c in chunks}
    pairs = []
    try:
        for line in body.decode("utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if (not isinstance(obj, dict)
                    or not isinstance(obj.get("query"), str) or not obj["query"].strip()
                    or not isinstance(obj.get("positive"), str) or not obj["positive"].strip()):
                warn("a line is not a (query, positive) pair")
                return None
            if obj["positive"] not in known:
                warn("a pair points at a document that is not in the sources")
                return None
            pairs.append(obj)
    except ValueError:
        warn("train.jsonl has a line that is not JSON")
        return None
    if len(pairs) != manifest["pairs"]:
        warn("the line count differs from the manifest")
        return None
    if len(pairs) < MIN_PAIR_SHARE * expected:
        warn(f"{len(pairs)} pairs is under {MIN_PAIR_SHARE:.0%} of the {expected} expected")
        return None
    logger.info("Using %d prebuilt pairs from s3://%s/%s (commit %s, written %s); "
                "no Bedrock calls for training pairs", len(pairs), bucket, train_key,
                str(manifest.get("commit", ""))[:12] or "unknown", manifest.get("generatedAt", "unknown"))
    return pairs[:target_pairs]
def _read_local_sources(sources_dir, data_path, sources):
    """The records read_raw_sources builds from the bucket, built from the files
    the upload script copies there (every *.txt under each source path). A
    record's source is the S3 key the file gets, and the records of one source
    are sorted by key, which is the order S3 lists them in (UTF-8 byte order,
    the same as sorting the strings). That keeps the chunk list, and with it
    the seeded chunk sample, the same as in a Job."""
    records = []
    for source in sources:
        rel = source.get("path", "").lstrip("/")
        root = os.path.join(sources_dir, rel)
        found = []
        for dirpath, _dirs, files in os.walk(root):
            for name in files:
                if name.endswith(".txt"):
                    sub = os.path.relpath(os.path.join(dirpath, name), sources_dir)
                    found.append(f"{data_path.rstrip('/')}/{sub.replace(os.sep, '/')}")
        for key in sorted(found):
            local = os.path.join(sources_dir, key[len(data_path.rstrip("/")) + 1:])
            with open(local, "rb") as f:
                content = f.read().decode("utf-8", errors="replace").strip()
            if content:
                records.append({"source": key, "content": content})
    return records
def pairs_only(argv):
    """Write the training pairs of a retriever project and their manifest, with
    no S3 access to the project's bucket. Used by the central prep build.
    Exit status 0 when the pairs hold at least MIN_PAIR_SHARE of the expected
    count, 1 otherwise."""
    ap = argparse.ArgumentParser(prog="main.py --pairs-only")
    ap.add_argument("--pairs-only", action="store_true")
    ap.add_argument("--config", required=True)
    ap.add_argument("--sources-dir", required=True,
                    help="local directory that holds what data.path holds in the bucket")
    ap.add_argument("--data-path", default="", help="data.path; default is the config's")
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest", required=True)
    args = ap.parse_args(argv)
    with open(args.config, encoding="utf-8") as f:
        config = yaml.safe_load(f)
    project = config["project"]
    if project.get("task") != "embedding":
        logger.error("--pairs-only needs project.task: embedding")
        return 1
    data_cfg = config["data"]
    data_path = args.data_path or data_cfg["path"]
    synthetic = data_cfg.get("synthetic") or {}
    target = synthetic.get("pairs", 0)
    model = synthetic.get("model") or os.environ.get("SLEMIFY_BEDROCK_MODEL") or DEFAULT_PAIRS_MODEL
    if not target:
        logger.error("synthetic.pairs is required")
        return 1
    raw = _read_local_sources(args.sources_dir, data_path, data_cfg.get("sources", []))
    if not raw:
        logger.error("no *.txt source files under %s for the sources in %s", args.sources_dir, args.config)
        return 1
    logger.info("Read %d source files from %s", len(raw), args.sources_dir)
    pairs, chunks, stats = _generate_pairs_stats(
        raw_content=raw, model=model, endpoint=synthetic.get("endpoint", ""),
        target_pairs=target, domain=project["domain"])
    failure = _pair_floor_failure(pairs, stats, model)
    if failure:
        logger.error("%s", failure["message"])
        return 1
    body = ("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs)).encode("utf-8")
    with open(args.out, "wb") as f:
        f.write(body)
    manifest = {
        "version": PREBUILT_VERSION, "project": project["name"],
        "tag": os.environ.get("RELEASE_TAG", ""),
        "commit": os.environ.get("CODEBUILD_RESOLVED_SOURCE_VERSION", ""),
        "model": model, "pairs": len(pairs), "chunks": len(chunks),
        "expected": stats["expected"], "bytes": len(body),
        "sha256": hashlib.sha256(body).hexdigest(),
        "corpus_sha256": _corpus_sha256(chunks),
        "generatedAt": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    with open(args.manifest, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    logger.info("Wrote %d pairs from %d chunks (%d bytes) in %d rounds", len(pairs), len(chunks),
                len(body), stats["rounds"])
    return 0
def _pair_floor_failure(pairs, stats, model):
    """Return the failure record when the run holds too few pairs, else None.
    With fewer than MIN_PAIR_SHARE of the expected pairs, training module 2 on
    the result would look like a success and measure nothing."""
    expected = stats["expected"]
    floor = int(math.ceil(MIN_PAIR_SHARE * expected))
    if pairs and len(pairs) >= floor:
        return None
    minutes = stats["seconds"] / 60.0
    errors = _format_tally(stats["errors"])
    if expected:
        message = (
            f"Generated {len(pairs)} of {expected} expected pairs from {stats['chunks']} chunks "
            f"after {stats['rounds']} rounds over {minutes:.0f} min. Bedrock errors: {errors} "
            f"(primary {primary_region()}, fallback {fallback_region()}). "
            f"Stopping below {floor} pairs. Check the Bedrock service health for {model} "
            "and rerun the data stage: slemify deploy --config <your expert.yaml> --until data")
    else:
        message = "No (query, positive) pairs generated: the sources gave no document chunks"
    return {
        "version": 1, "message": message, "model": model, "pairs": len(pairs),
        "expected": expected, "floor": floor, "chunks": stats["chunks"],
        "rounds": stats["rounds"], "minutes": round(minutes, 1),
        "errors": stats["errors"], "primaryRegion": primary_region(),
        "fallbackRegion": fallback_region(),
        "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
def _failure_key(project_name):
    return f"{project_name}/processed/data-failure.json"
def _clear_failure_record(bucket, project_name):
    """Remove an earlier run's data-failure.json, so a run that succeeds leaves
    none behind. Never fails the run."""
    try:
        boto3.client("s3").delete_object(Bucket=bucket, Key=_failure_key(project_name))
    except Exception as e:
        logger.warning("Could not remove the old %s: %s", _failure_key(project_name), e)
def _write_failure_record(bucket, project_name, record):
    """Keep the cause where the build can read it. The Job controller deletes
    the failed pods, so their logs are gone by the time anyone looks."""
    try:
        boto3.client("s3").put_object(
            Bucket=bucket, Key=_failure_key(project_name),
            Body=json.dumps(record).encode("utf-8"))
    except Exception as e:
        logger.warning("Could not write %s: %s", _failure_key(project_name), e)
def run_embedding_pipeline(config, data_cfg, project_name, domain, raw_content, synthetic_cfg):
    """Generate contrastive (query, positive) pairs and a retrieval corpus.

    Writes:
      <project>/processed/train.jsonl  — {query, positive} pairs for training
      <project>/processed/eval.jsonl   — {query, positive, source} held-out pairs
      <project>/processed/corpus.jsonl — {text, source} all chunks (eval index)

    The held-out set comes from data.evaluation. With labeled set and pairs at
    0 it is the committed pairs and nothing else, which is what makes recall
    comparable between accounts: the questions are read from the repository
    instead of written by a model call per account.
    """
    if not synthetic_cfg.get("model") or not synthetic_cfg.get("pairs", 0):
        logger.error("synthetic.model and synthetic.pairs are required")
        sys.exit(1)
    if not raw_content:
        logger.error("task=embedding requires source documents to mine pairs from")
        sys.exit(1)

    bucket = data_cfg["bucket"]
    _clear_failure_record(bucket, project_name)
    chunks = _chunk_documents(raw_content)
    pairs = _read_prebuilt_pairs(
        bucket, data_cfg["path"], project_name, chunks,
        _expected_pairs(len(chunks), synthetic_cfg["pairs"]), synthetic_cfg["pairs"])
    if pairs:
        logger.info("Using %d prebuilt pairs from %d chunks", len(pairs), len(chunks))
    else:
        logger.info("Generating %d (query, positive) pairs via %s...",
                    synthetic_cfg["pairs"], synthetic_cfg["model"])
        pairs, chunks, stats = _generate_pairs_stats(
            raw_content=raw_content,
            model=synthetic_cfg["model"],
            endpoint=synthetic_cfg.get("endpoint", ""),
            target_pairs=synthetic_cfg["pairs"],
            domain=domain,
        )
        failure = _pair_floor_failure(pairs, stats, synthetic_cfg["model"])
        if failure:
            logger.error("%s", failure["message"])
            _write_failure_record(bucket, project_name, failure)
            sys.exit(1)
        if len(pairs) < stats["expected"]:
            logger.warning("Generated %d of %d expected pairs, above the floor of %d. Bedrock errors: %s",
                           len(pairs), stats["expected"], int(math.ceil(MIN_PAIR_SHARE * stats["expected"])),
                           _format_tally(stats["errors"]))
        logger.info("Generated %d pairs from %d chunks", len(pairs), len(chunks))
    # Independent eval: committed pairs when evaluation.labeled is set and
    # evaluation.pairs is 0, then a separate eval source/model when configured,
    # otherwise a held-out slice of the generated pairs.
    eval_cfg = data_cfg.get("evaluation") or {}
    labeled = read_labeled_records(bucket, data_cfg["path"], eval_cfg.get("labeled") or [])
    labeled = [r for r in labeled if r.get("query") and r.get("positive")]
    if labeled:
        _check_committed_positives(labeled, chunks, bucket, data_cfg, eval_cfg)
    if labeled and not eval_cfg.get("pairs", 0):
        # Committed pairs only. Recall is then measured on the same questions
        # against the same documents in every account, because nothing in the
        # held-out set came from a model call. The training pairs come from
        # the central prebuilt file when it is present and are otherwise
        # written per account, in which case the tuned encoder differs between
        # accounts even though the measurement does not.
        logger.info("evaluation.pairs is 0: holding out the %d committed pairs only", len(labeled))
        train_pairs, eval_pairs = pairs, []
    elif eval_cfg.get("model") and eval_cfg.get("pairs", 0):
        eval_sources = eval_cfg.get("sources", data_cfg.get("sources", []))
        eval_raw = read_raw_sources(bucket, data_cfg["path"], eval_sources) or raw_content
        eval_pairs, _ = _generate_pairs(
            raw_content=eval_raw, model=eval_cfg["model"], endpoint="",
            target_pairs=eval_cfg["pairs"], domain=domain)
        train_pairs = pairs
    else:
        split_ratio = data_cfg.get("split_ratio", 0.9)
        split_idx = _chunk_split_index(pairs, int(len(pairs) * split_ratio))
        train_pairs = pairs[:split_idx]
        eval_pairs = pairs[split_idx:]

    if not eval_pairs and not labeled:
        # Guarantee a non-empty eval set even for tiny corpora.
        eval_pairs = train_pairs[-max(1, len(train_pairs) // 10):]
    for pr in eval_pairs:
        pr.setdefault("origin", "synthetic")
    if labeled:
        # The origin comes from the records, not from this line. A committed
        # retriever pair keeps "synthetic", because a model wrote the question,
        # and a hand-labeled set keeps "real". The report scores the two
        # origins separately, so a log that named one of them would misreport
        # what was held out.
        origins = ", ".join(sorted({r.get("origin", "") for r in labeled if r.get("origin")}))
        logger.info("Holding out %d committed eval pairs (origin=%s) with %d generated ones",
                    len(labeled), origins or "unset", len(eval_pairs))
        eval_pairs = eval_pairs + labeled

    logger.info("Writing %d train / %d eval pairs and %d-chunk corpus to s3://%s/",
                len(train_pairs), len(eval_pairs), len(chunks), bucket)
    write_jsonl_to_s3(bucket, f"{project_name}/processed/train.jsonl", train_pairs)
    write_jsonl_to_s3(bucket, f"{project_name}/processed/eval.jsonl", eval_pairs)
    write_jsonl_to_s3(bucket, f"{project_name}/processed/corpus.jsonl", chunks)
    logger.info("Embedding data pipeline complete")


# === S3 I/O ===

def read_raw_sources(bucket: str, path: str, sources: list[dict]) -> list[dict]:
    s3 = boto3.client("s3")
    records = []
    for source in sources:
        prefix = f"{path.rstrip('/')}/{source.get('path', '').lstrip('/')}"
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                try:
                    resp = s3.get_object(Bucket=bucket, Key=key)
                    content = resp["Body"].read().decode("utf-8", errors="replace").strip()
                    if content:
                        records.append({"source": key, "content": content})
                except Exception as e:
                    logger.warning("Failed to read %s: %s", key, e)
    return records


def read_labeled_records(bucket: str, path: str, sources: list[dict],
                         origin: str = "real") -> list[dict]:
    """Read labeled records (JSONL, one object per line) from the given paths
    under data.path and tag them with origin: "real" for the human-labeled
    held-out set (data.evaluation.labeled), "labeled" for committed training
    records (data.synthetic.labeled)."""
    records = []
    for raw in read_raw_sources(bucket, path, sources):
        for line in raw["content"].splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("Skipping non-JSON line in %s", raw["source"])
                continue
            if not isinstance(obj, dict):
                continue
            # A record that states its own origin keeps it. The committed
            # retriever pairs were written by a model, so they stay
            # "synthetic": the report compares the two origins, and calling
            # model-written questions "real" would make that comparison lie.
            obj.setdefault("origin", origin)
            records.append(obj)
    return records


def write_jsonl_to_s3(bucket: str, key: str, records: list[dict]):
    s3 = boto3.client("s3")
    body = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
    s3.put_object(Bucket=bucket, Key=key, Body=body.encode("utf-8"))


def _write_output_stats(bucket: str, project_name: str, records: list[dict]):
    """Compute output token stats and write to S3 for serving config.

    Estimates token count as chars/4 (rough approximation for English text).
    Stores max, avg, p95 output tokens so the serving stage can set
    max_tokens and reasoning_budget based on actual data.
    """
    outputs = [r.get("output", "") for r in records if r.get("output")]
    if not outputs:
        return
    # Approximate tokens as chars / 4
    token_counts = sorted(len(o) // 4 for o in outputs)
    n = len(token_counts)
    stats = {
        "max_output_tokens": token_counts[-1],
        "avg_output_tokens": round(sum(token_counts) / n),
        "p95_output_tokens": token_counts[int(n * 0.95)],
        "sample_count": n,
    }
    s3 = boto3.client("s3")
    s3.put_object(
        Bucket=bucket,
        Key=f"{project_name}/processed/output_stats.json",
        Body=json.dumps(stats).encode("utf-8"))
    logger.info("Output stats: max=%d, avg=%d, p95=%d tokens",
                stats["max_output_tokens"], stats["avg_output_tokens"],
                stats["p95_output_tokens"])


# === Synthetic Generation ===

def generate_synthetic(records, model, endpoint, target_pairs, domain, tools=None, labels=None, output_format="pipe_delimited"):
    backend = _select_backend(model, endpoint)
    concurrency = _calculate_concurrency(model) if not endpoint else 20

    tool_description = tools if isinstance(tools, str) else "\n".join(
        f"- {t.get('name', '')}: {t.get('description', '')}" for t in (tools or [])
    )

    n_batches = (target_pairs + BATCH_SIZE - 1) // BATCH_SIZE
    logger.info("Generating %d pairs in %d batches of %d (concurrency=%d, format=%s)",
                target_pairs, n_batches, BATCH_SIZE, concurrency, output_format)

    all_records = []
    failed = 0

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {}
        for i in range(n_batches):
            batch_size = min(BATCH_SIZE, target_pairs - (i * BATCH_SIZE))
            # Sample different source files per batch for better coverage
            batch_samples = _format_source_samples(records, max_samples=10)
            if output_format == "free_form":
                prompt = FREEFORM_GENERATION_PROMPT.format(
                    domain=domain,
                    tool_description=tool_description or "(not specified)",
                    source_samples=batch_samples or "(no source data)",
                    batch_size=batch_size,
                    output_guidelines=_extract_output_guidelines(domain, labels),
                )
            elif output_format == "scoring":
                prompt = SCORING_GENERATION_PROMPT.format(
                    domain=domain,
                    tool_description=tool_description or "(not specified)",
                    source_samples=batch_samples or "(no source data)",
                    batch_size=batch_size,
                    scoring_guidelines=_extract_scoring_guidelines(domain),
                )
            elif output_format == "extraction":
                prompt = EXTRACTION_GENERATION_PROMPT.format(
                    domain=domain,
                    tool_description=tool_description or "(not specified)",
                    source_samples=batch_samples or "(no source data)",
                    batch_size=batch_size,
                    entity_types=_extract_entity_types_prompt(labels),
                )
            else:
                prompt = GENERATION_PROMPT.format(
                    domain=domain,
                    tool_description=tool_description or "(not specified)",
                    source_samples=batch_samples or "(no source data)",
                    batch_size=batch_size,
                    valid_labels=_extract_valid_labels(domain, labels),
                )
            future = pool.submit(_call_with_retry, backend, prompt)
            futures[future] = (i, batch_size)

        for future in as_completed(futures):
            batch_idx, expected = futures[future]
            try:
                response = future.result()
                if not response:
                    failed += 1
                    continue
                batch_records = _parse_jsonl(response)
                all_records.extend(batch_records)
                logger.info("Batch %d/%d: %d/%d valid",
                            batch_idx + 1, n_batches, len(batch_records), expected)
                sys.stderr.flush()
            except Exception as e:
                failed += 1
                logger.warning("Batch %d failed: %s", batch_idx, e)

    logger.info("Done: %d valid, %d batches failed", len(all_records), failed)
    return all_records[:target_pairs]


# === Grounded free-form generation (RAG-faithful auditor) ===

def read_grounding_corpus(bucket, path, grounding_cfg):
    """Load the retrieval corpus used at serving time so training can ground in it.

    The corpus is the same chunked, authoritative documentation that
    index-knowledge.py indexes into OpenSearch for RAG, exported to S3 as JSONL
    ({"text", "source", "section"} per line). Training on these exact chunks is
    what aligns the auditor's training contract with its serving contract.
    """
    corpus_path = grounding_cfg.get("path", "knowledge/")
    prefix = f"{path.rstrip('/')}/{corpus_path.lstrip('/')}"
    s3 = boto3.client("s3")
    chunks = []
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith(".jsonl"):
                continue
            try:
                body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
                for line in body.decode("utf-8", errors="replace").splitlines():
                    line = line.strip()
                    if not line.startswith("{"):
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    text = str(rec.get("text", "")).strip()
                    if len(text) >= 80:
                        chunks.append({
                            "text": text,
                            "source": str(rec.get("source", "")),
                            "section": str(rec.get("section", "")),
                        })
            except Exception as e:
                logger.warning("Failed to read grounding corpus %s: %s", key, e)
    return chunks


def _format_reference(chunks):
    """Render selected corpus chunks into a single reference block body."""
    parts = []
    for c in chunks:
        header = " / ".join(p for p in (c.get("source", ""), c.get("section", "")) if p)
        body = c.get("text", "").strip()
        parts.append(f"[{header}]\n{body}" if header else body)
    return "\n\n---\n\n".join(parts)


def generate_grounded_freeform(
    grounding_chunks, model, endpoint, target_pairs, domain, labels,
    auditor_instruction, abstention_ratio=0.15, chunks_per_example=2,
):
    """Generate RAG-grounded {instruction, input, output} pairs for the auditor.

    Each pair embeds a REFERENCE DOCUMENTATION block (real corpus chunks) and a
    USER QUERY block in the input — matching the serving prompt exactly — and an
    output that must be supported by that reference. A fraction of examples are
    abstention cases (reference does not cover the question) to teach the model
    to say "not in the docs" instead of hallucinating.
    """
    if not grounding_chunks:
        logger.error("Grounded generation requires a non-empty grounding corpus")
        return []

    backend = _select_backend(model, endpoint)
    concurrency = _calculate_concurrency(model) if not endpoint else 20
    guidelines = _extract_output_guidelines(domain, labels)

    n_batches = (target_pairs + BATCH_SIZE - 1) // BATCH_SIZE
    n_abstain = int(round(n_batches * abstention_ratio))
    logger.info(
        "Grounded generation: %d pairs in %d batches (%d abstention), "
        "corpus=%d chunks, concurrency=%d",
        target_pairs, n_batches, n_abstain, len(grounding_chunks), concurrency)

    def _build_prompt(batch_idx, batch_size):
        k = min(chunks_per_example, len(grounding_chunks))
        selected = random.sample(grounding_chunks, k)
        reference = _format_reference(selected)
        is_abstain = batch_idx < n_abstain
        template = GROUNDED_ABSTENTION_PROMPT if is_abstain else GROUNDED_FREEFORM_PROMPT
        kwargs = dict(
            domain=domain,
            reference=reference[:8000],
            batch_size=batch_size,
            auditor_instruction=auditor_instruction,
            ref_open=REFERENCE_OPEN, ref_close=REFERENCE_CLOSE,
            query_open=QUERY_OPEN, query_close=QUERY_CLOSE,
        )
        if not is_abstain:
            kwargs["output_guidelines"] = guidelines
        return template.format(**kwargs)

    all_records = []
    failed = 0
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {}
        for i in range(n_batches):
            batch_size = min(BATCH_SIZE, target_pairs - (i * BATCH_SIZE))
            future = pool.submit(_call_with_retry, backend, _build_prompt(i, batch_size))
            futures[future] = (i, batch_size)
        for future in as_completed(futures):
            batch_idx, expected = futures[future]
            try:
                response = future.result()
                if not response:
                    failed += 1
                    continue
                batch_records = _parse_jsonl(response)
                all_records.extend(batch_records)
                logger.info("Grounded batch %d/%d: %d/%d valid",
                            batch_idx + 1, n_batches, len(batch_records), expected)
            except Exception as e:
                failed += 1
                logger.warning("Grounded batch %d failed: %s", batch_idx, e)

    logger.info("Grounded generation done: %d valid, %d batches failed",
                len(all_records), failed)
    return all_records[:target_pairs]


# Identifiers that carry domain-specific meaning and are the usual vectors for
# hallucination: namespaced label/annotation keys and apiVersions (anything with
# a "/"), e.g. karpenter.sh/capacity-type, karpenter.k8s.aws/instance-category,
# topology.kubernetes.io/zone, karpenter.sh/v1, keda.sh/v1alpha1, autoscaling/v2.
_IDENTIFIER_RE = re.compile(r"\b[a-z0-9][a-z0-9.]*\.[a-z]{2,}/[A-Za-z0-9][A-Za-z0-9._-]*\b")
# Generic identifiers that are always valid even if a given reference chunk does
# not happen to mention them. Kept deliberately tiny — the point is to force the
# output to stay within the supplied evidence.
_IDENTIFIER_ALLOWLIST = {"apps/v1", "v1", "batch/v1"}


def _extract_domain_identifiers(text):
    """Pull namespaced API identifiers (label keys, apiVersions) from text."""
    return {m.group(0) for m in _IDENTIFIER_RE.finditer(text or "")}


def _reference_text(record):
    """Return the reference-block body of a grounded training input."""
    inp = record.get("input", "")
    start = inp.find(REFERENCE_OPEN)
    end = inp.find(REFERENCE_CLOSE)
    if start != -1 and end != -1 and end > start:
        return inp[start + len(REFERENCE_OPEN):end]
    # Fall back to the whole input (the user query may legitimately contain the
    # identifier being audited).
    return inp


def _validate_grounded(records):
    """Drop records whose output asserts API identifiers absent from their input.

    This is the anti-hallucination filter: every namespaced identifier the
    output mentions must appear in the record's own reference block (or the small
    allowlist). The user query is included as valid grounding too, so the auditor
    can correctly name a wrong identifier the user pasted while flagging it.
    """
    valid, dropped = [], []
    for r in records:
        out = r.get("output", "").strip()
        if not out:
            dropped.append(r)
            continue
        grounding = _reference_text(r) + "\n" + r.get("input", "")
        grounded_ids = _extract_domain_identifiers(grounding) | _IDENTIFIER_ALLOWLIST
        out_ids = _extract_domain_identifiers(out)
        ungrounded = {i for i in out_ids if i not in grounded_ids}
        if ungrounded:
            dropped.append(r)
        else:
            valid.append(r)
    if dropped:
        logger.warning(
            "Hallucination filter dropped %d/%d records asserting ungrounded "
            "identifiers", len(dropped), len(records))
    return valid


def _hallucination_rate(records):
    """Fraction of records whose output introduces ungrounded identifiers."""
    if not records:
        return 0.0
    bad = 0
    for r in records:
        grounding = _reference_text(r) + "\n" + r.get("input", "")
        grounded_ids = _extract_domain_identifiers(grounding) | _IDENTIFIER_ALLOWLIST
        out_ids = _extract_domain_identifiers(r.get("output", ""))
        if any(i not in grounded_ids for i in out_ids):
            bad += 1
    return bad / len(records)


# === Parsing & Helpers ===

def _parse_jsonl(response):
    if not response:
        return []
    response = response.strip()
    if response.startswith("```"):
        parts = response.split("```")
        response = parts[1] if len(parts) >= 2 else response
        if response.startswith("json") or response.startswith("jsonl"):
            response = response.split("\n", 1)[1] if "\n" in response else ""
    records = []
    for line in response.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and obj.get("output") is not None and obj.get("input"):
                records.append({
                    "instruction": str(obj.get("instruction", "")).strip(),
                    "input": str(obj.get("input", "")).strip(),
                    "output": str(obj.get("output", "")).strip(),
                })
        except json.JSONDecodeError:
            continue
    return records


def _format_source_samples(records, max_samples=10):
    if not records:
        return ""
    samples = random.sample(records, min(max_samples, len(records)))
    return "\n---\n".join(
        f"[{r.get('source', 'unknown')}]\n{r.get('content', '')[:500]}"
        for r in samples
    )


def _check_label_balance(records, labels_config=None, min_per_class=50):
    """Check label distribution and warn about underrepresented classes."""
    from collections import Counter
    dist = Counter()
    for r in records:
        out = r.get("output", "").strip()
        label = out.split("|")[0].strip() if "|" in out else out
        dist[label] = dist.get(label, 0) + 1

    total = len(records)
    logger.info("Label distribution (%d records):", total)
    for label, count in dist.most_common():
        pct = count / total * 100
        marker = " ⚠ LOW" if count < min_per_class else ""
        logger.info("  %s: %d (%.1f%%)%s", label, count, pct, marker)

    if labels_config and isinstance(labels_config, dict):
        first_field = next(iter(labels_config.values()), [])
        if isinstance(first_field, list):
            expected = set(str(v).lower() for v in first_field)
            actual = set(dist.keys())
            missing = expected - actual
            unexpected = actual - expected
            if missing:
                logger.warning("Missing labels (in config but not in data): %s", ", ".join(sorted(missing)))
                logger.warning("Add more raw source data for these intents.")
            if unexpected:
                logger.warning("Unexpected labels (in data but not in config): %s", ", ".join(sorted(unexpected)))

    low = [l for l, c in dist.items() if c < min_per_class]
    if low:
        logger.warning("%d label(s) below %d samples: %s", len(low), min_per_class, ", ".join(low))
        logger.warning("Add more raw source data for underrepresented labels to improve accuracy.")


def _validate_scoring(records, lo=0.0, hi=1.0):
    """Keep only records whose output parses as a float within [lo, hi].

    The model is asked to emit a bare decimal; normalize the stored output to a
    canonical string form so the trainer can parse it deterministically.
    """
    valid = []
    for r in records:
        raw = r.get("output", "").strip()
        # Strip stray characters the model may add (%, quotes, trailing words).
        cleaned = raw.replace("%", "").strip().strip('"').strip()
        # Take the first whitespace-separated token in case of extra prose.
        token = cleaned.split()[0] if cleaned.split() else ""
        try:
            val = float(token)
        except ValueError:
            continue
        # A percent-style value (e.g. "85") gets normalized to [0,1].
        if val > hi and "%" in raw:
            val = val / 100.0
        if lo <= val <= hi:
            r = dict(r)
            r["output"] = f"{val:.4f}"
            valid.append(r)
    return valid


def _check_score_distribution(records):
    """Log score distribution across coarse buckets so we can spot clustering."""
    buckets = {"0.0-0.2": 0, "0.2-0.4": 0, "0.4-0.6": 0, "0.6-0.8": 0, "0.8-1.0": 0}
    vals = []
    for r in records:
        try:
            v = float(r.get("output", ""))
        except ValueError:
            continue
        vals.append(v)
        if v < 0.2:
            buckets["0.0-0.2"] += 1
        elif v < 0.4:
            buckets["0.2-0.4"] += 1
        elif v < 0.6:
            buckets["0.4-0.6"] += 1
        elif v < 0.8:
            buckets["0.6-0.8"] += 1
        else:
            buckets["0.8-1.0"] += 1
    total = len(vals)
    if not total:
        return
    mean = sum(vals) / total
    logger.info("Score distribution (%d records, mean=%.3f):", total, mean)
    for rng, count in buckets.items():
        pct = count / total * 100
        marker = " ⚠ EMPTY" if count == 0 else ""
        logger.info("  %s: %d (%.1f%%)%s", rng, count, pct, marker)
    empty = [rng for rng, c in buckets.items() if c == 0]
    if empty:
        logger.warning("Score buckets with no examples: %s", ", ".join(empty))
        logger.warning("A regression head learns best when scores span the full range.")


def _extract_scoring_guidelines(domain_text):
    """Build scoring guidelines for the scoring generation prompt.

    The domain description carries the rubric (what makes a score high vs low);
    pass it through so the generator anchors the numbers to the task's meaning.
    """
    return (
        "Use the DOMAIN CONTEXT above as the scoring rubric: it defines what a "
        "high score (near 1.0) versus a low score (near 0.0) means for this task. "
        "Assign each input a score consistent with that rubric. Be calibrated — "
        "reserve extreme values for clear cases and use mid-range values for "
        "genuinely ambiguous inputs."
    )


def _extract_valid_labels(domain_text, labels_config=None):
    """Build a valid labels string for the generation prompt.

    If structured labels are provided (from project.labels), use those directly
    and include an explicit output format example showing the pipe-delimited order.
    Otherwise, fall back to extracting underscore_words from domain text.
    """
    if labels_config and isinstance(labels_config, dict):
        parts = []
        field_names = []
        example_values = []
        for field, values in labels_config.items():
            if isinstance(values, list):
                parts.append(f"{field}: {', '.join(str(v) for v in values)}")
                field_names.append(field)
                example_values.append(str(values[0]))
        if parts:
            format_line = " | ".join(f"<{f}>" for f in field_names)
            example_line = "|".join(example_values)
            parts.append(f"\nOutput format: {format_line}")
            parts.append(f"Example output: \"{example_line}\"")
            parts.append("Pick exactly one value from each field, separated by pipe.")
            parts.append("Distribute values across all options in each field — do not heavily favor one value over others.")
            parts.append("For fields representing certainty or confidence, generate examples across the full range: some clear-cut, some ambiguous, some with minimal context.")
            return "\n".join(parts)

    # Fallback: extract from prose
    import re
    labels = re.findall(r'\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b', domain_text.lower())
    seen = set()
    unique = []
    for label in labels:
        if label not in seen:
            seen.add(label)
            unique.append(label)
    if unique:
        return ", ".join(unique)
    return "(no specific labels found in domain description)"


def _extract_output_guidelines(domain_text, labels_config=None):
    """Build output structure guidelines for free-form generation prompt.

    Uses labels as structural categories (e.g., error_type, severity, resource)
    to guide the reasoning output format without enforcing pipe-delimited output.
    """
    if labels_config and isinstance(labels_config, dict):
        parts = ["The response should be structured with the following sections:"]
        for field, values in labels_config.items():
            if isinstance(values, list):
                field_display = field.replace("_", " ").title()
                parts.append(f"- {field_display}: Classify as one of: {', '.join(str(v) for v in values)}")
        parts.append("- Analysis: Explain what is wrong and why it matters")
        parts.append("- Correction: Provide the correct approach or configuration")
        parts.append("- Risk: Describe what happens if the issue is not fixed")
        return "\n".join(parts)

    return (
        "Structure the response with: (1) Issue identification, "
        "(2) Why it's wrong, (3) Correct approach, (4) Risk assessment. "
        "Keep the response factual and actionable."
    )


def _extract_entity_types(labels_config):
    """Flatten project.labels into the list of entity type names for extraction."""
    types = []
    if isinstance(labels_config, dict):
        for values in labels_config.values():
            if isinstance(values, list):
                types.extend(str(v).strip() for v in values if str(v).strip())
    # de-dupe, preserve order
    seen, out = set(), []
    for t in types:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _extract_entity_types_prompt(labels_config):
    """Render the entity-type list for the extraction generation prompt."""
    types = _extract_entity_types(labels_config)
    if not types:
        return "(no entity types defined — set project.labels)"
    return "\n".join(f"- {t}" for t in types)


def _parse_entity_output(output):
    """Parse 'TYPE :: surface || TYPE :: surface' into [(type, surface)]."""
    ents = []
    for chunk in output.split("||"):
        chunk = chunk.strip()
        if "::" not in chunk:
            continue
        t, _, surface = chunk.partition("::")
        t, surface = t.strip(), surface.strip()
        if t and surface:
            ents.append((t, surface))
    return ents


def _validate_extraction(records, allowed_types):
    """Keep records with >=1 well-formed entity: type in the taxonomy and
    surface an exact substring of the input. Rewrites output to canonical form."""
    allowed = set(allowed_types) if allowed_types else None
    valid = []
    for r in records:
        text = r.get("input", "")
        kept = []
        for t, surface in _parse_entity_output(r.get("output", "")):
            if allowed is not None and t not in allowed:
                continue
            if surface and surface in text:
                kept.append((t, surface))
        if text and kept:
            r = dict(r)
            r["output"] = " || ".join(f"{t} :: {s}" for t, s in kept)
            valid.append(r)
    return valid


def _check_entity_coverage(records):
    """Log how many spans were generated per entity type."""
    from collections import Counter
    dist = Counter()
    for r in records:
        for t, _ in _parse_entity_output(r.get("output", "")):
            dist[t] += 1
    logger.info("Entity span counts (%d records):", len(records))
    for t, c in dist.most_common():
        logger.info("  %s: %d", t, c)
    if not dist:
        logger.warning("No entity spans found — check the entity taxonomy and sources.")


# === Bedrock / OpenAI Backends ===
class _ErrorTally:
    """Counts failed model calls by error code, safe to use from every thread."""
    def __init__(self):
        self._lock = threading.Lock()
        self._counts = {}
    def record(self, code):
        with self._lock:
            self._counts[code] = self._counts.get(code, 0) + 1
    def snapshot(self):
        with self._lock:
            return dict(self._counts)
def _tally_since(before, after):
    return {c: n - before.get(c, 0) for c, n in after.items() if n - before.get(c, 0) > 0}
def _format_tally(counts):
    ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return " ".join(f"{c}={n}" for c, n in ordered) or "none"
ERROR_TALLY = _ErrorTally()
def _error_code(err):
    """The code a failed model call is counted under."""
    if isinstance(err, ClientError):
        return err.response.get("Error", {}).get("Code") or "Other"
    if isinstance(err, (ReadTimeoutError, ConnectTimeoutError)):
        return "Timeout"
    if isinstance(err, BotoConnectionError):
        return "Connection"
    return "Other"
# End of the outage window that a test event wrote (lib/fault.sh,
# bedrock-unavailable), as epoch seconds. Zero, the normal case, is no fault.
_FAULT_BEDROCK_UNTIL = 0.0
def _load_bedrock_fault(bucket, path):
    """Read <path>_fault/bedrock.json once, when the object exists. Only the
    end of the window is used, and nothing else from the file is logged."""
    global _FAULT_BEDROCK_UNTIL
    try:
        body = boto3.client("s3").get_object(
            Bucket=bucket, Key=f"{path.rstrip('/')}/_fault/bedrock.json")["Body"].read()
        until = float(json.loads(body)["until"])
    except Exception:
        return
    _FAULT_BEDROCK_UNTIL = until
    logger.warning("FAULT INJECTION: Bedrock calls fail for the next %d seconds",
                   max(0, int(until - time.time())))
def _get_bedrock_rpm_quota(model_id):
    region = primary_region()
    try:
        client = boto3.client("service-quotas", region_name=region)
        paginator = client.get_paginator("list_service_quotas")
        for page in paginator.paginate(ServiceCode="bedrock"):
            for quota in page.get("Quotas", []):
                name = quota.get("QuotaName", "").lower()
                family = model_id.split(".")[-1].split("-")[0]
                if "request" in name and family in name and "per minute" in name:
                    rpm = int(quota.get("Value", 0))
                    if rpm > 0:
                        return rpm
    except Exception as e:
        logger.warning("Could not query Bedrock quota in %s: %s", region, e)
    return 0


def _calculate_concurrency(model_id):
    rpm = _get_bedrock_rpm_quota(model_id)
    if rpm > 0:
        concurrency = min(20, int(rpm * 0.8 * 3 / 60))
        logger.info("Bedrock quota: %d RPM → concurrency: %d", rpm, concurrency)
        return max(5, concurrency)
    return 20


def _select_backend(model, endpoint):
    if endpoint:
        return OpenAIBackend(model=model, endpoint=endpoint)
    return BedrockBackend(model=model)


def _call_with_retry(backend, prompt, max_retries=3):
    for attempt in range(max_retries):
        try:
            return backend.generate(prompt)
        except Exception as e:
            ERROR_TALLY.record(_error_code(e))
            if "ThrottlingException" in str(e):
                time.sleep(2 ** (attempt + 1))
            elif attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                logger.error("Failed after %d attempts: %s", max_retries, e)
    return None


class BedrockBackend:
    ALIASES = {
        "claude-sonnet": "anthropic.claude-3-5-sonnet-20241022-v2:0",
        "claude-haiku": "anthropic.claude-3-5-haiku-20241022-v1:0",
        "nova-pro": "amazon.nova-pro-v1:0",
        "nova-lite": "amazon.nova-lite-v1:0",
    }

    def __init__(self, model):
        self.model_id = self.ALIASES.get(model, model)
        self._client = bedrock_runtime(config=Config(
            read_timeout=300, connect_timeout=10, retries={"max_attempts": 2}))

    def generate(self, prompt):
        if _FAULT_BEDROCK_UNTIL and time.time() < _FAULT_BEDROCK_UNTIL:
            raise ClientError({"Error": {"Code": "ServiceUnavailableException",
                                         "Message": "fault injection"}}, "Converse")
        kwargs = {
            "modelId": self.model_id,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            # Claude Sonnet 5 and 5.5 reject temperature/topP in inferenceConfig.
            "inferenceConfig": {"maxTokens": 8192},
        }
        # Sonnet 5 and 5.5 turn on thinking by default, which leads the
        # response with a reasoning block and can exhaust the token budget.
        # Turn it off for this terse-output call. Only Claude reasoning models
        # accept the field, so guard on the model id to keep the backend generic.
        # "claude-sonnet-5" also matches "claude-sonnet-5-5"; thinking_off()
        # picks the value each one accepts (disabled or between_tools).
        if "claude-sonnet-5" in self.model_id or "claude-opus-5" in self.model_id:
            kwargs["additionalModelRequestFields"] = thinking_off(self.model_id)
        response = self._client.converse(**kwargs)
        # Sonnet 5 and 5.5 lead with a reasoningContent block (no "text" key), so scan
        # for the first block that carries text rather than assuming index 0.
        for block in response.get("output", {}).get("message", {}).get("content", []) or []:
            if isinstance(block, dict) and "text" in block:
                return block["text"]
        return ""


class OpenAIBackend:
    def __init__(self, model, endpoint):
        from openai import OpenAI
        self.client = OpenAI(base_url=endpoint, api_key="not-needed")
        self.model = model

    def generate(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=8192, temperature=0.8,
        )
        return response.choices[0].message.content


if __name__ == "__main__":
    main()
