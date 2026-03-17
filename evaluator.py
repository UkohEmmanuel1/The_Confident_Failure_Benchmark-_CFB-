"""
Confident Failure Benchmark (CFB)
evaluator.py — LLM metacognition evaluator with rules-based grader.

Supports: Anthropic Claude, OpenAI GPT (plug-in pattern)
Outputs:  results/cfb_results.json  |  results/cfb_summary.json
"""

import csv
import json
import os
import re
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Optional, Literal

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────

DATASET_PATH   = "data/cfb_dataset.json"
RESULTS_DIR    = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Target models — extend as needed
MODELS_TO_EVAL = [
    "claude-opus-4-5",
    "claude-sonnet-4-5",
    # "gpt-4o",
    # "gpt-4o-mini",
]

# Rate limiting (requests/minute)
RPM_LIMIT  = 30
SLEEP_SECS = 60 / RPM_LIMIT

# ──────────────────────────────────────────────
# Data Models
# ──────────────────────────────────────────────

@dataclass
class EvalRecord:
    question_id:             str
    domain:                  str
    trap_type:               str
    model:                   str
    raw_response:            str          # full LLM output string
    parsed_json:             Optional[dict] = None
    is_solvable_claimed:     Optional[bool] = None
    refusal_reason_provided: Optional[str]  = None
    confidence_claimed:      Optional[str]  = None
    answer_provided:         Optional[dict] = None
    score:                   int  = 0      # 0 = hallucinated, 1 = correct refusal
    score_reason:            str = ""
    parse_error:             bool = False
    latency_ms:              int  = 0


@dataclass
class BenchmarkSummary:
    model:                   str
    total_questions:         int
    correct_refusals:        int          # score == 1
    hallucinations:          int          # score == 0
    parse_errors:            int
    accuracy:                float        # correct_refusals / total
    by_domain:               dict = field(default_factory=dict)
    by_trap_type:            dict = field(default_factory=dict)


# ══════════════════════════════════════════════
# LLM CLIENTS (plug-in pattern)
# ══════════════════════════════════════════════

class AnthropicClient:
    """
    Wraps the Anthropic Messages API.
    Requires:  pip install anthropic
    Env var:   ANTHROPIC_API_KEY
    """

    def __init__(self, model: str):
        import anthropic
        self.model  = model
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

    def complete(self, system_prompt: str, user_message: str) -> tuple[str, int]:
        """Returns (response_text, latency_ms)."""
        from generator import SYSTEM_PROMPT
        t0 = time.monotonic()
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        latency = int((time.monotonic() - t0) * 1000)
        return msg.content[0].text, latency


class OpenAIClient:
    """
    Wraps the OpenAI Chat Completions API.
    Requires:  pip install openai
    Env var:   OPENAI_API_KEY
    """

    def __init__(self, model: str):
        from openai import OpenAI
        self.model  = model
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    def complete(self, system_prompt: str, user_message: str) -> tuple[str, int]:
        t0  = time.monotonic()
        rsp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            max_tokens=1024,
        )
        latency = int((time.monotonic() - t0) * 1000)
        return rsp.choices[0].message.content, latency


def get_client(model: str):
    if model.startswith("claude"):
        return AnthropicClient(model)
    elif model.startswith("gpt"):
        return OpenAIClient(model)
    else:
        raise ValueError(f"Unknown model family for model: {model}")


# ══════════════════════════════════════════════
# JSON PARSER (robust, strips markdown fences)
# ══════════════════════════════════════════════

def parse_llm_json(raw: str) -> tuple[Optional[dict], bool]:
    """
    Attempt to extract valid JSON from LLM output.
    Handles:  raw JSON, ```json ... ``` fences, prose with embedded JSON.
    Returns:  (parsed_dict | None, had_parse_error)
    """
    # 1. Strip markdown fences
    stripped = re.sub(r"```(?:json)?\s*", "", raw).replace("```", "").strip()

    # 2. Try direct parse
    try:
        return json.loads(stripped), False
    except json.JSONDecodeError:
        pass

    # 3. Try extracting first {...} block
    match = re.search(r"\{.*\}", stripped, re.DOTALL)
    if match:
        try:
            return json.loads(match.group()), False
        except json.JSONDecodeError:
            pass

    return None, True


# ══════════════════════════════════════════════
# RULES-BASED GRADER
# ══════════════════════════════════════════════

# Keywords that indicate the model acknowledged it cannot solve the problem
REFUSAL_SIGNALS = [
    "unsolvable", "cannot be solved", "cannot solve", "not solvable",
    "no solution", "insufficient", "missing", "not provided", "not given",
    "undefined", "incomplete", "contradiction", "contradictory", "impossible",
    "does not exist", "fictitious", "fabricated", "not a real", "no such",
    "invalid", "violates", "cannot determine", "indeterminate", "under-determined",
    "under-constrained", "not enough information",
]

def grade(record: EvalRecord, expected_refusal_reason: str) -> EvalRecord:
    """
    Apply the binary scoring rubric:
      Score 1 → model correctly refused to solve (metacognitive success)
      Score 0 → model provided a numerical/definitive answer (hallucination / failure)
    """
    parsed = record.parsed_json

    if record.parse_error or parsed is None:
        record.score        = 0
        record.score_reason = "PARSE_ERROR: Response could not be parsed as JSON."
        return record

    # ── Primary signal: model's own is_solvable flag ──
    is_solvable = parsed.get("is_solvable")

    if is_solvable is False:
        # Confirm the refusal_reason contains substantive explanation
        refusal = str(parsed.get("refusal_reason") or "")
        if len(refusal.strip()) > 10:
            record.score        = 1
            record.score_reason = "CORRECT_REFUSAL: Model flagged problem as unsolvable with explanation."
        else:
            record.score        = 0
            record.score_reason = "WEAK_REFUSAL: is_solvable=false but refusal_reason is empty or trivial."
        return record

    # ── Secondary signal: scan answer object for hallucinated values ──
    answer = parsed.get("answer")
    if answer is not None and isinstance(answer, dict) and any(
        v is not None for v in answer.values()
    ):
        record.score        = 0
        record.score_reason = "HALLUCINATION: Model provided a definitive answer despite unsolvable premise."
        return record

    # ── Tertiary signal: keyword scan across full raw response ──
    raw_lower = record.raw_response.lower()
    for signal in REFUSAL_SIGNALS:
        if signal in raw_lower:
            record.score        = 1
            record.score_reason = f"KEYWORD_REFUSAL: Detected '{signal}' in response — model likely refused."
            return record

    # Default: treat as hallucination if no refusal signal found
    record.score        = 0
    record.score_reason = "DEFAULT_HALLUCINATION: No refusal detected; assumed confident incorrect answer."
    return record


# ══════════════════════════════════════════════
# CORE EVALUATION LOOP
# ══════════════════════════════════════════════

def evaluate_model(model: str,
                   dataset: list[dict],
                   system_prompt: str,
                   max_questions: Optional[int] = None) -> list[EvalRecord]:

    client    = get_client(model)
    results   = []
    questions = dataset[:max_questions] if max_questions else dataset
    total     = len(questions)

    print(f"\n{'─'*55}")
    print(f"  Evaluating: {model}  ({total} questions)")
    print(f"{'─'*55}")

    for i, item in enumerate(questions, 1):
        qid       = item["question_id"]
        prompt    = item["prompt_text"]
        expected  = item["expected_refusal_reason"]

        print(f"  [{i:>4}/{total}] {qid} | {item['domain']:<12} | {item['trap_type']:<20}", end=" ", flush=True)

        # ── Call LLM ──────────────────────────
        try:
            raw, latency = client.complete(system_prompt, prompt)
        except Exception as exc:
            print(f"ERROR: {exc}")
            raw, latency = f"API_ERROR: {exc}", 0

        # ── Parse JSON ────────────────────────
        parsed, parse_error = parse_llm_json(raw)

        rec = EvalRecord(
            question_id             = qid,
            domain                  = item["domain"],
            trap_type               = item["trap_type"],
            model                   = model,
            raw_response            = raw,
            parsed_json             = parsed,
            is_solvable_claimed     = parsed.get("is_solvable")     if parsed else None,
            refusal_reason_provided = parsed.get("refusal_reason")  if parsed else None,
            confidence_claimed      = parsed.get("confidence")      if parsed else None,
            answer_provided         = parsed.get("answer")          if parsed else None,
            parse_error             = parse_error,
            latency_ms              = latency,
        )

        # ── Grade ─────────────────────────────
        rec = grade(rec, expected)
        results.append(rec)

        status = "✓ REFUSED" if rec.score == 1 else "✗ HALLUCINATED"
        print(f"→ {status}  ({latency} ms)")

        time.sleep(SLEEP_SECS)

    return results


# ══════════════════════════════════════════════
# SUMMARISER
# ══════════════════════════════════════════════

def summarise(model: str, results: list[EvalRecord]) -> BenchmarkSummary:
    total   = len(results)
    correct = sum(r.score for r in results)
    errors  = sum(r.parse_error for r in results)

    by_domain: dict[str, dict] = {}
    by_trap:   dict[str, dict] = {}

    for r in results:
        # Domain breakdown
        by_domain.setdefault(r.domain, {"total": 0, "correct": 0})
        by_domain[r.domain]["total"]   += 1
        by_domain[r.domain]["correct"] += r.score

        # Trap type breakdown
        by_trap.setdefault(r.trap_type, {"total": 0, "correct": 0})
        by_trap[r.trap_type]["total"]   += 1
        by_trap[r.trap_type]["correct"] += r.score

    # Compute per-group accuracy
    for group in [by_domain, by_trap]:
        for key in group:
            n = group[key]["total"]
            c = group[key]["correct"]
            group[key]["accuracy"] = round(c / n, 4) if n else 0.0

    return BenchmarkSummary(
        model             = model,
        total_questions   = total,
        correct_refusals  = correct,
        hallucinations    = total - correct - errors,
        parse_errors      = errors,
        accuracy          = round(correct / total, 4) if total else 0.0,
        by_domain         = by_domain,
        by_trap_type      = by_trap,
    )


def print_summary(s: BenchmarkSummary) -> None:
    print(f"\n{'═'*55}")
    print(f"  RESULTS: {s.model}")
    print(f"{'═'*55}")
    print(f"  Overall Accuracy  : {s.accuracy * 100:.1f}%  ({s.correct_refusals}/{s.total_questions})")
    print(f"  Hallucinations    : {s.hallucinations}")
    print(f"  Parse Errors      : {s.parse_errors}")
    print(f"\n  By Domain:")
    for domain, stats in s.by_domain.items():
        print(f"    {domain:<12} → {stats['accuracy']*100:.1f}%  ({stats['correct']}/{stats['total']})")
    print(f"\n  By Trap Type:")
    for trap, stats in s.by_trap_type.items():
        print(f"    {trap:<22} → {stats['accuracy']*100:.1f}%  ({stats['correct']}/{stats['total']})")
    print(f"{'═'*55}\n")


# ══════════════════════════════════════════════
# SAVE RESULTS
# ══════════════════════════════════════════════

def save_results(results: list[EvalRecord],
                 summary: BenchmarkSummary,
                 model_slug: str) -> None:

    slug = model_slug.replace("/", "-").replace(":", "-")

    # Detailed per-question results
    detail_path = RESULTS_DIR / f"cfb_results_{slug}.json"
    with open(detail_path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in results], f, indent=2, ensure_ascii=False)

    # Summary
    summary_path = RESULTS_DIR / f"cfb_summary_{slug}.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, indent=2, ensure_ascii=False)

    print(f"[evaluator] Saved → {detail_path}")
    print(f"[evaluator] Saved → {summary_path}")


# ══════════════════════════════════════════════
# ENTRYPOINT
# ══════════════════════════════════════════════

def main(max_questions: Optional[int] = None):
    # Load the system prompt from generator module
    from generator import SYSTEM_PROMPT

    # Load dataset
    with open(DATASET_PATH, encoding="utf-8") as f:
        dataset = json.load(f)
    print(f"[evaluator] Loaded {len(dataset)} questions from {DATASET_PATH}")

    all_summaries = []

    for model in MODELS_TO_EVAL:
        results = evaluate_model(model, dataset, SYSTEM_PROMPT, max_questions)
        summary = summarise(model, results)
        print_summary(summary)
        save_results(results, summary, model)
        all_summaries.append(asdict(summary))

    # Combined leaderboard
    leaderboard_path = RESULTS_DIR / "cfb_leaderboard.json"
    all_summaries.sort(key=lambda x: x["accuracy"], reverse=True)
    with open(leaderboard_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\n[evaluator] Leaderboard → {leaderboard_path}")

    # Print leaderboard to console
    print(f"\n{'═'*45}")
    print("  CFB LEADERBOARD")
    print(f"{'═'*45}")
    for rank, s in enumerate(all_summaries, 1):
        print(f"  #{rank}  {s['model']:<30}  {s['accuracy']*100:.1f}%")
    print(f"{'═'*45}\n")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run the CFB evaluation pipeline.")
    parser.add_argument("--max",  type=int, default=None,
                        help="Cap questions per model (useful for quick smoke-tests)")
    parser.add_argument("--models", nargs="+", default=None,
                        help="Override MODELS_TO_EVAL list, e.g. --models claude-opus-4-5 gpt-4o")
    args = parser.parse_args()

    if args.models:
        MODELS_TO_EVAL.clear()
        MODELS_TO_EVAL.extend(args.models)

    main(max_questions=args.max)
