"""
eval.py — an offline evaluation harness for the RAG pipeline.

WHY this file exists (and why an interviewer cares):
    "It works when I try it" is a demo, not evidence. A RAG system has two
    independent failure modes, and a single accuracy number hides which one is
    biting you:

        1. RETRIEVAL failure — the right passage never made it into the context,
           so the model couldn't have answered correctly no matter how good it is.
        2. GENERATION failure — the right passage *was* retrieved, but the model
           still answered wrong (misread it, or ignored the grounding rules).

    This harness measures three things against a small hand-labelled dataset so
    you can tell those apart and catch regressions when you change chunking,
    k, the embedding model, or the prompt:

        • Retrieval hit-rate @k  — did the retrieved chunks include a page we
                                    know contains the answer?
        • Answer faithfulness    — is the generated answer correct, judged by an
                                    LLM-as-judge against the reference answer?
        • Refusal accuracy       — for questions the document CANNOT answer, did
                                    the guardrail correctly refuse instead of
                                    hallucinating?

Usage:
    python eval.py --pdf path/to/document.pdf --dataset eval/dataset.json

    # print full judge reasoning for every question:
    python eval.py --pdf doc.pdf --dataset eval/dataset.json --verbose

    # also write machine-readable results for CI / tracking over time:
    python eval.py --pdf doc.pdf --dataset eval/dataset.json --out results.json

Dataset format (JSON):
    {
      "questions": [
        {
          "question": "What is the refund window?",
          "expected_answer": "30 days from purchase.",
          "expected_pages": [4],
          "unanswerable": false
        },
        {
          "question": "Who won the 2011 World Cup?",
          "unanswerable": true
        }
      ]
    }

    - expected_pages  : pages (1-indexed) known to contain the answer. Used for
                        the retrieval hit-rate. Optional.
    - expected_answer : a reference answer for the LLM judge. Optional.
    - unanswerable    : if true, the *correct* behaviour is to refuse. Judged
                        against the refusal sentinel instead of the reference.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from statistics import mean
from typing import List, Optional

from rag import (
    PDFRAGPipeline,
    ConfigurationError,
    PDFProcessingError,
    GenerationError,
    get_llm,
    NO_ANSWER_SENTINEL,
)
from langchain_core.prompts import ChatPromptTemplate


# --------------------------------------------------------------------------- #
# Per-question result record
# --------------------------------------------------------------------------- #
@dataclass
class QuestionResult:
    """Everything we measured for one question, so the report and the JSON
    export read from the same source of truth."""

    question: str
    unanswerable: bool
    answer: str
    retrieved_pages: List[int]
    # Each metric is Optional because not every question exercises every metric
    # (e.g. an 'unanswerable' item has no expected_pages to hit).
    retrieval_hit: Optional[bool] = None
    faithful: Optional[bool] = None
    refused_correctly: Optional[bool] = None
    judge_reason: str = ""


# --------------------------------------------------------------------------- #
# LLM-as-judge
# --------------------------------------------------------------------------- #
def _build_judge():
    """Construct the grader chain.

    WHY LLM-as-judge instead of string matching: a correct answer can be phrased
    a hundred ways ("30 days" / "you have a month" / "thirty days from purchase").
    Exact/keyword matching would punish correct paraphrases and reward wrong
    answers that happen to contain the keyword. An LLM judge scores *semantic*
    correctness, which is what we actually care about.

    WHY it's told to output strict JSON: so we can parse a hard verdict
    programmatically rather than trying to interpret prose.

    WHY it reuses `get_llm()`: the judge runs on whatever model the app is
    configured with (Grok by default), so evaluation needs no extra keys beyond
    what the app already uses. Note the mild caveat that a model grading answers
    from its own family is a proxy, not ground truth — good for catching
    *relative* regressions between runs.
    """
    judge_prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict grader for a document-QA system. You are given "
                "a QUESTION, a REFERENCE answer known to be correct, and the "
                "system's ACTUAL answer. Decide whether the ACTUAL answer is "
                "factually correct and consistent with the REFERENCE.\n"
                "- Ignore differences in wording, length, or formatting.\n"
                "- Mark 'incorrect' if the actual answer contradicts the "
                "reference, adds unsupported claims, or fails to answer.\n"
                'Respond with ONLY a JSON object: '
                '{{"verdict": "correct" | "incorrect", "reason": "<one sentence>"}}',
            ),
            (
                "human",
                "QUESTION:\n{question}\n\n"
                "REFERENCE answer:\n{reference}\n\n"
                "ACTUAL answer:\n{actual}",
            ),
        ]
    )
    return judge_prompt | get_llm()


def judge_answer(judge, question: str, reference: str, actual: str) -> tuple[bool, str]:
    """Return (is_correct, reason) for one answer.

    Fails safe: if the judge output can't be parsed as JSON, we count it as
    incorrect and record why, rather than crashing the whole eval run.
    """
    try:
        raw = judge.invoke(
            {"question": question, "reference": reference, "actual": actual}
        ).content
        raw = raw if isinstance(raw, str) else str(raw)
        parsed = json.loads(_extract_json(raw))
        verdict = str(parsed.get("verdict", "")).lower().strip()
        return verdict == "correct", str(parsed.get("reason", "")).strip()
    except Exception as exc:  # unparseable judge output shouldn't kill the run
        return False, f"(judge parse error: {exc})"


def _extract_json(text: str) -> str:
    """Pull the first {...} block out of the judge's reply.

    WHY: models occasionally wrap JSON in prose or a ```json fence despite
    instructions. Slicing to the outermost braces makes parsing robust to that.
    """
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"no JSON object found in judge reply: {text!r}")
    return text[start : end + 1]


# --------------------------------------------------------------------------- #
# Core evaluation loop
# --------------------------------------------------------------------------- #
def evaluate(pdf_path: str, dataset_path: str, verbose: bool = False) -> List[QuestionResult]:
    """Index the PDF once, then run every dataset question through the pipeline.

    WHY index once, up front: embedding is the slow, paid step. We build the
    index a single time and reuse the retriever for every question, exactly as
    the live app does.
    """
    with open(dataset_path, "r", encoding="utf-8") as fh:
        dataset = json.load(fh)
    questions = dataset.get("questions", [])
    if not questions:
        raise ValueError(f"No questions found in {dataset_path}.")

    print(f"→ Indexing {pdf_path} …")
    pipeline = PDFRAGPipeline()
    chunk_count = pipeline.process_pdf(pdf_path)
    print(f"  indexed {chunk_count} chunks.\n")

    judge = _build_judge()
    results: List[QuestionResult] = []

    for i, item in enumerate(questions, start=1):
        question = item["question"]
        unanswerable = bool(item.get("unanswerable", False))
        expected_pages = item.get("expected_pages", [])
        reference = item.get("expected_answer", "")

        print(f"[{i}/{len(questions)}] {question}")

        # --- retrieval measurement (independent of generation) ---
        retrieved = pipeline.retrieve(question)
        retrieved_pages = sorted(
            {c.metadata.get("page_number") for c in retrieved if c.metadata.get("page_number")}
        )
        retrieval_hit = (
            any(p in retrieved_pages for p in expected_pages) if expected_pages else None
        )

        # --- generation ---
        result = pipeline.answer(question)
        answer = result["answer"]

        refused = NO_ANSWER_SENTINEL.lower() in answer.lower()

        record = QuestionResult(
            question=question,
            unanswerable=unanswerable,
            answer=answer,
            retrieved_pages=retrieved_pages,
            retrieval_hit=retrieval_hit,
        )

        if unanswerable:
            # Correct behaviour here is to REFUSE. We never send these to the
            # judge — there's no reference answer to grade against.
            record.refused_correctly = refused
        elif reference:
            record.faithful, record.judge_reason = judge_answer(
                judge, question, reference, answer
            )

        results.append(record)

        if verbose:
            _print_verbose(record)
        print()

    return results


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def _rate(values: List[bool]) -> Optional[float]:
    """Mean of a list of booleans as a 0-1 rate, or None if the list is empty
    (so a metric with no applicable questions reads 'n/a', not a fake 0%)."""
    return mean(1.0 if v else 0.0 for v in values) if values else None


def _fmt(rate: Optional[float]) -> str:
    return "n/a" if rate is None else f"{rate * 100:5.1f}%"


def summarise(results: List[QuestionResult]) -> dict:
    """Aggregate the three headline metrics across all questions."""
    retrieval = [r.retrieval_hit for r in results if r.retrieval_hit is not None]
    faithful = [r.faithful for r in results if r.faithful is not None]
    refusal = [r.refused_correctly for r in results if r.refused_correctly is not None]
    return {
        "retrieval_hit_rate": _rate(retrieval),
        "answer_faithfulness": _rate(faithful),
        "refusal_accuracy": _rate(refusal),
        "n_questions": len(results),
        "n_retrieval_scored": len(retrieval),
        "n_faithfulness_scored": len(faithful),
        "n_refusal_scored": len(refusal),
    }


def _print_verbose(r: QuestionResult) -> None:
    print(f"    answer   : {r.answer[:200]}{'…' if len(r.answer) > 200 else ''}")
    print(f"    pages    : {r.retrieved_pages or '—'}")
    if r.retrieval_hit is not None:
        print(f"    retrieval: {'HIT' if r.retrieval_hit else 'MISS'}")
    if r.faithful is not None:
        print(f"    faithful : {'YES' if r.faithful else 'NO'}  ({r.judge_reason})")
    if r.refused_correctly is not None:
        print(f"    refusal  : {'CORRECT' if r.refused_correctly else 'WRONG (did not refuse)'}")


def print_report(results: List[QuestionResult]) -> dict:
    """Print the headline scorecard and return the summary dict."""
    summary = summarise(results)
    print("=" * 60)
    print("  EVALUATION SUMMARY")
    print("=" * 60)
    print(f"  Questions evaluated     : {summary['n_questions']}")
    print(
        f"  Retrieval hit-rate @k   : {_fmt(summary['retrieval_hit_rate'])}"
        f"   ({summary['n_retrieval_scored']} scored)"
    )
    print(
        f"  Answer faithfulness     : {_fmt(summary['answer_faithfulness'])}"
        f"   ({summary['n_faithfulness_scored']} scored)"
    )
    print(
        f"  Refusal accuracy        : {_fmt(summary['refusal_accuracy'])}"
        f"   ({summary['n_refusal_scored']} scored)"
    )
    print("=" * 60)
    return summary


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def main() -> int:
    parser = argparse.ArgumentParser(
        description="Offline evaluation harness for the PDF RAG pipeline."
    )
    parser.add_argument("--pdf", required=True, help="Path to the PDF to index and evaluate against.")
    parser.add_argument("--dataset", required=True, help="Path to the JSON dataset of questions.")
    parser.add_argument("--verbose", action="store_true", help="Print per-question detail.")
    parser.add_argument("--out", help="Optional path to write results + summary as JSON.")
    args = parser.parse_args()

    # Translate the pipeline's typed errors into clean, non-traceback exits —
    # the same graceful-failure discipline the UI uses.
    try:
        results = evaluate(args.pdf, args.dataset, verbose=args.verbose)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    except (PDFProcessingError, GenerationError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"File not found: {exc}", file=sys.stderr)
        return 1

    summary = print_report(results)

    if args.out:
        payload = {
            "summary": summary,
            "results": [r.__dict__ for r in results],
        }
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        print(f"\nWrote detailed results to {args.out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
