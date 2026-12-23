"""Evaluate retrieval (and optionally answers) against evals.json.

Usage:
    python3 eval.py                 # retrieval only, fast
    python3 eval.py --answers       # also generate answers and check keywords
    python3 eval.py --k 2           # stricter: only the top 2 chunks count
"""
import argparse
import json
import sys
import time
from pathlib import Path

import rag


def matches(meta: dict, expected: dict) -> bool:
    if Path(meta["file"]).name != expected["file"]:
        return False
    if expected.get("page") is not None and meta["page"] != expected["page"]:
        return False
    return True


def first_rank(hits, expected: dict):
    """1-based rank of the first retrieved chunk matching `expected`, or None."""
    for rank, (meta, _) in enumerate(hits, start=1):
        if matches(meta, expected):
            return rank
    return None


def check_answer(answer: str, case: dict):
    """Return a list of problems (empty list means the answer passed)."""
    text = answer.lower()
    problems = []
    for needle in case.get("answer_contains", []):
        if needle.lower() not in text:
            problems.append(f"missing '{needle}'")
    any_of = case.get("answer_contains_any")
    if any_of and not any(n.lower() in text for n in any_of):
        problems.append(f"none of {any_of} found")
    for needle in case.get("answer_not_contains", []):
        if needle.lower() in text:
            problems.append(f"should not contain '{needle}'")
    return problems


def main():
    parser = argparse.ArgumentParser(description="Evaluate the local RAG")
    parser.add_argument("--file", default="evals.json")
    parser.add_argument("--k", type=int, default=rag.TOP_K)
    parser.add_argument("--answers", action="store_true",
                        help="also generate answers and check keywords (slower)")
    args = parser.parse_args()

    cases = json.loads(Path(args.file).read_text())
    print(f"Embed model: {rag.EMBED_MODEL} | Chat model: {rag.CHAT_MODEL} | k={args.k}\n")

    top1_hits = passes = answer_passes = 0
    reciprocal_ranks = []

    for i, case in enumerate(cases, start=1):
        question = case["question"]
        expected = case["expected_sources"]
        hits = rag.retrieve(question, args.k)

        ranks = [first_rank(hits, e) for e in expected]
        all_found = all(r is not None for r in ranks)
        found_ranks = [r for r in ranks if r is not None]
        best = min(found_ranks) if found_ranks else None

        top1 = matches(hits[0][0], expected[0]) or any(matches(hits[0][0], e) for e in expected)
        top1_hits += top1
        passes += all_found
        reciprocal_ranks.append(1 / best if best else 0.0)

        status = "PASS" if all_found else "FAIL"
        print(f"{i:>2}. [{status}] {question}")

        if not all_found:
            print("     expected:", ", ".join(
                f"{e['file']}" + (f" p.{e['page']}" if e.get("page") else "") for e in expected))
            print("     got:")
            for rank, (meta, score) in enumerate(hits, start=1):
                page = f" p.{meta['page']}" if meta["page"] else ""
                print(f"       {rank}. {Path(meta['file']).name}{page} (score {score:.2f})")

        if args.answers:
            start = time.time()
            answer = rag.generate_answer(question, hits)
            elapsed = time.time() - start
            problems = check_answer(answer, case)
            answer_passes += not problems
            print(f"     answer ({elapsed:.1f}s): {'PASS' if not problems else 'FAIL - ' + '; '.join(problems)}")
            if problems:
                print("     >", answer.strip().replace("\n", " ")[:300])

    n = len(cases)
    print("\n--- Summary ---")
    print(f"Top-1 accuracy : {top1_hits}/{n} ({top1_hits / n:.0%})")
    print(f"Pass@{args.k}        : {passes}/{n} ({passes / n:.0%})")
    print(f"MRR            : {sum(reciprocal_ranks) / n:.2f}")
    if args.answers:
        print(f"Answer checks  : {answer_passes}/{n} ({answer_passes / n:.0%})")

    failed = passes < n or (args.answers and answer_passes < n)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
    