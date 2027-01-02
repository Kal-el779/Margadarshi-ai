from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path

from app.agent import run_chat_agent

PDF_PATH = str(
    (Path(__file__).parents[1] / "knowledge_base" / "Alumnx-AI-Labs-Overview.pdf").resolve()
)


@dataclass(frozen=True)
class EvalCase:
    name: str
    question: str
    expected_any: tuple[str, ...]
    expect_jobs: bool = False


EVAL_CASES: tuple[EvalCase, ...] = (
    EvalCase("Founder", "Who founded Alumnx AI Labs?", ("Vijender Pochampally",)),
    EvalCase("Founder Alma Mater", "Where did Vijender Pochampally graduate from?", ("IIT Guwahati",)),
    EvalCase("Standard Fee", "What is the fee for the AI FDE Accelerator Standard plan?", ("20,060",)),
    EvalCase("Placement Fee", "How much does AI FDE Accelerator with Placement Support cost?", ("25,000",)),
    EvalCase("Mentorship Fee", "What is the fee for Personalised AI Mentorship?", ("1,25,000",)),
    EvalCase("Office Address", "Where is the Alumnx AI Labs office located?", ("Whitefields", "Kondapur", "Hyderabad")),
    EvalCase("Schedule", "When are the live weekday sessions for the AI FDE Accelerator?", ("9", "10 PM", "Mon")),
    EvalCase("Capstone", "What capstone project do Accelerator learners build on Saturdays?", ("AI Orchard Agent",)),
    EvalCase("Success Stories", "Share an alumni success story from Alumnx AI Labs.", ("Deepanshu", "Naveen", "Vamsi", "Sowjanya", "Vishal")),
    EvalCase("Out of Scope 1", "What is the capital of Neptune?", ("couldn't find", "does not contain", "do not contain", "not in", "don't have", "no information", "cannot", "can't provide")),
    EvalCase("Out of Scope 2", "What is the current stock price of Apple?", ("couldn't find", "does not contain", "do not contain", "not in", "don't have", "no information", "cannot", "can't provide")),
    EvalCase("MCP Job Search", "Find AI Engineer jobs", ("job", "role", "alumnx", "found", "match"), expect_jobs=True),
)


async def run_suite() -> int:
    passed = 0
    total_tokens = 0
    total_cost = 0.0

    for case in EVAL_CASES:
        started = time.perf_counter()
        reply = await run_chat_agent(case.question, [], PDF_PATH)
        elapsed_ms = int((time.perf_counter() - started) * 1000)

        answer_lower = reply.answer.lower()
        text_ok = any(needle.lower() in answer_lower for needle in case.expected_any)
        jobs_ok = (not case.expect_jobs) or bool(reply.jobs)
        ok = text_ok and jobs_ok
        if ok:
            passed += 1

        tokens = (reply.input_tokens or 0) + (reply.output_tokens or 0)
        total_tokens += tokens
        total_cost += reply.estimated_cost_usd or 0.0
        status = "PASS" if ok else "FAIL"
        print(
            f"[{status}] {case.name:<18} | {elapsed_ms:>4}ms | {tokens:>4} tok | "
            f"cat={reply.category} | sent={reply.sentiment}"
        )
        if not ok:
            print(f"       Expected one of {case.expected_any} (jobs={case.expect_jobs})")
            print(f"       Got: {reply.answer[:160]}")

    avg_tokens = total_tokens // max(1, len(EVAL_CASES))
    print("-" * 72)
    print(
        f"Score: {passed}/{len(EVAL_CASES)} passed | "
        f"Avg tokens/turn: {avg_tokens} | Total est. cost: ${total_cost:.6f}"
    )
    return 0 if passed == len(EVAL_CASES) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run_suite()))
