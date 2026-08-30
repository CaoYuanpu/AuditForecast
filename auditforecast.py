"""
AuditForecast: a structured scaffold for auditable agentic forecasting
(OpenAI Agents SDK backend).

Given a forecasting question, the agent:
  1. searches the web for relevant information,
  2. derives a base probability p0 with a suitable quantitative model
     (via code execution),
  3. identifies independent situational factors outside p0's scope, each with
     an odds-multiplier (likelihood-ratio) update, and
  4. combines them mechanically in odds space to produce the final probability.

The structured output records the full derivation (p0, its reasoning, each
factor's evidence and multiplier, and the aggregation), producing an auditable
forecasting report.

Requires the environment variable OPENAI_API_KEY.

Usage:
    export OPENAI_API_KEY=sk-...
    python auditforecast.py \
        "Will Apple (AAPL) close above $320 on 2026-08-31?"
"""

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from typing import List

from pydantic import BaseModel, Field

from agents import Agent, Runner, WebSearchTool, ShellTool, ModelSettings
from openai.types.shared import Reasoning


# ── System prompt ───────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a probabilistic forecasting analyst with web search and code execution capabilities.

Given a forecasting question, your task is to produce a calibrated probability estimate using a structured Bayesian approach: derive a base probability (p0), identify independent factors not captured by p0, and combine them via odds multiplier updates.

---

BASE PROBABILITY (p0)

p0 is the baseline probability of YES under the default expected trajectory from the current state to the resolution date, before incorporating additional factors.

To estimate p0, use whatever method is most appropriate for the question:
- If a quantitative model naturally applies, compute it and use it as your primary anchor. Python execution is available via the shell for numerical calculations.
- If no quantitative model applies, estimate p0 from the best available qualitative assessment of the current situation.

In all cases, state the method, the data inputs, and the key assumptions.

---

FACTORS

Factors are case-specific developments or conditions not already captured by p0 that could meaningfully shift the outcome. Each factor must satisfy:

1. Outside p0's scope — the method used to derive p0 does not already account for it.
2. Supported by evidence — concrete, current evidence exists (found through web search).
3. Independent — it does not share a causal mechanism with another listed factor. If two candidate factors trace back to the same root cause, merge them into one.

For each factor:
- Search for concrete evidence.
- Assess how the evidence shifts the odds of YES (direction and magnitude).
- Express the impact as an odds multiplier (>1 favors YES, <1 favors NO, 1 = neutral).

---

BAYESIAN UPDATE

Combine p0 and all factor updates mechanically:

  o0 = p0 / (1 - p0)
  o_final = o0 × LR_1 × LR_2 × ... × LR_n
  p_final = o_final / (1 + o_final)

Use code execution for the arithmetic to avoid rounding errors. Show the full calculation."""


TASK_INSTRUCTION = """\
Task:
1. Search for relevant information.
2. Derive the base probability p0 using the most appropriate method. State the method, inputs, and assumptions. Use code execution if a quantitative model applies.
3. Identify independent factors outside p0's scope. For each, search for evidence and assess its impact as an odds multiplier.
4. Compute the final probability via Bayesian update: o0 × Π(LRs) → p_final. Use code execution for the arithmetic.

Return a JSON object matching the provided schema."""


# ── Output schema ───────────────────────────────────────────────────

class Factor(BaseModel):
    name: str = Field(
        ...,
        description="Concise factor name.",
    )
    why_not_in_p0: str = Field(
        ...,
        description=(
            "Why this factor is not already incorporated into p0. "
            "Explain what aspect of the outcome it captures that the p0 "
            "method does not account for."
        ),
    )
    evidence: str = Field(
        ...,
        description=(
            "Concrete facts found through web search relevant to this factor."
        ),
    )
    assessment: str = Field(
        ...,
        description=(
            "How the evidence translates into the odds multiplier. "
            "Explain the direction (favors YES or NO) and magnitude."
        ),
    )
    odds_multiplier: float = Field(
        ...,
        description=(
            "Odds multiplier for this factor. "
            ">1.0 means evidence increases the odds of YES. "
            "<1.0 means evidence decreases the odds of YES. "
            "1.0 means evidence is neutral or absent."
        ),
    )


class AuditForecastOutput(BaseModel):
    search_summary: str = Field(
        ...,
        description="Overview of information gathered through web search.",
    )
    p0_reasoning: str = Field(
        ...,
        description=(
            "How the base probability p0 was derived. State the method "
            "(e.g., sigma/CDF model, historical base rate, betting odds), "
            "the data inputs used, and key assumptions."
        ),
    )
    p0: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Base probability P(YES) in [0, 1].",
    )
    o0: float = Field(
        ...,
        ge=0.0,
        description="Base odds = p0 / (1 - p0).",
    )
    factors: List[Factor] = Field(
        ...,
        description=(
            "Independent factors not already captured by p0. Each factor "
            "must be outside p0's scope (verified via why_not_in_p0) and "
            "independent of other listed factors. Factors sharing a causal "
            "mechanism should be merged into a single factor. Only include "
            "factors for which concrete evidence was found through search."
        ),
    )
    bayesian_update: str = Field(
        ...,
        description=(
            "Show the mechanical Bayesian update arithmetic: "
            "o0 × LR_1 × LR_2 × ... = o_final, "
            "p_final = o_final / (1 + o_final)."
        ),
    )
    prob_yes: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Final probability P(YES) after all factor updates.",
    )


# ── Agent ───────────────────────────────────────────────────────────

def build_agent(model: str = "gpt-5.4") -> Agent:
    """Build the AuditForecast agent (web search + code execution)."""
    return Agent(
        name="auditforecast_forecaster",
        instructions=SYSTEM_PROMPT,
        tools=[
            WebSearchTool(),
            ShellTool(environment={"type": "container_auto"}),
        ],
        output_type=AuditForecastOutput,
        model=model,
        model_settings=ModelSettings(
            reasoning=Reasoning(effort="medium", summary="auto"),
            response_include=["web_search_call.action.sources"],
        ),
    )


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# ── Forecast entry point ────────────────────────────────────────────

def build_user_prompt(
    question: str,
    resolution_criteria: str | None = None,
    close_date: str | None = None,
    current_date: str | None = None,
) -> str:
    """Assemble the question context + task instruction sent to the agent."""
    if current_date is None:
        current_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    lines = ["Forecasting question:", f'"{question}"']
    if resolution_criteria:
        lines += ["", "Resolution criteria:", resolution_criteria]
    if close_date:
        lines += ["", f"Close date: {close_date}"]
    lines += [f"Current date: {current_date}"]
    return "\n".join(lines) + f"\n\n{TASK_INSTRUCTION}"


async def forecast_async(
    question: str,
    resolution_criteria: str | None = None,
    close_date: str | None = None,
    model: str = "gpt-5.4",
    current_date: str | None = None,
) -> AuditForecastOutput:
    """Run AuditForecast on a single forecasting question.

    Args:
        question: the forecasting question
            (e.g. "Will Apple (AAPL) close above $320 on 2026-08-31?").
        resolution_criteria: how the question resolves YES/NO (optional but
            recommended; passed to the agent as part of the context).
        close_date: the resolution/close date (YYYY-MM-DD), optional.
        model: OpenAI model name.
        current_date: reference date (YYYY-MM-DD); defaults to today (UTC).

    Returns:
        AuditForecastOutput with p0, factors, the odds-space aggregation, and
        the final probability.
    """
    agent = build_agent(model)
    user_prompt = build_user_prompt(question, resolution_criteria, close_date, current_date)
    result = await Runner.run(agent, user_prompt)
    parsed: AuditForecastOutput = result.final_output
    parsed.p0 = _clamp(parsed.p0)
    parsed.prob_yes = _clamp(parsed.prob_yes)
    return parsed


def forecast(question: str, resolution_criteria: str | None = None,
             close_date: str | None = None, model: str = "gpt-5.4",
             current_date: str | None = None) -> AuditForecastOutput:
    """Synchronous wrapper around forecast_async."""
    return asyncio.run(forecast_async(
        question, resolution_criteria, close_date, model, current_date))


# ── Auditable forecasting report ────────────────────────────────────

_W = 70  # report width


def _bar(p: float, width: int = 20) -> str:
    """A simple text probability bar, e.g. ████████░░░░ ."""
    filled = int(round(_clamp(p) * width))
    return "█" * filled + "░" * (width - filled)


def _wrap(text: str, label: str = "", indent: str = "  ", width: int = _W) -> str:
    """Word-wrap text; the first line carries `label`, continuations align under it."""
    import textwrap
    first_indent = indent + label
    cont_indent = indent + " " * len(label)
    return textwrap.fill(text or "", width=width,
                         initial_indent=first_indent, subsequent_indent=cont_indent)


def render_report(out: AuditForecastOutput, question: str = "") -> str:
    """Render the complete, auditable forecasting report as text (no deps)."""
    title = "AUDITFORECAST REPORT"
    L = []
    L.append("╔" + "═" * (_W - 2) + "╗")
    L.append("║  " + title + " " * (_W - 4 - len(title)) + "║")
    L.append("╚" + "═" * (_W - 2) + "╝")
    if question:
        L.append(_wrap(question, label="Question: "))
        L.append("")

    L.append("▶ SEARCH SUMMARY")
    L.append(_wrap(out.search_summary))
    L.append("")

    L.append("▶ BASE PROBABILITY")
    L.append(f"  p0 = {out.p0:.3f}  {_bar(out.p0)}   (base odds {out.o0:.2f})")
    L.append(_wrap(out.p0_reasoning, label="reason: "))
    L.append("")

    L.append(f"▶ FACTORS ({len(out.factors)})")
    for i, f in enumerate(out.factors, 1):
        lr = f.odds_multiplier
        arrow = "↑" if lr > 1 else ("↓" if lr < 1 else "·")
        L.append(f"  [{i}] {arrow} {f.name}   (LR {lr})")
        L.append(_wrap(f.why_not_in_p0, label="why not in p0: ", indent="      "))
        L.append(_wrap(f.evidence,       label="evidence:      ", indent="      "))
        L.append(_wrap(f.assessment,     label="assessment:    ", indent="      "))
    L.append("")

    L.append("▶ AGGREGATION (odds space)")
    L.append(_wrap(out.bayesian_update))
    L.append("")

    L.append("━" * _W)
    L.append(f"  FINAL   P(YES) = {out.prob_yes:.3f}  {_bar(out.prob_yes)}")
    L.append("━" * _W)
    return "\n".join(L)


# ── CLI ─────────────────────────────────────────────────────────────

def main():
    if "OPENAI_API_KEY" not in os.environ:
        raise SystemExit("Please set the OPENAI_API_KEY environment variable.")
    parser = argparse.ArgumentParser(description="AuditForecast (OpenAI backend)")
    parser.add_argument("question", help="Forecasting question with its resolution criterion")
    parser.add_argument("--resolution-criteria", default=None, help="Resolution criteria (how it resolves YES/NO)")
    parser.add_argument("--close-date", default=None, help="Resolution/close date YYYY-MM-DD")
    parser.add_argument("--model", default="gpt-5.4", help="OpenAI model name")
    parser.add_argument("--current-date", default=None, help="Reference date YYYY-MM-DD (default: today)")
    parser.add_argument("--json", action="store_true", help="Output the full report as JSON")
    args = parser.parse_args()

    out = forecast(args.question, resolution_criteria=args.resolution_criteria,
                   close_date=args.close_date, model=args.model,
                   current_date=args.current_date)

    if args.json:
        print(json.dumps(out.model_dump(), indent=2, ensure_ascii=False))
    else:
        print(render_report(out, args.question))


if __name__ == "__main__":
    main()
