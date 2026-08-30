"""
AuditForecast: a structured scaffold for auditable agentic forecasting
(Google Gemini / ADK backend).

Same method as auditforecast.py, run through Google's Agent Development Kit
(ADK) with the built-in google_search and code-execution tools. Given a
forecasting question, the agent derives a base probability p0, identifies
independent situational factors with odds-multiplier updates, and combines
them mechanically in odds space.

Requires the environment variable GOOGLE_API_KEY (or GEMINI_API_KEY).

Usage:
    export GOOGLE_API_KEY=...
    python auditforecast_gemini.py \
        "Will Apple (AAPL) close above $320 on 2026-08-31?"
"""

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools import google_search
from google.adk.code_executors import BuiltInCodeExecutor
from google.genai import types

# Reuse the identical prompts, schema, prompt assembly, and report rendering
# as the OpenAI backend.
from auditforecast import (
    SYSTEM_PROMPT, AuditForecastOutput, build_user_prompt, render_report, _clamp,
)


async def forecast_async(
    question: str,
    resolution_criteria: str | None = None,
    close_date: str | None = None,
    model: str = "gemini-3-flash",
    current_date: str | None = None,
) -> AuditForecastOutput:
    """Run AuditForecast on a single question via Gemini/ADK.

    Args:
        question: the forecasting question.
        resolution_criteria: how the question resolves YES/NO (optional).
        close_date: the resolution/close date (YYYY-MM-DD), optional.
        model: Gemini model name.
        current_date: reference date (YYYY-MM-DD); defaults to today (UTC).

    Returns:
        AuditForecastOutput with p0, factors, the odds-space aggregation, and
        the final probability.
    """
    user_prompt = build_user_prompt(question, resolution_criteria, close_date, current_date)

    agent = LlmAgent(
        name="auditforecast_forecaster",
        model=model,
        instruction=SYSTEM_PROMPT,
        tools=[google_search],
        code_executor=BuiltInCodeExecutor(),
        output_schema=AuditForecastOutput,
        generate_content_config=types.GenerateContentConfig(
            response_mime_type="application/json",
            tool_config=types.ToolConfig(
                include_server_side_tool_invocations=True,
            ),
        ),
    )

    session_service = InMemorySessionService()
    runner = Runner(agent=agent, app_name="auditforecast",
                    session_service=session_service)
    session = await session_service.create_session(
        app_name="auditforecast", user_id="forecaster")
    content = types.Content(role="user", parts=[types.Part(text=user_prompt)])

    final_text = None
    async for event in runner.run_async(
        user_id="forecaster", session_id=session.id, new_message=content,
    ):
        if event.is_final_response() and event.content:
            for part in event.content.parts:
                if part.text:
                    final_text = part.text

    if final_text is None:
        raise RuntimeError("No final response from the model.")

    parsed = AuditForecastOutput.model_validate_json(final_text)
    parsed.p0 = _clamp(parsed.p0)
    parsed.prob_yes = _clamp(parsed.prob_yes)
    return parsed


def forecast(question: str, resolution_criteria: str | None = None,
             close_date: str | None = None, model: str = "gemini-3-flash",
             current_date: str | None = None) -> AuditForecastOutput:
    """Synchronous wrapper around forecast_async."""
    return asyncio.run(forecast_async(
        question, resolution_criteria, close_date, model, current_date))


def main():
    if "GOOGLE_API_KEY" not in os.environ and "GEMINI_API_KEY" not in os.environ:
        raise SystemExit("Please set the GOOGLE_API_KEY (or GEMINI_API_KEY) environment variable.")
    # ADK reads GOOGLE_API_KEY; mirror GEMINI_API_KEY into it if needed.
    if "GOOGLE_API_KEY" not in os.environ:
        os.environ["GOOGLE_API_KEY"] = os.environ["GEMINI_API_KEY"]

    parser = argparse.ArgumentParser(description="AuditForecast (Gemini backend)")
    parser.add_argument("question", help="Forecasting question with its resolution criterion")
    parser.add_argument("--resolution-criteria", default=None, help="Resolution criteria (how it resolves YES/NO)")
    parser.add_argument("--close-date", default=None, help="Resolution/close date YYYY-MM-DD")
    parser.add_argument("--model", default="gemini-3-flash", help="Gemini model name")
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
