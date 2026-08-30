# AuditForecast

Code for the paper **"From Narrative to Auditable Forecasts: A Structured Scaffold
for Agentic Forecasting"** (EMNLP 2026 Findings).

A structured scaffold for **auditable agentic forecasting**. Instead of letting an
LLM agent gather evidence and attach a probability through implicit narrative
judgment, AuditForecast decomposes each forecast into explicit, inspectable
objects:

1. **Base probability `p0`** — anchored by a suitable quantitative model, computed
   via code execution.
2. **Situational factors** — case-specific developments outside `p0`'s scope, each
   supported by retrieved evidence and assigned an **odds multiplier**
   (likelihood ratio; `>1` favors YES, `<1` favors NO).
3. **Mechanical aggregation in odds space** —
   `o0 = p0/(1-p0)`, `o_final = o0 · Π LRᵢ`, `p_final = o_final/(1+o_final)`.

The structured output records the full derivation (search summary, `p0` and its
reasoning, each factor's evidence and multiplier, and the aggregation),
producing an **auditable forecasting report**.

## Repository structure

```
.
├── auditforecast.py          # AuditForecast — OpenAI Agents SDK backend
├── auditforecast_gemini.py   # AuditForecast — Google Gemini / ADK backend
├── examples/
│   └── stock_forecasts.json  # 427 example forecasting reports (GPT-5.4, Polymarket stock)
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

- OpenAI backend (`auditforecast.py`) needs `openai-agents`, `openai`, `pydantic`.
- Gemini backend (`auditforecast_gemini.py`) additionally needs `google-adk`, `google-genai`.

## API keys

Keys are read from environment variables; none are stored in the code.

```bash
# OpenAI backend
export OPENAI_API_KEY=sk-...

# Gemini backend
export GOOGLE_API_KEY=...     # (or GEMINI_API_KEY)
```

## Usage

### Command line

```bash
# OpenAI backend
python auditforecast.py "Will Amazon (AMZN) close above \$265 on April 28?" \
    --resolution-criteria "This market will resolve to \"Yes\" if the official closing price for Amazon.com, Inc. (AMZN) on April 28 is higher than the listed price. Otherwise, this market will resolve to \"No\"." \
    --close-date 2026-04-28

# Gemini backend
python auditforecast_gemini.py "Will Amazon (AMZN) close above \$265 on April 28?" \
    --resolution-criteria "This market will resolve to \"Yes\" if the official closing price for Amazon.com, Inc. (AMZN) on April 28 is higher than the listed price. Otherwise, this market will resolve to \"No\"." \
    --close-date 2026-04-28
```

Optional flags: `--resolution-criteria <text>`, `--close-date <YYYY-MM-DD>`,
`--model <name>`, `--current-date <YYYY-MM-DD>` (reference date, defaults to today).
Only the question is strictly required, but supplying the resolution criteria and
close date is recommended for well-specified forecasts.

### Python API

```python
from auditforecast import forecast, render_report

question = "Will Amazon (AMZN) close above $265 on April 28?"
report = forecast(
    question,
    resolution_criteria="This market will resolve to \"Yes\" if the official closing price for Amazon.com, Inc. (AMZN) on April 28 is higher than the listed price. Otherwise, this market will resolve to \"No\".",
    close_date="2026-04-28",
    model="gpt-5.4",
)

# Access individual fields ...
print(report.search_summary)   # information gathered
print(report.p0)               # base probability
print(report.p0_reasoning)     # how p0 was derived
print(report.o0)               # base odds p0/(1-p0)
for f in report.factors:       # each situational factor
    print(f.name, f.odds_multiplier, f.why_not_in_p0, f.evidence, f.assessment)
print(report.bayesian_update)  # the odds-space aggregation
print(report.prob_yes)         # final probability

# ... or print the full auditable report shown below.
print(render_report(report, question))
```

The Gemini backend exposes the same `forecast(...)` interface in
`auditforecast_gemini.py`.

## Output

The command line prints the **complete auditable forecasting report** (search
summary, `p0` and its reasoning, every factor with its evidence and multiplier,
the odds-space aggregation, and the final probability). Add `--json` to emit the
same report as JSON for archiving.

For the AMZN command above, the report looks like this (evidence text abbreviated
here for readability; the tool prints it in full):

```
╔════════════════════════════════════════════════════════════════════╗
║  AUDITFORECAST REPORT                                              ║
╚════════════════════════════════════════════════════════════════════╝
  Question: Will Amazon (AMZN) close above $265 on April 28?

▶ SEARCH SUMMARY
  A later intraday snapshot showed AMZN at $261.71 (day range
  $260.34–$267.29), recovering from premarket weakness but still below
  $265. 30-day implied volatility ≈ 39.85%. Amazon reports Q1 2026 after
  the close on April 29; analyst consensus is Strong Buy (~$285 target).
  The broader tape was risk-off on oil / Middle-East headlines.

▶ BASE PROBABILITY
  p0 = 0.309  ██████░░░░░░░░░░░░░░   (base odds 0.45)
  reason: Zero-drift one-session lognormal model. Spot S = 261.71,
          strike K = 265, IV = 39.85% → sigma_day = 0.3985/sqrt(252) =
          0.0251. p0 = 1 - Phi(ln(265/261.71)/0.0251) = 0.309.

▶ FACTORS (3)
  [1] ↓ Failed breakout / needs a record close   (LR 0.45)
      why not in p0: p0 ignores the intraday path and the record-high context.
      evidence:      AMZN hit $267.29 intraday then faded to $261.71; prior
                     closing record was $263.99, so YES needs a new record close.
      assessment:    Bearish vs. a plain diffusion p0: sellers emerged above target.
  [2] ↑ Bullish pre-earnings analyst setup   (LR 1.2)
      why not in p0: p0 excludes analyst sentiment and the earnings catalyst.
      evidence:      Q1 report due April 29; Strong Buy consensus, targets ~$285.
      assessment:    Modestly favors YES via dip-buying support into earnings.
  [3] ↓ Risk-off macro tape from oil/geopolitics   (LR 0.85)
      why not in p0: p0 assumes zero drift, ignoring same-day macro news.
      evidence:      S&P/Nasdaq futures fell on U.S.–Iran tensions and high oil.
      assessment:    Slightly favors NO for a mega-cap on a cautious tape.

▶ AGGREGATION (odds space)
  o_final = 0.448 × 0.45 × 1.20 × 0.85 = 0.206 → p_final = 0.206/1.206 = 0.171

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  FINAL   P(YES) = 0.171  ███░░░░░░░░░░░░░░░░░
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

(This exact forecast is included in `examples/stock_forecasts.json`; it resolved NO,
matching the low final probability.)

`forecast(...)` returns an `AuditForecastOutput` with:

| field | meaning |
|---|---|
| `search_summary` | overview of information gathered |
| `p0`, `p0_reasoning` | base probability and how it was derived |
| `o0` | base odds `p0/(1-p0)` |
| `factors` | list of situational factors, each with `name`, `why_not_in_p0`, `evidence`, `assessment`, `odds_multiplier` |
| `bayesian_update` | the mechanical odds-space aggregation |
| `prob_yes` | final probability after all factor updates |

## Example forecasts

`examples/stock_forecasts.json` contains 427 real AuditForecast reports produced
by GPT-5.4 on live Polymarket stock questions (each a same-day "will X close
above K" forecast). Every record is an **input → auditable report → outcome**
triple:

- **input**: `question`, `resolution_criteria`, `close_date`, `current_date`
- **auditable report**: `search_summary`, `p0`, `o0`, `p0_reasoning`, `factors[]` (each with `name`, `why_not_in_p0`, `evidence`, `assessment`, `odds_multiplier`), `bayesian_update`, `prob_yes`
- **outcome**: `resolved_yes`, `market_prob_yes`, `brier`

These illustrate the auditable reports the pipeline produces and let the forecast
construction be inspected end to end.
