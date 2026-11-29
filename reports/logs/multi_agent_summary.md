# Multi-agent voyage planning (APEM): summary

Built unattended on 28 Nov 2026. The principle is unchanged: **code decides and checks, LLMs plan and
explain.** Nothing is committed or pushed.

All three phases are done. Each phase passed the full gate before the next one started:

- every existing suite in both data modes
- the new `test_agents.py`, offline plus one live run per data mode

The logs are in `reports/logs/multi_agent/phase1/`, `phase2/` and `phase3/`.

## What's done per phase

### Phase 1: the agents (`agents/`, one file per agent)

| File | Who | What it does |
|---|---|---|
| `appraisal.py` | LLM | Calls 5 read-only fact tools and hands over an appraisal. The tools are vessel profile, route area, weather along the route, zones and depth, all computed in code from the shortest route. The appraisal holds the key facts copied from the tools, 1–6 concerns and a summary. |
| `planner.py` | LLM | Reads the appraisal and calls `get_forecast_window`. Then it calls `compute_candidate(variant, departure_offset_h)` 2–4 times (code caps it at 5) and hands over the ids to check. `compute_candidate` computes the route in code but doesn't check its rules. |
| `checker.py` | code only | Runs `rule_checker.check_route` on every planned candidate, then ranks them with the same `voyage.score` as the single-step recommendation. Hands over the candidates, ranking, recommended id and reasons. |
| `explainer.py` | LLM | Writes the recommendation, citing rule ids. It must recommend the checker's first candidate. Its tool is `get_rule`. |
| `orchestrator.py` | code | Runs the stages in order, checks every hand-over against its schema, enforces the limits, writes the trace, and stops with "Stopped at the <stage> stage: …". |
| `llm_agent.py` | shared | The loop every LLM agent uses: only its own tools, the limits, a JSON hand-over, one retry. |
| `schemas.py` | shared | The hand-over schemas and a small validator written for this (no new dependency). |
| `checks.py` | shared | The chat's guardrails: numbers must come from the input or tool results, no safety claims, rule ids must exist. |
| `context.py` | shared | The one `Voyage` object per run, so every agent sees the same computed route. |

**What code checks at each hand-over:**
- **Appraisal:** every tool was called. Each copied fact is exactly the tool's value: draft, required depth, minimum depth, worst and limit Beaufort, forecast end, zones. Every number in the texts must come from the tools, and the texts may not claim safety.
- **Planner:** every id was returned by `compute_candidate` in this run, and no id is listed twice.
- **Explainer:**
  - `recommended_id` must be the checker's (null if no candidate passes every rule).
  - The named candidate must appear in the text.
  - Each cited rule must exist, be in the input and be mentioned in the text.
  - Numbers must come from the input or tool results, with no safety claims.
  - "no warnings" or "no failed rule" must match the candidate's rule check.
- **All three LLM agents:** an invalid hand-over gets one retry, in which the model sees its own reply and exactly what is wrong. If it is invalid again, the run stops. The one exception: if a safety claim is the only problem left after the retry, its sentences are dropped and the result is checked again, as in the chat.

**Limits:**
- **Per agent:** a maximum number of LLM calls (appraisal 6, planner 8, explainer 5) and of tool calls.
- **Tools close:** when a limit is reached (for the planner, 5 candidates) and for the agent's last two LLM calls. The model is then told once to answer now.
- **Per run:** 180 s, shared by all stages. Every LLM call only gets the time that's left.

**Own tools and models:**
- Each agent is offered only its own tools. A call to any other tool gets the error result "'X' is not one of your tools".
- Each agent can use its own model through `AGENT_MODEL_APPRAISAL`, `AGENT_MODEL_PLANNER` and `AGENT_MODEL_EXPLAINER`. The default is `qwen2.5:7b`. The tests give every agent its own fake model.

### Phase 2: visible trace

- **Trace file:** every run writes `reports/agent_runs/<run id>.json`, the only thing the agents write. Per stage it holds:
  - the agent, its model and the input it received
  - each tool call: arguments, result (shortened to 1500 characters) and seconds
  - LLM calls, retries, the problems found, the output, the status and the time
- **Endpoint:** `GET /api/agent_plan` (same parameters as `/api/route`) runs the agents in a worker thread. It streams events one JSON line each (stage start and end, tool call, retry), then the whole trace.
- **Route tab:** a "Plan with agents" button and a live timeline, with the current step and elapsed seconds, and tool names as they happen.
  - **When done:** one expandable item per agent, showing what it received, its tool calls, any hand-over problems and what it returned.
  - **If a stage fails:** the red error box from step 38.
  - **The recommended route:** a gold dashed line on the map.

### Phase 3: comparison with the single-step recommendation

- **What runs:** after the agents, `agents/compare.py` runs the same points through `voyage.candidates()`. That's the existing recommendation behind "Compare route candidates" and the chat's "Which route do you recommend?"; it is code only and uses no LLM.
- **The verdict:** **same** (same path, same departure), **same route, later** (the agents chose a later departure) or **different**. It also says if only one side's choice passes every rule.
- **The panel:** a table with both sides: recommendation, distance and ETA, rules, worst wind, candidates checked, time and LLM calls.

## Test results

Final gate (`reports/logs/multi_agent/phase3/`):

| Suite | Result |
|---|---|
| test_tools, test_routing, test_route_weather, test_real_data, test_compare, test_voyage | all passed |
| test_chat `--runs 1`, dummy | all groups passed (chip 5, normal 12, route 22, regression 14, off-topic 5, point 2, code checks) |
| test_chat `--runs 1`, real | all groups passed (chip 4, normal 8, route 22, regression 14, off-topic 5, point 2, code checks) |
| test_agents, offline (fake LLM), both modes | all passed |
| test_agents `--live`, dummy | ok: 23.5 s, 9 LLM calls; "same route at the same departure" as the single step (0.7 s, 0 LLM calls) |
| test_agents `--live`, real | ok: 25.8 s, 9 LLM calls; "same route, but 24 h later" (single step 0.4 s, 0 LLM calls) |

The offline agent tests cover:
- **Schemas:** the validator rules.
- **Hand-overs:** each stage receives exactly the previous stage's output.
- **Isolation:** the checker uses no LLM, each agent runs on its own model and is offered only its own tools.
- **Retries:** a wrong fact is fixed in the one retry; non-JSON twice stops the run, and nothing after it runs.
- **Code checks:** skipped tools, invented ids, a different recommendation, an invented number, a safety claim (dropped) and a claim plus a number (stop) are each caught. So is "no warnings" when the candidate has warnings.
- **Limits:** a foreign tool is refused and the run continues; endless tool calls stop at the limits; candidates stop at 5; the time limit stops the run.
- **Bad requests:** no route at all stops before any LLM call; an invalid request stops too.
- **Trace file:** written inside `reports/`.
- **Checker:** gives the same rule check as the single-step candidates.
- **Phase 2:** event order, the streamed endpoint (with the fake LLM plugged in), the page elements.
- **Phase 3:** same / later / different, a failed run, no route.

Live runs during development, before the fixes:
- **Real mode, planner:** stopped at the 8 LLM-call limit. It kept calling `compute_candidate` after the 5-candidate limit, so I added closing the tools at a limit.
- **Real mode, explainer:** stopped after its retry because it wrote "safe passage" twice. The appraisal did the same with "ensuring". I added the claim repair for all LLM agents.

All live runs took 20–40 s, well under the 3-minute limit.

## Decisions I made on my own

1. **APEM source:** I could not read `docs/Ship_Voyage_Planning.pdf` here (no PDF tools installed), so I used IMO A.893(21)'s stages, which the rulebook already cites. Appraisal and planning are modelled; the checker is the planning stage's verification. Execution and monitoring (sailing the route, updating it underway) are **not modelled**.
2. **Schemas:** a small validator written for this project (`agents/schemas.py`) instead of the `jsonschema` package: no new dependency, and easy to read.
3. **What the appraisal hands over:** the key facts copied from the tools, which code compares with the tools exactly, plus concerns and a summary. It doesn't rebuild every tool result: a 7B model copying large JSON is error-prone, and the planner only needs the gist.
4. **Yes/no facts in the appraisal tools:** forecast covers the whole trip, wind above the limit somewhere, enough depth everywhere, all computed in code. The first live run wrote "Forecast ends 2 days before arrival", which was false, and the number check can't catch that.
5. **Planner departures:** a whole-hour offset of 0–48 h from the requested departure, which is easier for a 7B model than ISO times. `get_forecast_window` tells it the latest offset whose trip stays inside the forecast.
6. **Planner variants:** the existing three (shortest / balanced / safest), so the checker and the comparison use the same definitions as the single step.
7. **Candidate limits:** at most 5 per run; the same variant and offset again returns the same id.
8. **Who recommends:** the explainer must recommend the checker's first-ranked candidate, or the output is refused (code decides). The LLM explains the choice but can't overrule the ranking. See open question 1.
9. **Retry message:** the model sees its own invalid reply in the retry, because it has to fix its own JSON. The chat drops the rejected answer instead.
10. **Claim repair:** if a safety claim is the only problem left after the retry, the claim sentences are dropped and the result is checked again, for all three LLM agents, like the chat.
11. **Closing the tools:** tools close at a limit and for the last two LLM calls, with one "No more tool calls…" message.
12. **Tool calls written as text:** a tool call written as text (`{"name": …, "arguments": …}`) is executed as a tool call, because small models sometimes do this.
13. **Route check first:** the orchestrator checks that a route exists before any LLM call, and stops at the "request" stage if not.
14. **Requested departure:** the Route tab's departure, otherwise `clock.now()` (the dummy calendar in dummy mode).
15. **Trace detail:** tool results are shortened to 1500 characters in the trace; inputs and outputs are kept whole.
16. **LLM call settings:** temperature 0 and at most 700 tokens per call for every agent.
17. **"Same recommendation":** decided by comparing the recommended path and departure offset, not the variant name. Two variants can produce the same path.
18. **Running the comparison:** it runs after every run that got past the request check, including failed runs (then "No comparison", but the single step is still shown). It is timed separately and not counted in the agents' time.
19. **The gate:** I added `test_agents.py` (offline plus one live run per data mode) to every phase's gate, on top of the suites you listed.

## Open questions for you

1. **May the explainer recommend another candidate than the checker's first one?** Right now code refuses that. The LLM can't recommend, only explain, so the comparison is mostly about what the planner chose to compute. A middle way would be to allow any candidate without a failed rule and record that it disagrees with the ranking.
2. **Should the planner always include "shortest, +0 h"?** That's the single step's baseline. The prompt asks for it but code doesn't enforce it.
3. **How late may a departure be?** The planner may go up to 48 h later. The real-mode run chose +24 h, which is often not what a skipper means by "plan this trip". Should departures stay within, say, 12 h, or be a user setting?
4. **Is departure timing a better recommendation?** With equal paths, the ranking prefers a later departure with less wind. That's arguably right, but the panel only shows it as "same route, later".
5. **Should qualitative claims get more code checks?** See known limits. Possible checks: depth words against `enough_depth_everywhere`, and "exceeds the limit" against fail vs warn.

## Known limits

- **Wrong qualitative statements get through.** Numbers, ids, facts and safety claims are checked; wording like "exceeds" or "insufficient" is not. In the final live runs:
  - **Dummy appraisal:** the summary said "the required depth is insufficient for the minimum depth" (wrong: 6.6 m against 3.0 m required).
  - **Real explainer:** wrote that C1 "exceeds" the Beaufort 6 limit. Its worst wind is exactly Beaufort 6, which is a warning, not a fail.
  - The hand-overs were still valid, and the facts and ranking they carry are right.
- **A tie shows as "shorter (43.67 km vs 43.67 km)".** When candidates tie on everything, `voyage.compare` gives that reason. This already happens in the single step; it's more visible here because departure-only candidates have the same path.
- **The planner repeats requests.** It often asks for the same candidate again; the same id comes back, and the limits keep it bounded. It also passes made-up arguments to tools that take none, which are ignored.
- **Execution and monitoring are not modelled.** Also not modelled: vessel traffic and tidal streams (the existing rulebook's "not modelled" rules).
- **Not tested in a browser.** The page passed the JavaScript syntax check and the endpoint was tested live with curl.
- **Not navigation advice.** Every answer ends with "Not for navigation."

## Example traces in plain words

The same trip each time: small sailboat, 54.45° N 10.45° E to Orth (Fehmarn), past the Putlos and
Todendorf firing areas.

### 1. Dummy data: the agents agree with the single step (`reports/agent_runs/20261128-183121-11d3.json`)

1. **Appraisal** (12.7 s, 2 LLM calls): it called all five fact tools in one go, then handed over:
   - draft 2.0 m, needs 3.0 m, minimum 6.6 m
   - worst wind Beaufort 7 against a limit of 6
   - forecast to 27 Nov 23:00, both firing areas avoided
   - concern: "Worst wind above limit at leg 1"

   Code compared every fact with the tools and accepted it. The summary also had the wrong depth sentence from the known limits.
2. **Planner** (6.2 s, 6 calls): it read the forecast window, then computed four candidates:
   - shortest now
   - balanced +24 h
   - safest +48 h
   - balanced +12 h

   It handed over C1, C2 and C4 with a note on why.
3. **Checker** (code, 0.01 s): all three fail R-WX-01 (Beaufort 7; the dummy low-pressure system covers the whole forecast) and warn R-ZONE-03 (exercise areas). No candidate passes every rule, so code names C1 the least bad. They tie on every criterion, length included, so C1 stays first because the planner listed it first.
4. **Explainer** (4.6 s, 1 call): "C1 … fails the R-WX-01 rule with a maximum Beaufort scale of 7 at 08:07 UTC (leg 1) …", with recommended_id null as required. Every number came from its input.
5. **Comparison:** the same route at the same departure as the single step, which took 0.7 s and no LLM call. The agents took 23.5 s and 9 LLM calls.

### 2. Real data: the agents find a better departure (`reports/agent_runs/20261128-183218-b2e0.json`)

1. **Appraisal** (14.6 s): worst wind Beaufort 6 against a limit of 6, the forecast covers the trip, enough depth (3.6 m spare). Five concerns, all based on tool values.
2. **Planner** (8.0 s): computed shortest now (C1), balanced +24 h (C2) and safest +48 h (C3), then asked for C2 and C3 twice more. The same ids came back and nothing new was computed. It handed over C1 and C2.
3. **Checker:** both pass every hard rule. C1 has 2 warnings (R-ZONE-03, and R-WX-01 at Beaufort 6); C2, departing tomorrow, has only R-ZONE-03 (worst wind Beaufort 4). Code ranks C2 first: "1 warnings vs 2".
4. **Explainer:** recommends C2 "because it has fewer warnings (1 vs 2) and a lower worst wind speed (4 Beaufort vs 6 Beaufort)". That's correct and checked. It then says C1 "exceeds" the limit, which is the wording limit above.
5. **Comparison:** "Same route, but the agents chose a departure 24 h later." The single step only looks at the requested departure, recommended the shortest route now, and took 0.4 s.

### 3. A stopped run, before the claim repair existed (`reports/agent_runs/20261128-180001-d5b5.json`)

The appraisal, planner and checker worked: the checker ranked C3 (safest, +48 h) first on lower wind and waves. The explainer wrote "safe passage" in its explanation. Code refused it ("do not claim safety or guarantees (safe passage)"), and the model wrote the same phrase in its one retry. The orchestrator stopped the run: "Stopped at the explainer stage: invalid hand-over after one retry." In the timeline, the explainer's step is red and shows both rejected checks.

This run is why the claim repair exists. Now, if a claim is the only problem left after the retry, the claim sentences are dropped and the rest is checked again.

## Follow-up after review (29 Nov 2026)

What changed, by your answers:

1. **Explain only:** kept as it was. The ranking stays in code, and the explainer must explain the checker's recommendation.
2. **Baseline always included:** "shortest, departing as requested" is always checked. If the planner leaves it out, code adds it (`planner.ensure_baseline`), and the trace records `baseline_added_by_code`.
3. **Flexible departure window:**
   - **The setting:** `departure_window_h`, 0–48 h, default 12, in the Route tab as "flexible departure (h)".
   - **The limit:** the planner may only depart that much later.
   - **The recommendation:** always chosen among the candidates departing as requested.
   - **The suggestion:** a later departure that ranks better is shown next to the recommendation, never instead of it. The sentence is built in code, the panel has a "Suggestion" line, and the comparison table has a "Suggestion" row.
4. **Wording:**
   - **Statuses:** every appraisal tool now returns the pass / warn / fail status of the rules behind its facts. The checker gives every candidate its failed, warned and passed rules.
   - **The rule:** evaluative words (insufficient, exceeds, too rough, too shallow, above the limit, critical …) are refused in a sentence unless a rule that sentence is about has status warn or fail. "About" means a rule id it names, or a topic word such as depth, wind or zone, judged for the candidates the sentence names.
   - **Retry, then drop:** one retry, then only that sentence is dropped, the same way as safety claims.
5. **APEM check:** compared stage by stage with `docs/Ship_Voyage_Planning.txt`; the table is in `docs/architecture.md`, section 7.
   - **Covered:** appraisal (weather, vessel condition) and planning (track, UKC, no-go areas, candidates).
   - **Partly covered:** the execution stage's ETD / ETA and its update with the latest weather.
   - **Not modelled:** the rest of execution (tidal and current windows, briefing, readiness), all of monitoring (position fixing, cross-track error, comparing actual against forecast, amending the plan) and the master's approval.

Decisions I made on my own this round:
- **The suggestion sentence is built in code, not by the explainer.** In a real-mode run the explainer left the suggestion out twice, even though the retry named exactly what was missing. The sentence uses only code facts (id, departure, reason), so code writes it, like the chat's decline sentence.
- **The explainer's repair also drops cited rules that no remaining sentence mentions.** In one real-mode run, dropping a wrongly worded sentence left a cited rule unmentioned, and the run stopped.
- **The trace keeps the rejected replies**, and the timeline shows each one under its failed check.
- **A warn status allows evaluative words** ("R-WX-01 is critical" at Beaufort 6 against a limit of 6), as you specified. It is stricter only for pass.

Final gate (`reports/logs/multi_agent/review2/`):
- **All suites:** passed in both modes (test_chat: every group).
- **Agent tests:** test_agents offline passed in both modes.
- **Live, dummy:** ok in 29.1 s with 12 LLM calls; same recommendation as the single step.
- **Live, real:** ok in 23.0 s with 9 LLM calls; same recommendation, and the agents suggest departing 9 h later (C4, balanced: 1 warning vs 2).
