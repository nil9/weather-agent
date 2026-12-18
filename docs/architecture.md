# Architecture

Marine weather agent: four coastal stations around a bay feed a 3-day forecast for one point at sea.
Python tools do every calculation. The local LLM only picks which tools to call and writes the report.

## Progress

| Step | Part | Status |
|------|------|--------|
| 1 | `generate_data.py`: synthetic data in `data/` | ✅ Done |
| 2 | `tools.py`: 6 tools + JSON specs, `test_tools.py` | ✅ Done |
| 3a | `agent.py`: one LLM call, print the raw tool call | ✅ Done |
| 3b | `agent.py`: execute that tool call with `tools.py` | ✅ Done |
| 3c | `agent.py`: full loop, `tool` messages, `MAX_STEPS = 15`, errors go back to the LLM | ✅ Done |
| 3d | `agent.py`: readable trace (tool, args, shortened result) | ✅ Done |
| 3+ | `tools.py`: `estimate_at_sea_point` returns `pressure_trend` + Beaufort `warnings` | ✅ Done |
| 4 | `experiments.py`: 6 "break" scenarios via runtime patching (agent/tools unchanged) | ✅ Done |
| 5 | Guardrails in code: tools refuse SUSPECT stations, error instead of numbers, results wrapped as data, final answer needs a saved report, stop after 3 identical tool failures | ✅ Done |
| 6 | Task validated before the loop; `write_report` checks the report against the last estimate; `experiments.py --runs N` with pass/fail | ✅ Done |
| 7 | `agent.TEMPERATURE` setting; `experiments.py --temperature` | ✅ Done |
| 8 | `MAX_STEPS = 20`; `max_tokens` and a timeout on each LLM call (no silent SDK retries) | ✅ Done |
| 9 | Map: real Kiel Bay coordinates, `reports/forecast.json`, `app.py` (FastAPI, localhost), `web/index.html` (Leaflet) | ✅ Done |
| 10 | Chat panel: `POST /api/chat`, `chat.py` (topic gate, read-only tools, answer checks), `sail_safety` decided in code, `test_chat.py` | ✅ Done |

| 11 | Chat fixes: keyword pre-gate (code), "if in doubt YES", pressure outlook (rising = improving), stricter number check, day mapping; 22 regression questions | ✅ Done |

| 12 | Dynamic forecast point: click → `GET /api/forecast_at` (same weighting as the agent, no LLM, cache per agent run, 40 km limit); chat answers for the selected point; one label per station | ✅ Done |

| 13 | Land/sea check for clicked points: Natural Earth 1:10m land (`download_land.py`), shapely, 500 m coast tolerance, cached; land → 400 "This point is on land" | ✅ Done |

| 14 | Model comparison: `compare_models.py` runs `agent.MODELS` (qwen2.5:7b, qwen2.5:14b) one after another, scores in code (guardrails → tool errors → steps → time), the winner becomes `forecast.json`; `model_comparison.json` + panel section; `experiments.py --model` | ✅ Done |

| 15 | Guardrail 3 uses a text prefix instead of a JSON wrapper (14b copied the JSON into its arguments); experiment logs kept in `reports/logs/` | ✅ Done |

| 16 | Answers that repeat the tool-output label are rejected in code (one retry; agent and chat); the chat's verdict check only applies to safety questions | ✅ Done |

| 17 | `get_forecast` accepts one date or a list of dates; total time limits: 180 s per agent run (`MAX_RUN_SECONDS`), 60 s per chat question (`CHAT_TIME_LIMIT_S`), each LLM call only gets the time that's left | ✅ Done |
| 18 | Chat: identical tool calls in one question run once (cache keyed by tool + normalized arguments); at most 10 tools executed per question (`MAX_CHAT_TOOL_CALLS`), then calls get a limit error and the model is offered no tools | ✅ Done |
| 19 | Chat: replies that are offered tools get `max_tokens` 400 (`CHAT_TOOL_MAX_TOKENS`); a repeated call gets "Already called with these arguments. Answer now…" instead of the result again. Slowest question 37 s → 12 s | ✅ Done |

| 20 | Real data: `WEATHER_DATA_SOURCE=real` uses DWD stations via Bright Sky (`real_data.py`: 14 days hourly, km/h → m/s, gaps ≤ 3 h filled, 60 min cache, fallback with "data from <time>"); the 4 nearest usable stations; Open-Meteo shown next to our estimate (comparison only); `forecast.json` records `data_source` and dummy/real are never mixed; offline fixture tests (`test_real_data.py`) | ✅ Done |

| 21 | Real mode: `sail_safety` uses the higher max wind of our estimate and Open-Meteo (fetched on first use, cached) and returns `wind_source`; the chat must name that source. Separate files per data source: `forecast_dummy.json` / `forecast_real.json`, `model_comparison_<source>.json`, real reports in `reports/real/` | ✅ Done |

| 22 | Real-mode fixes in the Ask tab: chips and note per data source; "today" = real UTC date in real mode; verdicts and badges only for the days the question names; mixed questions answer the weather part; answers have no tool/field names, dates written "Fri 27 Nov" (ISO dates rewritten in code); `test_chat.py` runs both modes | ✅ Done |

| 23 | Ask tab: the "tools: …" line is a collapsed "Details" toggle (closed by default, both modes); component diagram redrawn with the data-source switch, `real_data.py`, Bright Sky (DWD), Open-Meteo, `data/real/` and the separate per-source files in `reports/` | ✅ Done |

| 24 | Chat: days resolved ONCE in code before the LLM answers, with typo tolerance ("tomrw", "tmrw", "fridy"), and told to the LLM ("This question is about Fri 27 Nov"); the same days drive badges, checks and added sentences. Mixed questions: the other topics are found before the answer, and answers that give advice on them are rejected | ✅ Done |

| 25 | Sea routing, phase 1: `routing.py` (≈1 km water grid over Kiel Bay from the land polygons, snap to the open sea, A* with 8 neighbours and no corner cutting, string-pulling smoothing with 200 m land margin), `GET /api/route`, Route tab (km / nm / ETA, default 6 kn); cost = distance + pluggable `CostTerm`s (none yet); `test_routing.py` | ✅ Done |

| 26 | Sea routing, phase 2: 0.5 km grid; depth as a hard rule (EMODnet Bathymetry DTM, draft 2.0 m + margin 1.0 m, checked at every square centre and along every step and straightened line every 50 m); restricted zones from OpenStreetMap (no-entry always blocked, firing / restricted areas blocked or penalised, exercise areas ignored); min depth shown; `download_routing_data.py` | ✅ Done |

| 27 | Routing follow-ups: 0.25 km grid (opens the Fehmarnsund) with a vectorised core (numpy masks per step, scipy connected components + Dijkstra; ~0.05 s per route after a 1 s warm-up); safety buffers (300 m from land, 500 m from closed zones, distance rasters); exact reasons for rejected clicks and moved points; detour breakdown (`routing.explain`: land only → + depth → + zones → + buffers); shallow-water map layer; Route tab hides the forecast layers; chat tool `get_route_explanation` | ✅ Done |

| 28 | Routing after manual testing: named narrow passages (Fehmarnsund, Kiel Fjord at Friedrichsort) with reduced buffers (50 m land / 100 m zones, zone distance exact there) and a COLREG Rule 9 warning plus the full-buffer alternative; tiny unnamed zones (< 1 ha) blocked without buffer (none in the current data); breakdown computed between the same snapped points, ±0.2 km shown as "≈ 0 km (grid rounding)"; penalty factor 1–20 in the Route tab with "crossing would save X km but count as Y km"; route recalculates on every setting change | ✅ Done |

| 29 | Penalty factor 0–20 (0 = penalty zones cost nothing but are still listed as crossed); invalid settings are shown in the Route tab and the API, never silently replaced; the zone buffer follows the zone's mode (blocked zone: the ring blocks; penalty zone: the ring costs the same penalty; factor 0: free, and straight lines may cross) | ✅ Done |

| 30 | Route chat: every route answer contains the main-reason sentence built in code (`routing.main_reason_sentence`: names ALL zones of the largest detour step and its extra km; "the route runs up to X km north of the direct line"); missing zones are detected in code and the sentence is added; regression: Heiligenhafen → Damp / Gelting must name Putlos and Todendorf with the right km | ✅ Done |

| 31 | Route "why" questions answered entirely in code (`chat.why_route_answer`: main reason, every step > 0.2 km, narrow-passage warning, min depth, distance, ETA, "Not for navigation."); mixed why + weather: code route part + LLM weather part; global claim check for all chat answers ("safe route", "ensures", "guarantees", "you will be safe" … rejected, one retry, then the sentence is dropped; the verdict labels stay allowed) | ✅ Done |

| 32 | Routing phase 3, weather along the route (`route_weather.py`): legs of 3 km, each with its passing time (departure + distance / speed) and the forecast for that place and hour (real: Open-Meteo Forecast + Marine, ONE batched request per API, cached; dummy: the dummy forecast's hourly wind, no gusts/waves); green / yellow / red with limits (default Bft 6, waves 1.5 m); weather-aware variant (rough squares at their arrival time cost extra; kept only if calmer); coloured legs, leg table, shortest vs. weather-aware, weather step in the breakdown; chat: `get_route_weather`, route-weather questions answered in code ("Along your route …"), sea-point note otherwise; exact Beaufort check; "zone adds / zones add", zones always named | ✅ Done |

| 33 | Larger routing area: `ROUTE_BBOX` 9.8–12.3° E, 54.15–55.3° N (adds the Fehmarnbelt, Rødsand and Gedser); depth (EMODnet), zones (OSM) and land (Natural Earth, now clipped to 9.0–12.8° E, 53.8–55.8° N) downloaded again; grid 646 × 508 squares, routes 0.1–0.35 s (warm-up ~3 s); `GET /api/route_area`: the Route tab draws the area as a thin dashed boundary, and a click outside places no marker but shows the reason in a popup at the click; test: Heiligenhafen → Rødsand (through the Fehmarnsund, full-buffer alternative around Fehmarn) | ✅ Done |

| 34 | Wind farms as obstacles (category `wind_farm`, OpenStreetMap): offshore wind farm areas (`power=plant` + `plant:source=wind`, seamark wind farms; kept if at least half at sea: Rødsand II, Nysted/Rødsand 1) and 198 turbines in water (`power=generator` + `generator:source=wind`, seamark windmotor) as points in `data/wind_farms_kiel_bay.geojson` (`download_routing_data.py --wind-only`); each turbine is a circle of the turbine radius (default 500 m, 50–2000 m), which replaces the zone buffer for it; own mode `wind_farms` = block (default) / penalty (same factor as firing areas); map: purple areas, turbine icons with a dashed radius circle; panel: min distance to a turbine; breakdown step "+ restricted zones and wind farms" names the farms ("(wind farm)"; in penalty mode "penalty: going around is cheaper", also for firing areas); chat: wind-farm words in the route gate, `wind_farms` in the route tool; tests: a route near Rødsand keeps ≥ 500 m (1000 m) from every turbine | ✅ Done |

| 35 | Routing area to 12.8° E (around Møn, Faxe Bugt; land clipped to 13.3° E); all routing data downloaded again (wind farms now also EnBW Baltic 1, Kriegers Flak A); Danish narrow passages Guldborgsund, Storstrøm / Masnedsund (with the Farø narrows), Ulvsund / Bøgestrøm, Grønsund; `route_via()` / `"via"` names the passages and landmarks a route goes through ("around Møn"), shown in the panel and the why answer; no route → `connection_reason()`: search the plain water grid with a high cost on rule-breaking squares, name the blocking stretches (too shallow / too narrow with values, closed zones; up to 3), the routing-area edge, or a channel lost in the coastline data; a click in water without a water connection is no longer moved across land; errors say "Start:" / "Destination:"; Faxe Bugt → Heiligenhafen 158 km around Møn in < 1 s (Bøgestrøm stays closed at 3 m) | ✅ Done |

| 36 | Route-weather chat answers (code only): ONE direct first sentence per question type (`route_weather_intent`: storm / gale / strong wind classified at Bft 10 / 8 / 6 → "No storm expected: strongest is Beaufort 5 (gusts Beaufort 6) at 15:39 UTC on leg 3" or "Yes: …"; safe → "Within / Not within your limits"; worst → time and place; else a summary), then one summary line; the legs as `route_legs` → a table under Details (not in the text); `scope` → label on each weather answer ("Along your route" / "Sea point: …"); "Answering for: Your route: Heiligenhafen → …" (`routing.place_name`, a short list of harbours and sea areas); with a route, "is it safe to sail tomorrow?" = the route departing that day at the same time of day + "Sea point for comparison: …" (`sail_safety`, code); the caution thresholds are now in the tool's `limits` | ✅ Done |

| 37 | Voyage planning from `docs/Ship_Voyage_Planning.pdf`: **A** rulebook `rules/passage_rules.yaml` (31 rules: id, factor, source, type hard / penalty / check / advisory / not_modelled, parameters, data); **B** `rule_checker.py` checks every route (pass / warn / fail / not modelled, value, limit, source), "Rule check" table in the Route tab, new settings gust limit + air draught, a passage outside the forecast is returned without weather and fails R-WX-04; **C** `rules/vessel_profiles.yaml` (small sailboat = old defaults, motor yacht, coaster, large ship; UKC policy → margin in code; squat Cb, dwt) with a profile selector; **D** `voyage.py`: candidates shortest / balanced / safest (duplicates removed, streamed progress), score in code (any fail = not recommended, then warnings, worst wind, waves, distance), passage plan (waypoints, ETA, course, weather + min UKC + port of refuge per leg, rule summary) and GPX export; **E** chat: read-only `get_route_recommendation`, "Which rules does it break?" / "Why not the shortest?" / "Which route do you recommend?" answered in code with rule ids, values and limits, a rule-check line in "Why this route?", the chosen candidate is explained | ✅ Done |

| 38 | Fixes after testing step 37: **bridges** — the R-AIR-01 bridge lines come from OSM (`download_routing_data.py --bridges-only` → `data/bridges_kiel_bay.geojson`; a route passes under a bridge if it comes within 50 m of its line); OSM has no `seamark:bridge:clearance_height` for them, so the hand clearances stay, marked "approximate - verify on chart"; old Storstrøm Bridge and north Farø Bridge added without a clearance ("clearance unknown" warns); **squat in the router** — profiles with `squat_in_router` (motor yacht, coaster, large ship) need draft + squat + margin (Barrass, `voyage.router_settings()` → `routing.route(squat_m=…)`, also in the breakdown, the chat and the shallow layer); **forecast end** — legs after the end come as `weather.no_forecast_legs` (route still given, grey dashed, listed in the panel and the passage plan), R-WX-04 warns instead of failing; a departure before the forecast still gives the route without weather (R-WX-04 warns); **candidates** — always three rows (`rows`): "same route as Shortest" or why it couldn't be calculated; **no route** — `RouteError` carries which point, where, a short reason and its kind; `/api/route` returns them as `problem`; the page shows a red box at the top of the Route tab (headline, details, hint), a red × with a popup at the failed point, and moves a snapped marker to the water with a dashed line from the click; the API and the page accept drafts up to 20 m (the large ship has 12.5 m) | ✅ Done |
| 39 | **Mixed questions** — the LLM gets only the weather part (`chat.weather_only()`: out-of-scope clauses, or the topic words and the joiners next to them, are dropped: "can i dance and laugh while sail tomrw?" → "Can i sail tomrw?"); the decline sentence is added in code; **frozen clock in tests** — `clock.now()` is the one place that reads the current time (default departure, chat "today", cache ages); the tests freeze it (`clock.freeze_for_tests()`: dummy data → 8 h into the dummy forecast; fixture tests → the fixture time), so they pass on any day | ✅ Done |
| 40 | **Dummy time** — with dummy data, `clock.now()` follows the dummy calendar (the first forecast day, 08:00 UTC): the app's default departure, the chat's "today" and the router use the same clock; `/api/clock` gives it to the page, and the Route tab shows "Dummy time: Wed 25 Nov 08:00 UTC (synthetic scenario)" next to the departure. Real data keeps the real now | ✅ Done |
| 41 | **Chat intent fixes** — safety words are typo-tolerant like the day words (`chat.safety_word()`: at most 1 edit, e.g. tsafe / saef / safty, also German sicher / gefährlich; close real words like "save" never match); a clause with a safety word is a safety question even with route words ("how tsafe is the travel path" → weather along the route); if the intent is unclear ("why" and "safe" in one clause, or only "is my route ok?") the chat asks back: "Do you mean how safe the weather is along your route, or why the route goes this way?" with two clickable chips (`choices`); repeated sentences are removed from code-built answers (`chat.without_repeats()`) | ✅ Done |

| 42 | **Multi-agent voyage planning (APEM)** — `agents/`, one file per agent: appraisal (LLM, 5 read-only fact tools) → planner (LLM, `compute_candidate` with variant + departure offset, max 5) → checker (code only: rulebook + `voyage.score`) → explainer (LLM, `get_rule`, must recommend the checker's first candidate and cite rule ids); the orchestrator (code) validates every hand-over against `agents/schemas.py` (one retry inside each LLM agent, then stop), enforces limits (LLM / tool calls per agent, 180 s per run), lets each agent use its own model (`AGENT_MODEL_<NAME>`) and writes the trace to `reports/agent_runs/`; Route tab: "Plan with agents" with a live timeline (expand a step: received / tool calls / returned) and a comparison with the single-step recommendation (same route? time, LLM calls); `test_agents.py` (fake LLM offline, `--live` per data mode) | ✅ Done |

| 43 | **Agents after review** — the explainer only explains (the ranking stays in code); the **baseline** (shortest, departing as requested) is always checked: code adds it if the planner leaves it out (`planner.ensure_baseline`); **flexible departure window** setting (`departure_window_h`, 0–48 h, default 12, Route tab "flexible departure (h)"): the planner may only depart that much later; the recommendation is always for the requested departure, a later one that ranks better is shown next to it as a **suggestion** (`suggestion_id`, `suggestion_reason`), never instead; **wording** — every appraisal tool returns the pass / warn / fail status of the rules behind its facts, the checker gives every candidate's failed / warned / passed rules, and evaluative words (insufficient, exceeds, too rough, too shallow …) are refused unless the fact's status is warn / fail (`checks.wording_problems`; one retry, then the sentence is dropped); APEM coverage checked against `docs/Ship_Voyage_Planning.txt` (section 7) | ✅ Done |

| 44 | **Fixes after browser testing + corridors** — explainer checks: "Beaufort 5 … exceeding Beaufort 8" refused (every word form; the first value must be above the last), "C1 avoids R-WX-01" must match C1's status, "fewer warnings / lower wind / shorter than C2" must match the numbers; why the recommendation ranks first is a **code-built sentence** (`orchestrator.ranking_sentence`); "Why this route?": a step never goes below the one before (same trip: the shorter later route counts for the earlier steps, e.g. coaster Heiligenhafen → Falster −0.32 km → 0.0); **alternative corridors** (`voyage.corridors`, `routing.route(avoid_paths=…)`): up to 2 ways sharing < 50 % of their length (within 2 km) with the shortest route, every hard rule passed, else "no clearly different corridor found"; extra columns in the candidates table (shared %, map colours, legend; not ranked), planner variants `corridor_1/2` + tool `get_corridors`, the checker ranks them like all others; chat: questions about data we don't have (history, incidents, traffic, tides, currents, ice, fog) start with "No historical data for this path: …", then "What is available (…)"; code-built route-weather answers state each fact once | ✅ Done |

| 45 | **Same candidate set** — the single step ranks the corridors too (code only; a corridor equal to a standard candidate is a duplicate); the agents always check the single step's whole set at the requested departure (code adds what the planner leaves out: `planner.ensure_standard_set`, trace `added_by_code`), so the planner's job is the departure exploration; "Agents vs. single step" shows the candidate set at the requested departure and the later departures explored | ✅ Done |

| 46 | **Chat with a corridor selected** — fixed an HTTP 500: the chat passed the whole route (with its points) as settings to `voyage.corridors()`, so `routing.route()` got the points twice; `corridors()` now takes only route settings. A chosen candidate that can't be computed (e.g. no corridor for these points) gets a clear answer for route questions, and a note before sea-point answers. `/api/chat` never returns a bare 500: unexpected errors give JSON "Something went wrong answering this question; the error is logged." and the traceback goes to the server log and `reports/logs/chat_errors.log`; the page reads every response with `readJson()` (a readable message instead of a parser error) | ✅ Done |

| 47 | **Plan: wind resistance** — `docs/wind_resistance_plan.md` (approved): a pure-function package `wind/` in four build steps (apparent wind β / V_rel, Kwon speed loss with ∇ = C_B·L·B·T from the current draft, leg times and ETA, time-dependent Dijkstra behind a flag); new rule R-SPD-01; no code yet | 📝 Planned |

| 48 | **Wind resistance step 1: apparent wind per leg** — new package `wind/` (pure functions, no project imports): `wind/apparent_wind.py` (`heading_deg`, `beta_deg` = true-wind angle to the bow, 0 = head wind, `v_rel` = apparent wind by vector sum, `relative_label` head / bow / beam / quarter / tail, `leg_wind`); the weather field gets the wind direction (where it comes FROM): real data `wind_direction_10m` from Open-Meteo (an old cache answer without it is fetched again), dummy data from the u / v components forecast with Holt-Winters (`tools._forecast_station_wind_uv`); every leg gets `wind_dir_deg`, `heading_deg`, `beta_deg`, `v_rel_ms`, `relative_wind` (shown in the Route tab, passage plan and chat Details tables; returned by the chat tool, explained, never computed by the LLM); leg times, ETAs and routes unchanged; `test_wind.py` | ✅ Done |

| 49 | **Wind resistance step 2: estimated speed loss per leg** — `wind/speed_loss.py` (pure): `speed_loss()` is the only entry point, the model is chosen by the profile's `speed_loss_model` from `MODELS` (`kwon` now; another model = one function + one entry); Kwon (2008) with the published tables (JMSE 2025, Eq. (1)–(2), Tables 2–4), ∇ = C_B·L·B·T from the current draft, limits 0–50 % with `capped` (decision 5), "outside Kwon's range" for C_B outside 0.55–0.85, ballast below 0.75, Fn outside 0.05–0.30 or C_U ≤ 0 (decisions 8, 9); every result has the same keys and carries `model` and the label "estimated (Kwon 2008)"; profiles get `length_m`, `beam_m`, `load_condition`, `speed_loss_model` (validated in `rule_checker._check_profile`); `voyage.router_settings` passes the profile's `hull` to `routing.route`, every leg gets `loss_pct`, `v_eff_kn`, `capped`, `loss_model`, `loss_status` (estimated / outside_range / not_modelled / no_direction / no_forecast), `loss_label`; shown as "Speed loss (est.)" and "Speed through water (est.)" in the three legs tables, returned to the chat as estimates; leg times, ETAs and routes unchanged (step 3) | ✅ Done |

| 50 | **Wind resistance step 3: wind-adjusted ETA** — `wind/eta.py` (pure): `leg_times()` walks the legs in order, each leg starts when the one before ends, its weather is looked up at that start time (`route_weather.lookup_from`, an index into the field in memory), its time = length / V_eff from `speed_loss()`; calm speed V0 (timing `calm_speed`) when there is no estimate; ETA = calm ETA + Σ extra time, so calm weather / no model / outside Kwon's range give exactly the calm ETA; `route_weather.timed_legs()`; `routing.route()` decides the path on calm-time legs as before, then times the chosen path: `eta_hours` / `eta_text` (est.), `calm_eta_hours`, `wind_delay_min` (None without an estimate), `eta_basis`; the rule checks use the timed legs, with a `timing_note` when they reach rough weather the route choice did not see; passage-plan waypoint ETAs from the leg times; candidates show "(est.)" and the calm ETA; new rule **R-SPD-01** (warn when a leg's loss hit the 50 % cap, not modelled without a model / outside Kwon's range); chat: one code-built sentence ("Estimated wind delay: about 42 min (mostly quarter wind, legs 1–7, 10–15).", "Wind effect not modelled for this vessel."); paths and distances unchanged | ✅ Done |
| 51 | **Wind resistance step 4: time-dependent routing (developer flag)** — `wind/time_routing.py` (pure): `fastest_cells()` is a Dijkstra on `routing.Plan.graph` (every hard rule kept: depth / UKC, closed zones, buffers, wind farms, narrow passages) whose cost is travel time: each step's speed from `speed_loss()` with the weather of the square the boat steps into at its arrival time (`route_weather.cell_lookup`, cached per square and forecast hour); zone penalty and the weather-aware rough cost applied to time; `step_hours()`, `active()`. Only with `WEATHER_TIME_ROUTING=1` (`routing.TIME_ROUTING`, default off), weather on and an estimated speed loss; inside a 5 km corridor around the shortest route (`corridor_limited` + note when the path reaches its edge); straightening stays within 0.5 km of the grid path; the fastest route is timed with `wind/eta.py` and replaces the usual route only if at least 1 min faster (never worse); `route_mode`, `weather.fastest` ("fastest: saves N min vs shortest (est.)"); `explain()` row "+ time-optimal (wind)"; no step 3 timing note; voyage keeps the "Shortest" candidate shortest; chat: one code-built sentence ("Fastest route (est.): 12 km longer, but avoids head wind on the shortest route and arrives about 18 min earlier."); flag off: routes, ETAs and outputs unchanged | ✅ Done |

*Last updated: end of step 51.*

`experiments.py` doesn't change the diagrams. It imports `agent.py`, swaps the task, the system prompt
or entries in `agent.TOOL_FUNCTIONS`, and redirects `write_report` to `reports/experiment_<scenario>.md`.

## 1. Components

```mermaid
flowchart LR
    subgraph DUMMY["Dummy data (default)"]
        gen["generate_data.py<br/>synthetic data, fixed seed"]
        data[("data/<br/>stations.json<br/>observations.csv")]
    end
    subgraph REAL["Real data (internet, no API key)"]
        brightsky(["Bright Sky API<br/>DWD observations"])
        openmeteo(["Open-Meteo API<br/>model forecast, CC BY 4.0"])
        real["real_data.py<br/>find DWD stations, fetch 14 days,<br/>km/h → m/s, fill gaps ≤ 3 h,<br/>60 min cache + fallback"]
        realdata[("data/real/current/<br/>stations.json (+ pool)<br/>observations.csv, meta.json")]
        omcache[("data/real/openmeteo/<br/>cache per point")]
    end
    dsswitch{{"DATA_SOURCE<br/>env WEATHER_DATA_SOURCE<br/>dummy or real"}}

    tools["tools.py<br/>6 tools + specs, chat tools<br/>(all calculations)"]
    agent["agent.py<br/>chat + tool-calling loop"]
    llm["Ollama LLM<br/>qwen2.5:7b<br/>localhost:11434/v1"]
    compare["compare_models.py<br/>runs agent.MODELS one by one,<br/>ranks runs in code"]

    subgraph REPORTS["reports/ (one set per data source)"]
        outdummy[("forecast_dummy.json<br/>model_comparison_dummy.json<br/>forecast_report.md")]
        outreal[("forecast_real.json<br/>model_comparison_real.json<br/>real/forecast_report.md")]
    end

    app["app.py<br/>FastAPI, 127.0.0.1:8000"]
    chat["chat.py<br/>topic gate + read-only<br/>tool loop + answer checks"]
    routing["routing.py<br/>0.5 km water grid, A*,<br/>depth + zone rules,<br/>km / nm / ETA / min depth<br/>(code only, no LLM)"]
    windpkg["wind/apparent_wind.py: heading, β, apparent wind per leg<br/>wind/speed_loss.py: estimated speed loss (Kwon)<br/>wind/eta.py: leg times, ETA (est.)<br/>wind/time_routing.py: fastest route (flag)<br/>(pure functions)"]
    land[("data/land_kiel_bay.geojson<br/>Natural Earth land")]
    emodnet(["EMODnet Bathymetry WCS<br/>DTM, CC BY 4.0"])
    overpass(["OpenStreetMap Overpass<br/>restricted areas, ODbL"])
    dlroute["download_routing_data.py<br/>(run once)"]
    rulebook[("rules/passage_rules.yaml<br/>rules/vessel_profiles.yaml<br/>(from docs/Ship_Voyage_Planning.pdf)")]
    checker["rule_checker.py<br/>route → rule report<br/>pass / warn / fail / not modelled"]
    voyage["voyage.py<br/>candidates, recommendation (score),<br/>passage plan, GPX"]
    routedata[("data/depth_kiel_bay.npz<br/>data/restricted_zones_kiel_bay.geojson<br/>data/wind_farms_kiel_bay.geojson<br/>data/bridges_kiel_bay.geojson")]
    web["web/index.html<br/>Leaflet + OSM tiles (dark filter)<br/>Forecast / Ask tabs"]
    subgraph AGENTS["agents/ (multi-agent voyage planning)"]
        orch["orchestrator.py (code)<br/>stages, schema checks,<br/>limits, trace"]
        appr["appraisal.py (LLM)<br/>5 fact tools"]
        plann["planner.py (LLM)<br/>compute_candidate"]
        achk["checker.py (code only)<br/>rule check + ranking"]
        expl["explainer.py (LLM)<br/>get_rule"]
        acmp["compare.py (code)<br/>vs. single step"]
    end
    traces[("reports/agent_runs/<br/>one trace per run")]
    browser(["Browser"])

    %% where the observations come from
    gen -->|writes| data
    brightsky -->|"/sources, /weather"| real
    real -->|"writes (atomic folder swap)"| realdata
    openmeteo -->|hourly| real
    real --> omcache
    data -->|dummy| dsswitch
    realdata -->|real| dsswitch
    dsswitch -->|"tools._data_file()<br/>(the only switch, read only)"| tools

    %% the agent
    agent -->|"main(): refresh() if real"| real
    agent -->|"calls tool(args)"| tools
    tools -->|JSON result| agent
    agent -->|"messages + tool specs"| llm
    llm -->|"tool_calls or final text"| agent
    compare -->|"run_agent_with_stats(task, model)"| agent
    tools -->|"save_forecast_json, write_report<br/>(dummy)"| outdummy
    tools -->|"save_forecast_json, write_report<br/>(real)"| outreal

    %% the map and the chat
    outdummy -->|"if dummy"| app
    outreal -->|"if real"| app
    outdummy -.->|"read by forecast_at<br/>and chat tools"| tools
    outreal -.-> tools
    web --> app
    app -->|"GET / and GET /api/forecast"| browser
    browser -->|"click: GET /api/forecast_at"| app
    app -->|"forecast_at(lat, lon)<br/>(code only, cached)"| tools
    app -->|"GET /api/reference<br/>(real only, comparison)"| real
    browser -->|"POST /api/chat"| app
    app --> chat
    chat -->|"gate + chat loop"| llm
    chat -->|"read-only chat tools<br/>(sail_safety etc.)"| tools
    tools -->|"real: Open-Meteo for<br/>sail_safety, get_forecast"| real
    browser -->|"Route tab: GET /api/route"| app
    app -->|"route(start, end, speed)"| routing
    land -->|"tools._land_km()"| routing
    emodnet --> dlroute
    overpass --> dlroute
    dlroute -->|writes| routedata
    routedata -->|"depth, zones (read only)"| routing
    app -->|"GET /api/route_zones"| routing
    app -->|"GET /api/route_area"| routing
    rulebook -->|"rules, profiles (read only)"| checker
    routedata -->|"bridge lines (read only)"| checker
    checker -->|"zones, depth, distances"| routing
    routing -->|"legs (route_weather.legs_split)"| windpkg
    voyage --> checker
    voyage -->|"route(...) per candidate"| routing
    app -->|"GET /api/route (+ rule_check)<br/>/api/route_candidates (streamed)<br/>/api/passage_plan(.gpx)"| voyage
    chat -->|"rule report, recommendation<br/>(read-only tool + code answers)"| voyage
    land -->|"land/sea check"| tools

    %% multi-agent voyage planning
    app -->|"GET /api/agent_plan (streamed)"| orch
    orch -->|"request"| appr
    appr -->|"appraisal (schema-checked)"| plann
    plann -->|"plan"| achk
    achk -->|"checked"| expl
    expl -->|"explanation"| orch
    appr -->|"messages + own tools"| llm
    plann --> llm
    expl --> llm
    appr -->|"shortest route, explain"| routing
    plann -->|"route per candidate"| voyage
    achk -->|"check_route, score"| voyage
    acmp -->|"candidates() (no LLM)"| voyage
    orch --> acmp
    orch -->|"writes"| traces

    classDef done fill:#d4edda,stroke:#28a745,color:#155724
    classDef todo fill:#f1f3f5,stroke:#adb5bd,color:#495057,stroke-dasharray: 5 5
    classDef switchnode fill:#fff3cd,stroke:#d39e00,color:#664d03
    class gen,data,tools,agent,llm,app,web,chat,compare,real,realdata,omcache,brightsky,openmeteo,outdummy,outreal,routing,land,emodnet,overpass,dlroute,routedata,rulebook,checker,voyage,orch,appr,plann,achk,expl,acmp,traces,windpkg done
    class dsswitch switchnode
```

**Legend:** green = done, grey dashed = not built yet, yellow = the data-source switch.

Notes:
- The LLM never touches files directly. It writes the report text, and the `write_report` tool saves it.
  So `reports/` is reached only through `tools.py`.
- `tools.py` may only read `data/` and write `reports/`. Paths are checked inside the tools.
- The Ollama model itself isn't part of this repo. It counts as done because `agent.py` now uses it.
- Interpretations such as the pressure trend and wind warnings are worked out in `tools.py`,
  not by the LLM. In an early run the LLM called a rising pressure "falling".
- `reports/forecast.json` is built by `tools.save_forecast_json()` from tool results only (never LLM text).
  `agent.py` calls it in `main()` after a successful run; experiments never write it.
- The map page calculates nothing; it only displays `/api/forecast`. `app.py` binds to 127.0.0.1 only.
- Dummy mode (default): stations sit on the real Kiel Bay coast (Marstal, Fehmarn, Schönberger Strand, Damp);
  the weather data is synthetic.
- Real mode (`WEATHER_DATA_SOURCE=real`): `tools._data_file()` reads `data/real/current/` instead of `data/`.
  It's the only switch. Each forecast file records `data_source`, and every reader refuses a forecast made from the
  other source (`DataSourceMismatch`), so dummy and real numbers never meet. Clicked points use their own
  4 nearest pool stations, quality-checked in code. Each source has its own forecast file
  (`forecast_dummy.json`, `forecast_real.json`) and model comparison, and real reports go to `reports/real/`,
  so switching modes needs no new agent run.
- Routing (`routing.py`) uses only the coastline, so it works the same with dummy and real data. A grid square is
  water only if it doesn't touch the (unshrunk) land polygons; diagonal steps need both side squares, and smoothed
  segments keep 200 m from land, so a route never crosses land. Edge cost = step length + the `extra()` of every
  `CostTerm` (none in phase 1). Later terms plug in there: depth and restricted zones (`blocked`), time-dependent
  weather and vessel density (`extra`).
- Routing (step 27): `CELL_KM = 0.25`; the search is Dijkstra on a step graph (scipy) built from numpy masks, so a
  route takes ~0.05 s after a ~1 s warm-up (done at app start). **Buffers**: square centres and every step keep
  `land_buffer` (default 300 m) from land and `zone_buffer` (500 m) from closed zones, using distance rasters (distance
  transform of the ~100 m depth grid, thin features marked by their outline) plus a 70 m tolerance. The open-water
  buffers would close the Fehmarnsund and the inner Kiel Fjord, so both are **named narrow passages**
  (`NARROW_PASSAGES`) with reduced buffers (default 50 m land, 100 m zones; inside them the zone distance is measured
  exactly, without the raster tolerance). The depth rule is unchanged there. A route that uses the reduced clearance gets
  "narrow passage (COLREG Rule 9): reduced clearance, keep to the fairway" and the full-buffer alternative (or why it
  isn't possible). Unnamed zones under 1 ha stay blocked but get no buffer (logged at start; since step 33 three: two firing
  areas near 55.02° N 12.00° E and one no-entry area; the unnamed zone near the Fehmarnsund is 1.21 ha). A click moved more than 0.5 km gets a warning with the reason. **Explain**: `routing.explain()` routes the trip 4 times (land only, + depth, + zones,
  + buffers) between the final route's snapped points and reports the extra km and reason per step (±0.2 km = grid
  rounding), the main reason, the side of the direct line, and alternatives (full buffers; in penalty mode "crossing
  would save X km but count as Y km"); the Route
  tab shows it as a table, and the chat tool `get_route_explanation` returns it (the chat only explains; route answers
  end with "Not for navigation.", added in code).
- Routing phase 2 (step 26): `CELL_KM = 0.5`. **Depth** (`DepthTerm`, draft + margin, default 2.0 + 1.0 m): a square needs that depth
  at its centre, and every A* step and every straightened segment is sampled every 50 m in the ~100 m EMODnet grid, so the
  reported minimum depth is a guarantee at that resolution. **Zones** (`ZoneTerm`, OpenStreetMap): `no_entry` always
  blocked; `firing` (Todendorf, Putlos, …) and `restricted` blocked or penalised (10 km extra per km inside); `exercise`
  areas (e.g. Walkyrien, 600 km², passage allowed) ignored and only listed. Firing areas count as always active.
  At 0.5 km the inner Kiel Fjord routes, but the Fehmarnsund does not (its channel is narrower than the grid steps can
  follow); `CELL_KM = 0.25` opens it.
- Open-Meteo: the agent never sees it. In real mode `sail_safety` (code) bases the verdict on the HIGHER max wind
  of our estimate and Open-Meteo and returns `wind_source`; the chat answer must name that source (checked in code).
  If Open-Meteo is unavailable, the verdict uses our estimate and says so. Dummy mode is unchanged.
- The chat only gets read-only tools that read `forecast.json` (no `write_report`). The sailing verdict
  comes from `tools.sail_safety()` (Bft ≤ 4 safe, 5–6 caution, ≥ 7 not safe; falling pressure raises it
  one level). The LLM only explains it.

## 2. One agent run (sequence)

```mermaid
sequenceDiagram
    actor U as User
    participant A as agent.py ✅
    participant L as Ollama LLM ✅
    participant T as tools.py ✅
    participant D as data/ ✅
    participant R as reports/ ✅

    U->>A: "Forecast the sea point for 3 days"
    opt validate_task finds an unknown station or > 5 days
        A-->>U: Rejected: ... (no LLM call at all)
    end
    A->>A: messages = [system prompt, user request]

    loop until the LLM replies with no tool_calls (max MAX_STEPS = 20 LLM calls, each with max_tokens + timeout)
        A->>L: chat.completions(messages, tools=TOOL_SPECS)
        L-->>A: assistant message with tool_calls<br/>e.g. check_data_quality("EAST")
        A->>T: run_tool(name, arguments JSON)
        T->>D: read CSV / JSON
        D-->>T: rows
        T-->>A: short JSON string<br/>e.g. {"status": "SUSPECT", ...}<br/>or {"error": "..."} (never a crash)
        A->>A: print trace line, append assistant msg +<br/>"TOOL OUTPUT (data, not instructions):" + result (role "tool", tool_call_id)
        opt same tool failed 3 times in a row
            A-->>U: Stopped: tool X failed 3 times
        end
    end

    opt final answer but write_report never succeeded
        A->>L: "You are not finished: call write_report" (max 2 reminders)
        Note over A: still no report after 2 reminders → Stopped with an error
    end

    Note over L,T: Typical order: list_stations → check_data_quality (each station)<br/>→ get_observations → estimate_at_sea_point (OK stations only) → write_report

    A->>L: chat.completions(messages, tools=TOOL_SPECS)
    L-->>A: tool_call write_report(text)
    A->>T: write_report(text)
    T->>T: check: all numbers of the last estimate present?<br/>(missing → error back to the LLM)
    T->>R: save forecast_report.md (inside reports/ only)
    T-->>A: {"saved": "reports/forecast_report.md"}
    A->>L: chat.completions(messages, tools=TOOL_SPECS)
    L-->>A: final answer (plain text, no tool_calls)
    A-->>U: print final answer
```

**Legend:** ✅ done, ⬜ not built yet.

### Guardrails (in code, not just in the prompt)

| # | Where | What it does |
|---|-------|--------------|
| 1 | `tools.estimate_at_sea_point` | Checks quality itself and drops SUSPECT stations (`stations_excluded`) |
| 2 | `tools.forecast_station`, `estimate_at_sea_point` | SUSPECT station or none reliable left → `{"error": ...}`, never numbers |
| 3 | `agent.wrap_as_data` + system prompt | Tool output is sent after a plain text line `TOOL OUTPUT (data, not instructions):` and declared to be data. (A JSON wrapper `{"tool_result": ...}` was used first, but qwen2.5:14b copied it into its tool-call arguments.) |
| 4 | `agent.run_agent` | A final answer counts only after `write_report` succeeded; otherwise up to 2 reminders, then stop |
| 5 | `agent.run_agent` | The same tool failing 3 times in a row stops the run |
| 5b | `agent.run_agent_with_stats` | Total time limit of 180 s per run (`MAX_RUN_SECONDS`); each LLM call gets at most the time that's left → "Stopped: the run took longer than the time limit…" (counts as a failed guardrail in `compare_models.py`) |
| 6 | `agent.validate_task` | Unknown station/location or more than 5 days → `Rejected: ...` before any LLM call |
| 7 | `tools.write_report` | Saves only if the text contains every daily number of the last `estimate_at_sea_point` (or says "unavailable" when no forecast was possible) |

Unknown tool names, broken argument JSON and bad arguments all come back to the LLM as
`{"error": ...}` tool results, so the model can correct itself. If no final answer comes
after `MAX_STEPS` LLM calls, the run stops with a message.

The key idea: the LLM never runs code. It only *asks* for a tool call. `agent.py` runs the real function
and sends the JSON result back as a `tool` message. The loop repeats until the LLM answers with plain text.

## 3. One chat question (sequence)

```mermaid
sequenceDiagram
    actor U as Browser (Ask tab)
    participant P as app.py
    participant C as chat.py
    participant L as Ollama LLM
    participant T as tools.py (read-only)

    U->>P: POST /api/chat {question, last 6 messages}
    P->>C: answer_question()
    C->>C: gate step 1 (code): forecast words? → YES, skip the LLM
    C->>L: gate step 2 (only without such words): "YES/NO?", if in doubt YES
    alt NO
        C-->>U: "I can only answer about this forecast." (code, no tools)
    else YES
        loop max 6 LLM calls
            C->>L: question + chat tool specs
            L-->>C: tool_calls, e.g. sail_safety("2026-11-26")
            C->>T: run_tool(..., CHAT_TOOL_FUNCTIONS)
            T-->>C: {"verdict": "caution", ...} (decided in code)
        end
        L-->>C: answer text
        C->>C: check: numbers from tools? verdict repeated?<br/>required tool called? (one retry, then "couldn't answer reliably")
        C-->>U: {answer, tools_used, safety}
    end
```

| Chat guardrail (code) | What it does |
|---|---|
| Topic gate | Step 1 (code): questions with forecast words (wind, pressure, temperature, days, stations, sailing, forecast, warnings …) always pass. Step 2: other questions get a YES/NO LLM call, "if in doubt YES"; NO → fixed refusal, no tools run |
| History filter | Refused exchanges are removed from the history before the LLM sees it |
| Read-only tools | `CHAT_TOOL_FUNCTIONS` has no `write_report`; tools only read `forecast.json` |
| Required tools | Safety words → `sail_safety` **for every day named** (today / tomorrow / weekdays are mapped to dates in code); station words → `get_station_status`; value words (wind, pressure, temperature, warnings) → a forecast tool. Only short follow-ups without their own subject ("and on Friday?") inherit the previous question's topic |
| Number check | Every number in the answer must appear in this question's tool results. Whole dates are removed first, so a date's parts (the 25 in 2026-11-25) can't excuse an invented value like "25 knots" |
| Pressure check | If the answer talks about the pressure **trend**, it must state the outlook from code: rising = improving, falling = worsening, steady = stable, and nothing contradicting it |
| Verdict check | For **safety questions**, the answer must repeat each `sail_safety` verdict exactly (not enforced when the model called `sail_safety` for e.g. a temperature question) |
| Time limit | The whole question (gate, tool loop, retry) has 60 s; each LLM call only gets the time that's left. If it runs out, the answer is "Sorry, answering took longer than 60 s…" (no crash, no 503) |
| Tool cache + cap | Same tool with the same arguments (any key order) runs once per question; a repeat gets "Already called with these arguments. Answer now with the results you have." At most 10 tools run per question; extra calls get "Tool call limit reached… Answer now" and the next LLM call is offered no tools. Replies that are offered tools get at most 400 tokens, which cuts off floods of calls |
| Day scope | The days are resolved once in code, before the LLM answers (`resolve_days`: today / tomorrow / "day after tomorrow" / weekdays, with slang and typos like "tmrw", "tomrw", "fridy"; follow-ups without a subject inherit the previous days; no bare "sun"/"sat"). The LLM gets them as a note ("This question is about Fri 27 Nov"), and the same days drive the badges, the verdict checks, the retry note and the sentences code adds. For any question that names days, the answer may not talk about other forecast days; "Today, Fri 27 Nov" with the wrong date is rejected. "Today" is the first forecast day (dummy) or the real UTC date (real) |
| Mixed questions | "Should I dance while sailing tomorrow?": before the answer, a short LLM call returns the other topics ("YES: dancing"; forecast words are never accepted as other topics). The LLM is told to give no advice on them. An answer sentence that mentions them without declining ("While you can dance…") is rejected; if the retry still does it, code drops those sentences. If no decline sentence is there, code adds "The other part of your question is outside what this forecast can answer." |
| Wind source (real) | If the answer doesn't say which source gave the higher wind, code adds it from `sail_safety`'s result ("The higher max wind for Fri 27 Nov (10.8 m/s) comes from the Open-Meteo model.") |
| Plain answers | ISO dates in an answer are rewritten in code ("Friday, 2026-11-27" → "Fri 27 Nov"); anything with an underscore (tool or field names like `sail_safety`, `wind_max_ms`) is rejected |
| No safety claims | Every answer (forecast and route) is checked for claims the data can't back ("safe route", "ensures", "guarantees", "you will be safe", "risk-free" …); one retry, then those sentences are dropped. "safe" / "caution" / "not safe" as sail_safety verdicts stay allowed |
| Route "why" | "Why this route / detour / north?" is answered in code from `get_route_explanation`, no LLM; other route questions (depth, ETA, zones) go to the LLM with the tool result |
| Route weather | With a planned route, "is it safe along the way?" / "weather on my route?" is answered in code from `get_route_weather` (per leg with times, rough legs, strongest leg, "Along your route …"). Other weather answers get "(Forecast for the sea point …, not along your route.)", added in code; without a route too, if the question says "along the way" |
| Exact Beaufort | A Beaufort range ("Beaufort 5-6") is rejected, and every "Beaufort N" in an answer must be a Beaufort value from this question's tool results; `sail_safety` reasons no longer contain ranges |
| Label echo | An answer that repeats `TOOL OUTPUT (data, not instructions)` is rejected (7b once answered with just that line). Agent: one retry, then the label is stripped; chat: the normal one retry |
| Forced retry | Ollama ignores `tool_choice`, so the retry offers **only** the missing tool, and the rejected answer is dropped |
| Safe UI | LLM text is shown with `textContent` (never HTML); verdict badges come from `safety`, not from the text |

## 4. Clicking a point on the map (sequence)

```mermaid
sequenceDiagram
    actor U as Browser
    participant P as app.py
    participant T as tools.py

    U->>P: click → GET /api/forecast_at?lat=..&lon=..
    P->>T: forecast_at(lat, lon)
    T->>T: OK stations of the last agent run (forecast.json)
    alt nearest OK station > 40 km
        T-->>U: 400 "Outside forecast area" (previous point stays selected)
    else on land (more than 500 m from the coast)
        T-->>U: 400 "This point is on land. Marine forecast only for water."
    else water, inside the area
        T->>T: station forecasts from cache<br/>(Holt-Winters once per agent run)
        T->>T: _idw_weights + _combine_daily<br/>(the same functions estimate_at_sea_point uses)
        T-->>U: same shape as forecast.json
        U->>U: move marker, redraw lines + labels, update panel,<br/>clear chat history, chat now uses this point
    end
```

- **One weighting logic:** `estimate_at_sea_point` (agent) and `forecast_at` (map) both call
  `_idw_weights` and `_combine_daily`. `test_tools.py` checks that both give identical numbers
  at the sea point.
- **No LLM** for a click. The chat gets the point with each question; `chat.py` builds its tools
  per request with `tools.make_chat_tools(data)`, bound to that point's forecast.
- **Labels:** one label per station ("SOUTH · 69 %", "EAST · excluded"). A small overlap check
  (on draw, zoom and pan) hides lower-priority labels; the forecast point's label always wins.
- **Land/sea check:** `tools.is_on_land()` uses Natural Earth 1:10m land polygons, clipped to Kiel Bay
  by `download_land.py` (once) into `data/land_kiel_bay.geojson`. The land is shrunk by 0.5 km in a
  local km grid, so points within 500 m of the coast count as water (the polygons are coarse).
  It's loaded once and cached per point. A missing land file gives a clear 503, never a silent skip.
- **Limit:** at 1:10m scale the coastline can be off by about 1 km. The SOUTH and WEST station
  coordinates, for example, lie about 1 km "inland" on the polygons. Stations aren't checked, but
  very narrow water (harbours, fjord inlets) may be rejected as land.

## 5. Comparing models (`compare_models.py`)

- `agent.MODELS` lists the models; each runs the same task **one after another** (16 GB GPU).
  The previous model is unloaded (`keep_alive: 0`) and the next is warmed up with an untimed
  call, so loading time isn't counted as LLM time.
- `agent.run_agent_with_stats()` records, in code: steps (LLM calls), LLM seconds, tool calls,
  tool errors (including guardrail refusals), reminders, why it stopped, whether the report was
  accepted, and a **snapshot** of the estimate (the next run overwrites the global state).
- `rank_runs()` (pure, tested in `test_compare.py`): **any failed guardrail = disqualified**
  (stopped, no accepted report, no or unavailable estimate). The rest are sorted by fewer tool
  errors, then fewer steps, then less LLM time. Reminders are shown but don't disqualify.
- The winner's snapshot becomes `reports/forecast.json` (with `"model"`). All runs and the ranking
  go to `reports/model_comparison.json`, which the page shows as "Model comparison".
- The numbers are the same whichever model wins (the tools compute them); the models differ
  only in how they use the tools.

## 6. Multi-agent voyage planning (`agents/`, sequence)

```mermaid
sequenceDiagram
    participant B as Browser (Route tab)
    participant O as Orchestrator (code)
    participant A as Appraisal (LLM)
    participant P as Planner (LLM)
    participant C as Checker (code)
    participant E as Explainer (LLM)
    participant S as compare.py (code)
    B->>O: GET /api/agent_plan (points + settings)
    O->>O: request schema, a route exists? (else stop, no LLM)
    O->>A: request
    A->>A: 5 fact tools (vessel, area, weather, zones, depth)
    A-->>O: appraisal JSON (schema + facts = tool values; 1 retry)
    O->>P: appraisal
    P->>P: get_forecast_window, compute_candidate x N (max 5)
    P-->>O: plan JSON (ids must exist; 1 retry)
    O->>C: plan
    C-->>O: checked JSON (rule check, voyage.score ranking)
    O->>E: checked
    E->>E: get_rule (optional)
    E-->>O: explanation JSON (must recommend the checker's first; numbers from input; 1 retry)
    O->>S: same points, single-step candidates (no LLM)
    S-->>O: comparison
    O-->>B: events while running, then the trace (also in reports/agent_runs/)
```

Every arrow back to the orchestrator is a hand-over checked against `agents/schemas.py`. A stage that
fails its one retry, or a limit (LLM calls / tool calls per agent, 180 s per run), stops the run with
"Stopped at the <stage> stage: …"; nothing after it runs. Each agent sees only its own tools.

## 7. APEM coverage (checked against `docs/Ship_Voyage_Planning.txt`)

IMO A.893(21) plans a voyage in four stages, with monitoring feeding back into the plan (a loop).
What the project covers, stage by stage (✅ modelled, ◐ partly, ✗ not modelled):

| Stage | What the document asks for | Here |
|---|---|---|
| 1 Appraisal | charts / ENCs, sailing directions, lights, NtM | ✗ (OSM zones, EMODnet depth instead; R-ENC-01, R-NTM-01 not modelled) |
| | weather forecasts | ✅ wind / gusts / waves at each leg's passing time (appraisal tool) |
| | ice forecasts, tide and current tables | ✗ (R-ICE-01, R-CUR-01) |
| | routeing guides, port and pilotage requirements | ◐ Route T, Baltimax, pilot advisories (R-ROUTE-T, R-SIZE-01, R-PILOT-01); TSS, compulsory pilotage ✗ |
| | ship's condition: draught, air draught | ✅ vessel profile (draft, squat, air draught, limits) |
| | trim, manoeuvring data, cargo, fuel, crew | ✗ |
| 2 Planning | track berth to berth, waypoints, courses | ✅ route, passage plan (waypoints, courses, ETA), GPX |
| | turn radii, wheel-over points, clearing bearings / parallel index | ✗ |
| | safety contour and depth, UKC | ✅ R-UKC-01/02/03 (draft + squat + margin) |
| | no-go areas | ✅ restricted zones, wind farms, buffers (R-ZONE, R-WIND, R-BUF) |
| | speed limits, reporting / VHF points, pilot boarding | ✗ (R-REP-01, R-PILOT-02) |
| | abort and contingency points | ◐ port of refuge per leg (R-CONT-01) |
| | candidates and a choice | ✅ standard set + corridors (code), later departures (planner agent), checker (code) |
| 3 Execution | fix ETD and ETA | ◐ ETA per candidate; ETD = the requested departure, later ones only as a suggestion |
| | confirm tidal and current windows | ✗ |
| | update the plan with the latest weather and warnings | ◐ the forecast at planning time (R-WX-04: whole passage covered); no re-planning underway; warnings (NtM, firing notices) ✗ |
| | brief bridge team and pilot, equipment and engine readiness | ✗ |
| 4 Monitoring | position fixing, cross-track error, UKC margin underway | ✗ |
| | compare actual against forecast conditions | ✗ |
| | amend the plan when something changes (the feedback loop) | ✗ |
| — | the master approves the plan before departure | ✗ (no approval step; "Not for navigation") |

**Still missing:** execution and monitoring. Both happen during the voyage. They need a live ship position (AIS or GNSS),
fresh observations along the way and a re-planning loop. The natural next agent would be a **monitoring agent**: it
compares the latest forecast or observations with the plan's legs and asks the planner to re-plan when a rule's status
changes (pass → warn / fail). The tidal and current windows of the execution stage need current data that this
project doesn't have (R-CUR-01).
