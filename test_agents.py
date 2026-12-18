"""Tests for the multi-agent voyage planning (agents/).

Offline (default): a FAKE LLM client plays the three LLM agents, so the hand-overs, the
schema checks, the one retry, the own-tools rule and the limits are tested without Ollama.
Live (--live): one real run with Ollama in the current data mode (WEATHER_DATA_SOURCE).

Run:  python test_agents.py            (offline)
      python test_agents.py --live     (offline + one live run)
"""
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import clock
import tools

clock.freeze_for_tests()       # "now" is fixed: the tests give the same result on any day

import pandas as pd                                                 # noqa: E402
import rule_checker                                                # noqa: E402
import voyage                                                      # noqa: E402
from agents import appraisal, checker, checks, explainer, orchestrator, planner, schemas  # noqa: E402
from agents.context import Voyage                                  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   -> {detail}"))
    failures += 0 if ok else 1


# Kiel Bay, west -> east past the firing areas (the chat tests' ROUTE), small sailboat.
SETTINGS = {"profile": "small_sailboat", "draft_m": 2.0, "margin_m": 1.0, "speed_kn": 6, "air_draught_m": 14,
            "gust_limit_bft": 8, "wind_limit_bft": 6, "waves_limit_m": 1.5}
REQUEST = {"from_lat": 54.45, "from_lon": 10.45, "to_lat": 54.45, "to_lon": 10.95, "settings": SETTINGS}
MODELS = {"appraisal": "fake-appraisal", "planner": "fake-planner", "explainer": "fake-explainer"}


# ---------------------------------------------------------------------------
# A fake LLM client: client.chat.completions.create(...) like the OpenAI SDK
# ---------------------------------------------------------------------------

def reply(content):
    return NS(choices=[NS(message=NS(content=content if isinstance(content, str) else json.dumps(content),
                                     tool_calls=None))])


def calls(*named):
    return NS(choices=[NS(message=NS(content="", tool_calls=[
        NS(id=f"call{i}", function=NS(name=n, arguments=json.dumps(a))) for i, (n, a) in enumerate(named)]))])


def tool_results(messages):
    """name -> parsed result, from the tool messages so far."""
    names = {c["id"]: c["function"]["name"] for m in messages if m.get("tool_calls") for c in m["tool_calls"]}
    out = {}
    for m in messages:
        if m["role"] == "tool":
            out[names[m["tool_call_id"]]] = json.loads(m["content"].split("\n", 1)[1])
    return out


def agent_input(messages):
    return json.loads(messages[1]["content"].split("\n", 1)[1])


class FakeClient:
    """Plays each agent by its model name with a script: script[model](messages, n) -> response,
    where n counts that agent's calls. Records every call (model, offered tools)."""

    def __init__(self, script, delay=0.0):
        self.script, self.delay, self.log = script, delay, []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, model, messages, tools=None, **_kwargs):
        if self.delay:
            time.sleep(self.delay)
        n = sum(1 for m, _ in self.log if m == model)
        self.log.append((model, [t["function"]["name"] for t in tools or []]))
        return self.script[model](messages, n)


def good_appraisal(messages, n):
    """Calls all five tools, then copies their values exactly."""
    if n == 0:
        return calls(*[(name, {}) for name in appraisal.TOOL_NAMES.values()])
    r = tool_results(messages)
    w, d, v = r["get_weather_along_route"], r["get_depth_situation"], r["get_vessel_profile"]
    return reply({"draft_m": v["draft_m"], "required_depth_m": v["required_depth_m"], "min_depth_m": d["min_depth_m"],
                  "worst_wind_bft": (w["worst"] or {}).get("wind_bft"), "wind_limit_bft": v["wind_limit_bft"],
                  "forecast_end_utc": w["forecast_end_utc"], "zones_avoided": r["get_zones_near_route"]["zones_avoided"],
                  # neutral wording: true with any data (evaluative words need a warn / fail status)
                  "concerns": [{"topic": "weather", "text": f"The worst wind on the route is Beaufort {(w['worst'] or {}).get('wind_bft')}."}],
                  "summary": "Wind is the main concern; the depth is enough everywhere."})


def good_planner(messages, n):
    if n == 0:
        return calls(("get_forecast_window", {}), ("compute_candidate", {"variant": "shortest", "departure_offset_h": 0}),
                     ("compute_candidate", {"variant": "balanced", "departure_offset_h": 6}))
    return reply({"candidate_ids": _ids(messages), "notes": "The shortest route now and a weather-aware route 6 hours later."})


def _ids(messages):
    return [json.loads(m["content"].split("\n", 1)[1])["id"] for m in messages
            if m["role"] == "tool" and '"id": "C' in m["content"]]


def good_explainer(messages, n):
    data = agent_input(messages)
    best = data["recommended_id"] or data["least_bad_id"]
    c = next(c for c in data["candidates"] if c["id"] == best)
    rules = (c["fails"] + c["warnings"])[:1] or c["passed"][:1]
    head = (f"{c['label']} is recommended." if data["recommended_id"]
            else f"No candidate passes every rule; {c['label']} is the least bad and not recommended.")
    return reply({"recommended_id": data["recommended_id"],
                  "explanation": f"{head} It is {c['distance_km']} km long. Rule {rules[0]} decides the order.",
                  "cited_rules": rules})


GOOD = {"fake-appraisal": good_appraisal, "fake-planner": good_planner, "fake-explainer": good_explainer}


def planner_only_fn(variant, offset):
    """A planner that computes ONE candidate (code adds the rest of the single-step set)."""
    def script(messages, n):
        if n == 0:
            return calls(("compute_candidate", {"variant": variant, "departure_offset_h": offset}))
        return reply({"candidate_ids": _ids(messages), "notes": "One candidate."})
    return script


def run(script=None, **kw):
    client = FakeClient({**GOOD, **(script or {})}, kw.pop("delay", 0.0))
    trace = orchestrator.run(kw.pop("request", REQUEST), client=client, models=MODELS, save=kw.pop("save", False), **kw)
    return trace, client


def step(trace, name):
    return next((s for s in trace["steps"] if s["agent"] == name), None)


# ---------------------------------------------------------------------------
print("=== Schemas (agents/schemas.py) ===")
ok_plan = {"candidate_ids": ["C1"], "notes": "x"}
check("a valid hand-over passes", schemas.validate(ok_plan, schemas.PLAN) == [])
check("missing key named", schemas.validate({"notes": "x"}, schemas.PLAN) == ["candidate_ids: missing"])
check("wrong type named", any("expected array" in p for p in schemas.validate({**ok_plan, "candidate_ids": "C1"}, schemas.PLAN)))
check("extra key refused", any("not allowed" in p for p in schemas.validate({**ok_plan, "x": 1}, schemas.PLAN)))
check("too many items", any("at most 10" in p for p in schemas.validate({**ok_plan, "candidate_ids": ["C1"] * 11}, schemas.PLAN)))
bad_topic = schemas.validate({"topic": "storm", "text": "x"}, schemas.APPRAISAL["properties"]["concerns"]["items"])
check(f"enum checked ({bad_topic[0] if bad_topic else ''})", bad_topic and "not one of" in bad_topic[0])
check("integer is not boolean", schemas.validate(True, {"type": "integer"}) != [])

print("\n=== A full run with the fake LLM: hand-overs ===")
trace, client = run()
check(f"status ok ({trace['error']})", trace["status"] == "ok")
check("four stages in order", [s["agent"] for s in trace["steps"]] == list(orchestrator.STAGES))
app_out, plan_in = step(trace, "appraisal")["output"], step(trace, "planner")["input"]
check("the planner receives exactly the appraisal's hand-over", plan_in == app_out)
p_out, c_in = step(trace, "planner"), step(trace, "checker")["input"]
check("the checker receives the planner's hand-over plus the ids code added (the single-step set)",
      set(c_in["candidate_ids"]) == set(p_out["output"]["candidate_ids"]) | set(p_out["added_by_code"])
      and c_in["notes"] == p_out["output"]["notes"])
check("the explainer receives exactly the checker's hand-over",
      step(trace, "explainer")["input"] == step(trace, "checker")["output"])
check("the checker is code only (no LLM call, no model)",
      step(trace, "checker")["llm_calls"] == 0 and step(trace, "checker")["model"] is None)
check("each agent ran on its own model", [m for m, _ in client.log] ==
      ["fake-appraisal", "fake-appraisal", "fake-planner", "fake-planner", "fake-explainer"], client.log)
offered = {m: set(t) for m, t in client.log if t}
check("each agent is offered only its own tools",
      offered["fake-appraisal"] == set(appraisal.TOOL_NAMES.values())
      and offered["fake-planner"] == {"get_forecast_window", "get_corridors", "compute_candidate"}
      and offered["fake-explainer"] == {"get_rule"}, offered)
checked = step(trace, "checker")["output"]
check("the checker's ranking is voyage.score's", checked["ranking"] == [c["id"] for c in sorted(
    checked["candidates"], key=lambda c: voyage.score({**c, "worst_waves_m": c["worst_waves_m"]}))])
check("answer: the explanation + 'Not for navigation.'", trace["result"]["answer"].endswith("Not for navigation."))
check("the trace counts the LLM calls", trace["llm_calls"] == 5)
check("every step has input, output and seconds",
      all("input" in s and s.get("output") is not None and "seconds" in s for s in trace["steps"]))

print("\n=== Schema failures: one retry, then stop ===")
def appraisal_wrong_draft_once(messages, n):
    if n == 1:
        r = good_appraisal(messages, n)
        bad = json.loads(r.choices[0].message.content)
        return reply({**bad, "draft_m": 9.9})
    return good_appraisal(messages, n)
trace, client = run({"fake-appraisal": appraisal_wrong_draft_once})
a = step(trace, "appraisal")
check("a wrong fact is caught and fixed in the one retry", trace["status"] == "ok" and a["retries"] == 1
      and any("draft_m: you wrote 9.9" in p for p in a["problems"][0]), a["problems"])
retry_msgs = [m for m, _ in client.log]
check("the retry is one more LLM call of the same agent", retry_msgs.count("fake-appraisal") == 3, retry_msgs)

trace, client = run({"fake-appraisal": lambda m, n: calls(*[(x, {}) for x in appraisal.TOOL_NAMES.values()])
                     if n == 0 else reply("The appraisal: all fine.")})
check(f"not JSON twice -> stop at the appraisal ({trace['error']})",
      trace["status"] == "failed" and trace["stage"] == "appraisal" and "after one retry" in trace["error"])
check("nothing after a failed stage runs", [s["agent"] for s in trace["steps"]] == ["appraisal"])
check("the trace keeps the problems and the rejected replies", step(trace, "appraisal")["problems"]
      and step(trace, "appraisal")["retries"] == 1 and step(trace, "appraisal")["rejected"] == ["The appraisal: all fine."] * 2)

trace, _ = run({"fake-appraisal": lambda m, n: reply({"draft_m": 2.0})})
check("schema problems named (missing keys)", trace["status"] == "failed"
      and any("missing" in p for p in step(trace, "appraisal")["problems"][0]))
SHAPED = {"draft_m": 2.0, "required_depth_m": 3.0, "min_depth_m": 6.6, "worst_wind_bft": 7, "wind_limit_bft": 6,
          "forecast_end_utc": "2026-11-27T23:00Z", "zones_avoided": [], "concerns": [{"topic": "other", "text": "x"}],
          "summary": "x"}
trace, _ = run({"fake-appraisal": lambda m, n: reply(SHAPED)})
check("valid shape but no tools called: caught ('call these tools first')",
      trace["status"] == "failed" and any("call these tools first" in p for p in step(trace, "appraisal")["problems"][0]))

trace, _ = run({"fake-planner": lambda m, n: reply({"candidate_ids": ["C1", "C7"], "notes": "x"})})
check(f"planner: invented ids refused, then stop ({trace['error']})", trace["status"] == "failed"
      and trace["stage"] == "planner" and any("never returned" in p for p in step(trace, "planner")["problems"][0]))

def explainer_other(messages, n):
    r = json.loads(good_explainer(messages, n).choices[0].message.content)
    data = agent_input(messages)
    other = next((c["id"] for c in data["candidates"] if c["id"] != data["recommended_id"]), "C9")
    return reply({**r, "recommended_id": other})
trace, _ = run({"fake-explainer": explainer_other})
check("explainer: another recommendation than the checker's is refused (code decides)",
      trace["status"] == "failed" and any("checker's ranking decides" in p for p in step(trace, "explainer")["problems"][0]))

def explainer_number(messages, n):
    r = json.loads(good_explainer(messages, n).choices[0].message.content)
    return reply({**r, "explanation": r["explanation"] + " The trip saves 37.5 minutes."})
trace, _ = run({"fake-explainer": explainer_number})
check("explainer: an invented number is refused", trace["status"] == "failed"
      and any("37.5" in p for p in step(trace, "explainer")["problems"][0]))

def explainer_claim(messages, n):
    r = json.loads(good_explainer(messages, n).choices[0].message.content)
    return reply({**r, "explanation": r["explanation"] + " This is a safe route."})
trace, _ = run({"fake-explainer": explainer_claim})
e = step(trace, "explainer")
check("explainer: a safety claim is refused, then (only problem left) its sentence is dropped, like the chat",
      trace["status"] == "ok" and e.get("repaired") and any("claim safety" in p for p in e["problems"][0])
      and "safe route" not in trace["result"]["answer"], e.get("problems"))

def explainer_exceed(extra):
    def script(messages, n):
        # 5 and 6 are in the input (the sailboat's R-WX-01 limit "≤ Beaufort 6 (caution from 5)"), the limit is
        # right: only the exceed check refuses this sentence (Beaufort 5 can't exceed Beaufort 6)
        r = json.loads(good_explainer(messages, n).choices[0].message.content)
        return reply({**r, "explanation": r["explanation"] + " A wind of Beaufort 5 exceeds the limit of Beaufort 6."
                      + extra})
    return script
trace, _ = run({"fake-explainer": explainer_exceed("")})
e = step(trace, "explainer")
check("explainer: a wrong exceed claim (twice) -> after the retry its sentence is removed, the run passes",
      trace["status"] == "ok" and e.get("repaired") and len(e["problems"]) == 2
      and all(p.startswith(checks.EXCEED_PROBLEM) for p in e["problems"][-1])
      and len(e["removed_sentences"]) == 1 and "exceeds the limit" in e["removed_sentences"][0]
      and "exceeds the limit" not in trace["result"]["answer"], (trace["status"], e.get("problems"), e.get("removed_sentences")))
trace, _ = run({"fake-explainer": explainer_exceed(" It saves 37.5 minutes.")})
e = step(trace, "explainer")
check("explainer: exceed claim + another problem (invented number) -> nothing dropped, the run fails",
      trace["status"] == "failed" and not e.get("repaired") and "removed_sentences" not in e, e.get("problems"))

def explainer_claim_and_number(messages, n):
    r = json.loads(explainer_claim(messages, n).choices[0].message.content)
    return reply({**r, "explanation": r["explanation"] + " It saves 37.5 minutes."})
trace, _ = run({"fake-explainer": explainer_claim_and_number})
check("explainer: a claim AND an invented number: no repair, the run stops", trace["status"] == "failed")

def explainer_no_warnings(messages, n):
    r = json.loads(good_explainer(messages, n).choices[0].message.content)
    return reply({**r, "explanation": r["explanation"] + " It has no warnings."})
trace, _ = run({"fake-explainer": explainer_no_warnings})
best = trace["steps"][2]["output"]
named = best["recommended_id"] or best["least_bad_id"]
has_warnings = next(c for c in best["candidates"] if c["id"] == named)["warnings"]
check("explainer: 'no warnings' for a candidate with warnings is refused",
      (trace["status"] == "failed" and any("has warnings" in p for p in step(trace, "explainer")["problems"][0]))
      if has_warnings else trace["status"] == "ok", (has_warnings, trace["error"]))

print("\n=== Own tools only, limits ===")
def planner_foreign(messages, n):
    if n == 0:
        return calls(("get_vessel_profile", {}))
    return good_planner(messages, n - 1)
trace, _ = run({"fake-planner": planner_foreign})
foreign = step(trace, "planner")["tool_calls"][0]
check("another agent's tool is refused ('not one of your tools')",
      foreign["name"] == "get_vessel_profile" and "not one of your tools" in foreign["result"], foreign)
check("... and the run goes on (the model can correct itself)", trace["status"] == "ok", trace["error"])

trace, _ = run({"fake-planner": lambda m, n: calls(("get_forecast_window", {}))})
p = step(trace, "planner")
check(f"endless tool calls stop at the limits ({trace['error']})", trace["status"] == "failed"
      and p["llm_calls"] <= 8 and len(p["tool_calls"]) <= 9 and "LLM calls" in trace["error"])

trace, _ = run({"fake-planner": lambda m, n: calls(*[("compute_candidate", {"variant": v, "departure_offset_h": h})
                                                     for v in planner.VARIANTS for h in (0, 1, 2)]) if n == 0
                else good_planner(m, 1)})
check(f"at most {planner.MAX_CANDIDATES} candidates are computed",
      len([c for c in step(trace, "planner")["tool_calls"] if '"id": "C' in c["result"]]) == planner.MAX_CANDIDATES)

trace, _ = run(delay=0.6, time_limit_s=1.0)
check(f"the run's time limit stops it with a clear message ({trace['error']})",
      trace["status"] == "failed" and "time limit" in trace["error"] and trace["seconds"] < 5)

trace2, client2 = run(request={**REQUEST, "from_lat": 54.10, "from_lon": 10.60})     # far inland: no route
check(f"no route: stop before any LLM call ({trace2['error']})",
      trace2["status"] == "failed" and trace2["stage"] == "request" and not client2.log)
trace3, _ = run(request={"from_lat": 54.45})
check("an invalid request stops with the schema problems", trace3["status"] == "failed" and trace3["problems"])

print("\n=== Trace file, checker (code) ===")
trace, _ = run(save=True)
path = tools.REPORTS_DIR.parent / trace["trace_file"]
saved = json.loads(path.read_text(encoding="utf-8"))
check(f"trace written inside reports/ ({trace['trace_file']})",
      path.resolve().is_relative_to(tools.REPORTS_DIR.resolve()) and saved["run_id"] == trace["run_id"]
      and len(saved["steps"]) == 4)
path.unlink()

v = Voyage(**{k: REQUEST[k] for k in ("from_lat", "from_lon", "to_lat", "to_lon")}, settings=SETTINGS)
tl = planner.make_tools(v)
c1 = json.loads(tl["compute_candidate"].func(variant="shortest", departure_offset_h=0))
c1b = json.loads(tl["compute_candidate"].func(variant="shortest", departure_offset_h=0))
bad = json.loads(tl["compute_candidate"].func(variant="fastest", departure_offset_h=0))
check("compute_candidate: the same request gives the same id", c1["id"] == c1b["id"] == "C1")
check("compute_candidate: an unknown variant is an error", "error" in bad)
single = next(e for e in voyage.candidates(*v.points, SETTINGS) if e["type"] == "result")
out = checker.run(v, {"candidate_ids": ["C1"]}, {})
mine = out["candidates"][0]
theirs = next(c for c in single["candidates"] if c["kind"] == "shortest")
check("checker: the same rule check as the single-step candidates (shortest, +0 h)",
      mine["fails"] == theirs["fails"] and mine["warnings"] == theirs["warnings"] and mine["counts"] == theirs["counts"])

print("\n=== Standard set (= the single step's), flexible departure window, suggestion ===")
trace, _ = run({"fake-planner": planner_only_fn("safest", 0)})
p_step, out = step(trace, "planner"), step(trace, "checker")["output"]
at_requested = sorted(c["variant"] for c in out["candidates"] + out["duplicates"] if c["departure_offset_h"] == 0)
check(f"the planner computed only 'safest': code added the rest of the single-step set ({p_step['added_by_code']})",
      len(p_step["added_by_code"]) == len(planner.standard_kinds(Voyage(54.45, 10.45, 54.45, 10.95, settings=SETTINGS))) - 1
      and at_requested == sorted(planner.standard_kinds(Voyage(54.45, 10.45, 54.45, 10.95, settings=SETTINGS))))
check("the same route at the same departure is listed as a duplicate, not ranked twice",
      all(d["same_route_as"] in out["ranking"] and d["id"] not in out["ranking"] for d in out["duplicates"]))
check("the code-added candidates all depart as requested",
      all(c["departure_offset_h"] == 0 for c in out["candidates"] if c["id"] in p_step["added_by_code"]))
trace, _ = run({"fake-planner": planner_only_fn("balanced", 6)})
check("a planner that only explores a later departure: the whole standard set is still checked",
      sorted(c["variant"] for c in step(trace, "checker")["output"]["candidates"] + step(trace, "checker")["output"]["duplicates"]
             if c["departure_offset_h"] == 0)
      == sorted(planner.standard_kinds(Voyage(54.45, 10.45, 54.45, 10.95, settings=SETTINGS))))

v = Voyage(**{k: REQUEST[k] for k in ("from_lat", "from_lon", "to_lat", "to_lon")}, settings=SETTINGS)
tl = planner.make_tools(v)
window = json.loads(tl["get_forecast_window"].func())
check(f"default window {voyage.DEFAULT_DEPARTURE_WINDOW_H} h: latest_offset_h <= window ({window['latest_offset_h']})",
      window["departure_window_h"] == 12 and window["latest_offset_h"] <= 12)
check("an offset beyond the window is refused",
      "error" in json.loads(tl["compute_candidate"].func(variant="shortest", departure_offset_h=13)))
v0 = Voyage(**{k: REQUEST[k] for k in ("from_lat", "from_lon", "to_lat", "to_lon")}, settings={**SETTINGS, "departure_window_h": 0})
check("window 0: no later departure at all",
      "error" in json.loads(planner.make_tools(v0)["compute_candidate"].func(variant="shortest", departure_offset_h=1)))
check("the window setting is not passed to the router", "departure_window_h" not in voyage.router_settings(
    {**SETTINGS, "departure_window_h": 6}))

for offset in (3, 6, 12):
    trace, _ = run({"fake-planner": planner_only_fn("balanced", offset)})
    out = step(trace, "checker")["output"]
    later = next(c for c in out["candidates"] if c["departure_offset_h"] == offset)
    req = next(c for c in out["candidates"] if c["id"] == (out["recommended_id"] or out["least_bad_id"]))
    better = voyage.score(later) < voyage.score(req)
    check(f"balanced +{offset} h: recommendation stays at the requested departure; suggestion "
          f"{'shown' if better else 'none'} ({out['suggestion_reason']})",
          req["departure_offset_h"] == 0 and (out["suggestion_id"] == later["id"]) == better
          and trace["status"] == "ok" and (trace["result"]["suggestion"] is not None) == better
          and ("Suggestion (the recommendation stays" in trace["result"]["answer"]) == better)

print("\n=== Wording: evaluative words only for warn / fail ===")
checked_example = {"candidates": [
    {"id": "C1", "label": "C1 (shortest, +0 h)", "departure_offset_h": 0, "fails": ["R-WX-01"], "warnings": ["R-ZONE-03"],
     "passed": ["R-UKC-01", "R-WX-03"], "distance_km": 43.67},
    {"id": "C2", "label": "C2 (balanced, +6 h)", "departure_offset_h": 6, "fails": [], "warnings": ["R-ZONE-03"],
     "passed": ["R-UKC-01", "R-WX-01", "R-WX-03"], "distance_km": 43.67}],
    "recommended_id": None, "least_bad_id": "C1", "suggestion_id": "C2", "suggestion_reason": "x"}
flag = explainer.flagged_for(checked_example)
check("'exceeds' about a failed rule is fine (C1, R-WX-01 fail)",
      not __import__("agents.checks", fromlist=["x"]).wording_problems("C1 exceeds the wind limit of R-WX-01.", flag))
from agents import checks                                          # noqa: E402
check("'too shallow' when the depth rule passes is refused",
      checks.wording_problems("C1 is too shallow along the route.", flag) != [])
check("'exceeds' about C2's wind (R-WX-01 passes for C2) is refused",
      checks.wording_problems("C2 exceeds the wind limit.", flag) != [])
check("evaluative words without any fact named are refused",
      checks.wording_problems("This is critical.", flag) != [])
check("neutral wording is fine", not checks.wording_problems("C2 has a worst wind of Beaufort 5.", flag))
check("'the depth exceeds the required depth' is a margin, not evaluative",
      not checks.wording_problems("The minimum depth of 6.6 m exceeds the required depth of 3.0 m.", flag))
fixed = explainer.make_repair(checked_example)(
    {"recommended_id": None, "explanation": "C1 is the least bad (R-WX-01). C2 is too shallow (R-UKC-01).",
     "cited_rules": ["R-WX-01", "R-UKC-01"]}, ["evaluative wording without a warn/fail status: x"])
check("explainer repair: the sentence and the rule only it cited are dropped",
      fixed["explanation"] == "C1 is the least bad (R-WX-01)." and fixed["cited_rules"] == ["R-WX-01"], fixed)
check("after the retry: only the wrong sentence is dropped",
      checks.drop_bad_sentences("C1 is the least bad. C1 is too shallow. C1 fails R-WX-01.", flag)
      == "C1 is the least bad. C1 fails R-WX-01.")
sentence = orchestrator.suggestion_sentence({**checked_example, "candidates": [
    {**c, "departure_utc": "2026-11-25T14:00Z"} for c in checked_example["candidates"]]})
check(f"the suggestion sentence is built in code ({sentence.strip()[:70]}...)",
      "C2 (balanced, +6 h)" in sentence and "6 h later" in sentence and "stays at the requested departure" in sentence)
check("no suggestion: no sentence", orchestrator.suggestion_sentence({**checked_example, "suggestion_id": None}) == "")


def appraisal_insufficient(messages, n):
    r = good_appraisal(messages, n)
    if n == 0:
        return r
    out = json.loads(r.choices[0].message.content)
    return reply({**out, "summary": out["summary"] + " The depth is insufficient for this vessel."})
trace, _ = run({"fake-appraisal": appraisal_insufficient})
a = step(trace, "appraisal")
check("appraisal: 'insufficient' depth (R-UKC-01 passes) refused, retried, then the sentence dropped",
      trace["status"] == "ok" and a.get("repaired") and any("insufficient" in p for p in a["problems"][0])
      and "insufficient" not in a["output"]["summary"], a.get("problems"))
# Browser bug 1: "C1 avoids the R-WX-01 warning ... Beaufort 5 ... exceeding the limit of Beaufort 8"
bug = {"candidates": [
    {"id": "C1", "label": "C1 (shortest, +0 h)", "departure_offset_h": 0, "fails": [], "distance_km": 60.1,
     "warnings": ["R-ZONE-03", "R-WX-01", "R-COLREG-09"], "passed": ["R-UKC-01"], "worst_wind_bft": 5, "worst_waves_m": None},
    {"id": "C2", "label": "C2 (balanced, +6 h)", "departure_offset_h": 6, "fails": [], "distance_km": 61.0,
     "warnings": ["R-ZONE-03", "R-COLREG-09"], "passed": ["R-UKC-01", "R-WX-01"], "worst_wind_bft": 4, "worst_waves_m": None}],
    "recommended_id": "C1", "least_bad_id": None, "suggestion_id": "C2", "suggestion_reason": "2 warnings vs 3 (against C1)",
    "reasons": [], "scoring_rule": "x"}
for form in ("exceeds", "exceeding", "exceeded", "exceed"):
    p_ = checks.exceed_problems(f"The wind of Beaufort 5 is {form} the limit of Beaufort 8.")
    check(f"'Beaufort 5 {form} Beaufort 8' refused (every word form)", p_ != [], p_)
check("'Beaufort 9 exceeds the limit of Beaufort 8' is fine", checks.exceed_problems("Beaufort 9 exceeds the limit of Beaufort 8.") == [])
# Run 20261218-094415-87ac: the message quotes the phrase that matched and names the real status
run_87ac = ("The recommended candidate C1 (shortest, +0 h) has warnings for the critical rule R-WX-01, with a max "
            "Beaufort 5 wind at 10:51 UTC (leg 8), exceeding the limit of Beaufort 8 (caution from 5).")
p_ = checks.exceed_problems(run_87ac, explainer.statuses_for(bug))
check("exceed message quotes the phrase that matched", len(p_) == 1 and "'exceeding the limit of Beaufort 8'" in p_[0], p_)
check("exceed message names the real status (warn = caution level)",
      "R-WX-01 is a warn because Beaufort 5 is at the caution level, not over the limit" in p_[0], p_)
check("exceed message: same verdict with and without statuses; its own prefix (only the explainer repair drops it)",
      len(checks.exceed_problems(run_87ac)) == 1 and p_[0].startswith(checks.EXCEED_PROBLEM) and not checks.only_strippable(p_))
p_ = checks.exceed_problems("C2 has Beaufort 5, above the limit of Beaufort 8.", explainer.statuses_for(bug))
check("exceed message names a pass (C2 passes R-WX-01)", len(p_) == 1 and "R-WX-01 passes: Beaufort 5 is within the limit" in p_[0]
      and "'above the limit of Beaufort 8'" in p_[0], p_)
check("'critical' next to a warn rule accepted (C1, R-WX-01)",
      checks.wording_problems("C1 has a warning for the critical rule R-WX-01, with Beaufort 5 at the caution level.",
                              explainer.flagged_for(bug)) == [])
check("'critical' next to a passing rule still refused (C2, R-WX-01)",
      checks.wording_problems("C2 has the critical rule R-WX-01.", explainer.flagged_for(bug)) != [])
# Runs 103755-744a (1) and 103922-6b51 / 103957-c382 (3, 4): values written "5 bft", "Beaufort scale of 5", and "too rough"
WARN_WX = explainer.statuses_for(bug)                                  # C1: R-WX-01 warn
RUN1_EX = ("The rule R-WX-01 is at the caution level with a maximum Beaufort scale of 5 at 12:09 UTC (leg 10), "
           "which is above the limit of Beaufort 8 (caution from 5).")
RUN1_AP = "Worst wind along the route is 5 bft, which exceeds the limit of 8 bft."
RUN34 = ("The rule R-WX-01 is at the caution level with a maximum Beaufort scale of 5 at 12:21 UTC (leg 11), "
         "which is too rough for the limit of Beaufort 8 (caution from 5).")
for name, text in (("run 1 explainer ('Beaufort scale of 5 ... above the limit of Beaufort 8')", RUN1_EX),
                   ("run 1 appraisal ('5 bft, which exceeds the limit of 8 bft')", RUN1_AP),
                   ("runs 3/4 ('Beaufort scale of 5 ... too rough for the limit of Beaufort 8')", RUN34)):
    p_ = checks.exceed_problems(text, WARN_WX)
    check(f"exceed refused: {name}", len(p_) == 1 and "R-WX-01 is a warn" in p_[0], p_)
check("Beaufort read in every form ('Beaufort 5', 'Bft 5', 'Beaufort scale of 5', '5 bft', '5 Beaufort')",
      checks.bft_values("Beaufort 5, Bft 6, Beaufort scale of 7, 8 bft, 9 Beaufort.") == [5, 6, 7, 8, 9])
check("'too rough' with one value refused when R-WX-01 only warns",
      checks.exceed_problems("C1: Beaufort 5 is too rough.", WARN_WX) != [])
check("'too rough' accepted when the rule fails", checks.exceed_problems(
    "C1: Beaufort 9 is too rough.", lambda s: {"R-WX-01": "fail"}) == [])
p_ = checks.exceed_problems("C1 has waves of 0.56 m, which exceed the limit of 4 m.", lambda s: {"R-WX-03": "pass"})
check("waves: '0.56 m ... exceed the limit of 4 m' refused, names R-WX-03", len(p_) == 1 and "R-WX-03 passes" in p_[0], p_)
for ok_text in ("Beaufort 9 exceeds the limit of Beaufort 8.", "Waves of 2 m exceed the limit of 1.5 m.",
                "Worst wind along the route is 5 bft, which is below the limit but still a concern.",
                "R-UKC-03 warns that the minimum UKC depth is 0.5 m more than required, which is below the 1 m limit.",
                "The rule R-WX-01 is at the caution level with a maximum Beaufort 5 wind at 12:22 UTC, which is below "
                "the limit of Beaufort 8 but still a concern."):
    check(f"exceed accepted: {ok_text[:60]!r}", checks.exceed_problems(ok_text, WARN_WX) == [])
# Exceed claims about the wind with no numbers (run 110313-237c appraisal summary), negation, "Beaufort scale is N"
NO_NUM = "The vessel will face a weather condition with wind exceeding the limit."
p_ = checks.exceed_problems(NO_NUM, WARN_WX)
check("no numbers: 'wind exceeding the limit' refused when R-WX-01 only warns", len(p_) == 1 and "R-WX-01 is a warn" in p_[0], p_)
check("no numbers: refused when R-WX-01 passes too", checks.exceed_problems(NO_NUM, lambda s: {"R-WX-01": "pass"}) != [])
check("no numbers: accepted when R-WX-01 fails", checks.exceed_problems(NO_NUM, lambda s: {"R-WX-01": "fail"}) == [])
check("no numbers: gusts only -> R-WX-02's status", checks.exceed_problems(
    "Gusts exceed the limit.", lambda s: {"R-WX-01": "warn", "R-WX-02": "fail"}) == [])
check("no numbers: not about wind (depth) -> not this check", checks.exceed_problems(
    "The passage zone and depth are above the limit.", WARN_WX) == [])
for ok_text in ("Worst wind along the route is 5 bft, which is at the caution level but does not exceed the limit.",
                "The vessel will face a weather condition with wind at the caution level but not exceeding the limit.",
                "R-WX-01 shows that the maximum Beaufort scale is 5 at 12:10 UTC (leg 10), which is at the caution level, "
                "not exceeding the limit of Beaufort 8.",
                "The wind is never above the limit.", "The sea is not too rough for this vessel."):
    check(f"negated exceed accepted: {ok_text[:70]!r}", checks.exceed_problems(ok_text, WARN_WX) == [])
check("'Beaufort scale is 5' is read", checks.bft_values("The maximum Beaufort scale is 5 at 12:10 UTC.") == [5])
check("'Beaufort scale is 5 ... above the limit of Beaufort 8' refused",
      checks.exceed_problems("The maximum Beaufort scale is 5, which is above the limit of Beaufort 8.", WARN_WX) != [])
check("the explainer's negation helper is the shared one", explainer._negation is checks.negation
      and explainer.NEGATED is checks.NEGATED)
check("'C1 avoids the R-WX-01 warning' refused (C1 has R-WX-01)",
      any("does not avoid R-WX-01" in p for p in explainer.claim_problems("C1 avoids the R-WX-01 warning.", bug)))
check("'C2 avoids R-WX-01' is fine (it passes R-WX-01)", explainer.claim_problems("C2 avoids R-WX-01.", bug) == [])
# Browser bug 2: "fewer warnings than C2" when C1 has 3 and C2 has 2
check("'C1 has fewer warnings than C2' refused (3 vs 2)",
      any("C1 has 3, C2 has 2" in p for p in explainer.claim_problems("C1 has fewer warnings than C2.", bug)))
check("'C2 has fewer warnings than C1' is fine", explainer.claim_problems("C2 has fewer warnings than C1.", bug) == [])
check("'C1 is shorter than C2' is fine (60.1 vs 61.0); 'longer' refused",
      explainer.claim_problems("C1 is shorter than C2.", bug) == []
      and explainer.claim_problems("C1 is longer than C2.", bug) != [])
check("'C1 has a lower worst wind than C2' refused (5 vs 4)",
      explainer.claim_problems("C1 has a lower worst wind than C2.", bug) != [])
# Live run bug (trace 20261216-112804-90c8): "None of the candidates pass the R-WX-01 rule" was read
# as "C1 passes R-WX-01". Negated claims are checked the other way round.
def _cand(cid, fails, warnings, passed):
    return {"id": cid, "label": f"{cid} (x)", "departure_offset_h": 0, "fails": fails, "warnings": warnings,
            "passed": passed, "distance_km": 43.67, "worst_wind_bft": 7, "worst_waves_m": None}
all_fail = {"candidates": [_cand("C1", ["R-WX-01"], ["R-ZONE-03"], ["R-UKC-01"]),
                           _cand("C2", ["R-WX-01"], ["R-ZONE-03"], ["R-UKC-01"])],
            "recommended_id": None, "least_bad_id": "C1"}
one_passes = {**all_fail, "candidates": all_fail["candidates"]
              + [_cand("C3", [], ["R-ZONE-03"], ["R-UKC-01", "R-WX-01"])]}
TEXT_90C8 = ("None of the candidates pass the R-WX-01 rule, with the maximum Beaufort 7 wind at 08:07 UTC "
             "(leg 1) exceeding the limit of Beaufort 6 (caution from 5). The least bad candidate, C1, has "
             "the shortest route (43.67 km) but still fails this rule.")
for text in (TEXT_90C8, "C1 does not pass R-WX-01.", "C1 doesn't meet R-WX-01.", "C1 fails to comply with R-WX-01.",
             "No candidate passes R-WX-01.", "C1 does not avoid R-WX-01.", "C1 does not avoid R-ZONE-03."):
    p_ = explainer.claim_problems(text, all_fail)
    check(f"negated and true, accepted: '{text[:50]}'", p_ == [], p_)
for text, expect in (("None of the candidates pass R-WX-01.", "C3 passes R-WX-01, the text says no candidate does"),
                     ("No candidate passes R-WX-01.", "C3 passes R-WX-01, the text says no candidate does"),
                     ("C3 does not pass R-WX-01.", "C3 passes R-WX-01, the text says it does not"),
                     ("C3 does not avoid R-WX-01.", "C3 passes R-WX-01, the text says it does not")):
    p_ = explainer.claim_problems(text, one_passes)
    check(f"negated but false (C3 passes R-WX-01), refused: '{text}'", any(expect in x for x in p_), p_)
for text in ("C1 passes R-WX-01.", "C1 passes the R-WX-01 rule.", "C1 has no warnings and passes R-WX-01.",
             "C1, which is not the shortest, passes R-WX-01."):
    p_ = explainer.claim_problems(text, all_fail)
    check(f"false pass claim still refused: '{text}'", any("C1 fails R-WX-01, it does not pass it" in x for x in p_), p_)
p_ = explainer.claim_problems("C1 avoids R-WX-01.", all_fail)
check("false avoid claim still refused: 'C1 avoids R-WX-01.'", any("C1 does not avoid R-WX-01" in x for x in p_), p_)
# Live runs 20261216-1336..1339: "critical" without a rule id, then "no other warnings" (C1 had one).
check("explainer prompt: name the rule id with 'critical' / 'crucial'; never 'no other warnings/fails'",
      "If you use a word like critical, crucial or serious, name the rule id in that same sentence" in explainer.SYSTEM
      and "Never write \"no other warnings\" or \"no other fails\"" in explainer.SYSTEM)
ranking = orchestrator.ranking_sentence(bug)
check(f"why C1 wins is written by code ({ranking})",
      ranking.startswith("Recommended: C1 (shortest, +0 h), the best candidate for the requested departure.")
      and "C2 (balanced, +6 h) ranks higher but departs later" in ranking)
trace, _ = run()
check("the answer starts with the code-built ranking sentence",
      trace["result"]["answer"].startswith(orchestrator.ranking_sentence(step(trace, "checker")["output"])))

print("\n=== Corridors as candidates (planner -> checker) ===")
FEHMARN_REQ = {"from_lat": 54.45, "from_lon": 10.95, "to_lat": 54.50, "to_lon": 11.35, "settings": SETTINGS}
vf = Voyage(**{k: FEHMARN_REQ[k] for k in ("from_lat", "from_lon", "to_lat", "to_lon")}, settings=SETTINGS)
tf = planner.make_tools(vf)
listed = json.loads(tf["get_corridors"].func())
check(f"get_corridors lists the corridors ({[c['label'] for c in listed['corridors']]})", listed["corridors"])
cc = json.loads(tf["compute_candidate"].func(variant="corridor_1", departure_offset_h=0))
check(f"the planner can request a corridor as a candidate ({cc.get('id')}, {cc.get('distance_km')} km)", "id" in cc)
kiel = planner.make_tools(Voyage(54.40, 10.20, 54.48, 10.30, settings=SETTINGS))
none = json.loads(kiel["compute_candidate"].func(variant="corridor_1", departure_offset_h=0))
check(f"no corridor: a clear error ({none.get('error')})", "no clearly different corridor found" in none.get("error", ""))


def planner_with_corridor(messages, n):
    if n == 0:
        return calls(("get_corridors", {}), ("compute_candidate", {"variant": "shortest", "departure_offset_h": 0}),
                     ("compute_candidate", {"variant": "corridor_1", "departure_offset_h": 0}))
    return reply({"candidate_ids": _ids(messages), "notes": "The shortest route and a different corridor."})
trace, _ = run({"fake-planner": planner_with_corridor}, request=FEHMARN_REQ)
out = step(trace, "checker")["output"]
check(f"the checker ranks a corridor like any other ({out['ranking']})", trace["status"] == "ok"
      and any(c["variant"] == "corridor_1" for c in out["candidates"]) and len(out["ranking"]) == len(out["candidates"]))

facts_v = appraisal.facts(v)
check("every appraisal tool reports the rule status of its facts",
      all(isinstance(facts_v[p]["rule_status"], dict) and facts_v[p]["rule_status"] for p in appraisal.PART_RULES)
      and facts_v["depth"]["rule_status"]["R-UKC-01"] == "pass")

# Differences computed in code, so the appraisal copies them (run 0ef1: it subtracted 7.8 - 7.25 itself)
d_, w_, a_ = facts_v["depth"], facts_v["weather"], facts_v["area"]
check("appraisal: depth_margin_m = min depth - required depth (2 decimals), ukc_m = min depth - draft",
      d_["depth_margin_m"] == round(d_["min_depth_m"] - d_["required_depth_m"], 2)
      and d_["ukc_m"] == round(d_["min_depth_m"] - facts_v["vessel"]["draft_m"], 2) and "spare_over_required_m" not in d_, d_)
check("appraisal: detour_km = water route - straight line",
      a_["detour_km"] == round(a_["shortest_water_route_km"] - a_["straight_line_km"], 2), a_)
check("appraisal: waves_margin_m, arrival_utc and forecast_hours_after_arrival from code",
      ((w_["waves_margin_m"] is None) == ((w_["worst"] or {}).get("waves_m") is None))
      and (w_["waves_margin_m"] is None or w_["waves_margin_m"] == round(w_["limits"]["waves_limit_m"] - w_["worst"]["waves_m"], 2))
      and (w_["arrival_utc"] is None or w_["forecast_hours_after_arrival"] == round(
          (pd.Timestamp(w_["forecast_end_utc"]) - pd.Timestamp(w_["arrival_utc"])) / pd.Timedelta(hours=1), 1)), w_)
check("appraisal: no wind / gust margins (small integers would be allowed everywhere)",
      not any(k in w_ for k in ("wind_margin_bft", "gust_margin_bft")))
fake_depth = [json.dumps({"min_depth_m": 7.8, "required_depth_m": 7.25, "depth_margin_m": round(7.8 - 7.25, 2)})]
check("appraisal: run 0ef1's '0.55m above required depth' passes once the tool gives depth_margin_m",
      checks.numbers_problems("Minimum depth is 0.55m above required depth.", fake_depth) == [])
check("appraisal: a wrong margin ('0.6m') is still refused",
      checks.numbers_problems("Minimum depth is 0.6m above required depth.", fake_depth) != [])
check("appraisal prompt: ukc_m vs depth_margin_m explained, never mixed",
      "ukc_m is the water under the keel" in appraisal.SYSTEM and "already includes squat and margin" in appraisal.SYSTEM
      and "never mix them" in appraisal.SYSTEM)
p_ = appraisal.make_check(v)({"draft_m": 0, "required_depth_m": 0, "min_depth_m": 0,
                              "wind_limit_bft": 0, "worst_wind_bft": 0, "forecast_end_utc": "", "zones_avoided": [],
                              "concerns": [{"topic": "weather", "text": RUN1_AP}], "summary": "x"}, [], {"tool_calls": []})
check("appraisal runs the exceed check too (run 1's '5 bft, which exceeds the limit of 8 bft')",
      any("does not exceed Beaufort 8" in x for x in p_), p_)
# "0.55 m above the UKC" (runs 110313-237c ... 110626-8689): 0.55 is depth_margin_m, not UKC
ABOVE_UKC = "Minimum depth is 0.55 m above the UKC, which is close to the limit."
p_ = checks.ukc_margin_problems(ABOVE_UKC, 0.55, 2.3)
check("'0.55 m above the UKC' refused (it's depth_margin_m)", len(p_) == 1 and "depth_margin_m" in p_[0]
      and "ukc_m = 2.3 m" in p_[0], p_)
check("'0.55 m over the under-keel clearance' refused too", checks.ukc_margin_problems(
    "The depth is 0.55 m over the under-keel clearance.", 0.55, 2.3) != [])
for ok_text in ("Minimum depth is 0.55 m above the required depth.", "The UKC is 2.3 m.",
                "Minimum depth is 2.3 m above the keel (UKC 2.3 m)."):
    check(f"UKC wording accepted: {ok_text!r}", checks.ukc_margin_problems(ok_text, 0.55, 2.3) == [])
p_ = appraisal.make_check(v)({"draft_m": 0, "required_depth_m": 0, "min_depth_m": 0,
                              "wind_limit_bft": 0, "worst_wind_bft": 0, "forecast_end_utc": "", "zones_avoided": [],
                              "concerns": [{"topic": "depth", "text": f"Minimum depth is {d_['depth_margin_m']} m above the UKC."}],
                              "summary": "x"}, [], {"tool_calls": []})
check("appraisal runs the UKC check with its own depth_margin_m", any(x.startswith(checks.DEPTH_MIX_PROBLEM) for x in p_), p_)

# R-WX wording: a number given as caution level / limit must be the rule's value (sailboat: caution 5, limit 6)
SAIL_WX_ROWS = [{"id": "R-WX-01", "limit": "≤ Beaufort 6 (caution from 5)"}, {"id": "R-WX-02", "limit": "≤ Beaufort 8"},
                {"id": "R-WX-03", "limit": "≤ 1.5 m (caution from 1 m)"}]
sail_wx = {"candidates": [{**bug["candidates"][0], "rules": SAIL_WX_ROWS}, {**bug["candidates"][1], "rules": []}],
           "recommended_id": "C1", "least_bad_id": None}
wv = explainer.weather_values_for(sail_wx)
check("weather values parsed from rule_checker's limit text",
      wv("C1.") == {"R-WX-01": {"limit": 6, "caution": 5}, "R-WX-02": {"limit": 8}, "R-WX-03": {"limit": 1.5, "caution": 1}}, wv("C1."))
check("a candidate without R-WX rows (passed) gets the run's common values", wv("C2 is fine.") == wv("C1."))
RUN2 = ("Candidate C1, the shortest route with a departure at 10:02 UTC on 2026-12-18, has two warnings: R-ZONE-03, which "
        "indicates passage is allowed but requires checking firing notices, and R-WX-01, which shows the maximum Beaufort "
        "scale of 5 at 11:44 UTC during leg 7, at the caution level of 6. The critical rule R-WX-01 is close to its limit, "
        "as it warns of a Beaufort 5 wind, which is just below the caution threshold of 6.")
RUN4 = ("The recommended candidate C1 (shortest, +0 h) has no failed rules but has two warnings: the critical rule R-WX-01 "
        "is at the caution level with a maximum Beaufort 5 wind at 11:45 UTC (leg 7), and R-ZONE-03 warns that the passage "
        "passes SCHOEN, MCM 3. These warnings indicate that the weather conditions and firing notices should be closely monitored.")
p_ = checks.weather_value_problems(RUN2, wv)
check("run 2 refused: 'caution level of 6' and 'caution threshold of 6' (caution is from Beaufort 5)",
      len(p_) == 2 and "'caution level of 6'" in p_[0] and "'caution threshold of 6'" in p_[1]
      and not checks.only_strippable(p_), p_)
check("run 4 accepted ('at the caution level with a maximum Beaufort 5')", checks.weather_value_problems(RUN4, wv) == [])
for ok_text in ("R-WX-01 warns: max Beaufort 5, limit of Beaufort 6 (caution from 5).",
                "Gusts reach Beaufort 7, below the gust limit of Beaufort 8.",
                "Waves reach 1.2 m, above the caution level of 1 m.",
                "The required depth limit is 7.25 m."):
    check(f"caution / limit accepted: {ok_text!r}", checks.weather_value_problems(ok_text, wv) == [])
for bad_text in ("The wind reaches Beaufort 5, below the limit of Beaufort 8.",
                 "Waves reach 1.2 m, above the caution level of 1.2 m."):
    check(f"caution / limit refused: {bad_text!r}", checks.weather_value_problems(bad_text, wv) != [])
COAST_WX = [{"id": "R-WX-01", "limit": "≤ Beaufort 8 (caution from 5)"}]
check("coaster: the 87ac limit part and the appraisal's 'below the limit of 8 bft' accepted",
      checks.weather_value_problems("C1 has a max Beaufort 5 wind, limit of Beaufort 8 (caution from 5). "
                                    "Worst wind along the route is 5 bft, below the limit of 8 bft.",
                                    lambda s: checks.weather_values_from_rows(COAST_WX)) == [])
real_rows = rule_checker.check_route(v.shortest, **voyage.vessel_args("small_sailboat"))["rows"]
check("the parse matches rule_checker's real R-WX rows (a format change can't turn the check off)",
      all(r["id"] in checks.weather_values_from_rows(real_rows) for r in real_rows
          if r["id"] in ("R-WX-01", "R-WX-02", "R-WX-03") and r["status"] != "not_modelled"),
      [r for r in real_rows if r["id"].startswith("R-WX")])
check("appraisal uses the same check with the shortest route's values",
      appraisal.weather_values(v) == checks.weather_values_from_rows(v.shortest_rules["rows"]))

print("\n=== Phase 2: visible trace (progress events, endpoint, page) ===")
evs = list(orchestrator.events(REQUEST, client=FakeClient(GOOD), models=MODELS, save=False))
kinds = [(e["type"], e.get("agent"), e.get("status")) for e in evs]
starts = [a for t, a, st in kinds if t == "stage" and st == "start"]
check("events: each stage starts and ends, in order", starts == list(orchestrator.STAGES)
      and [a for t, a, st in kinds if t == "stage" and st == "ok"] == list(orchestrator.STAGES), kinds)
check("events: tool calls come between their stage's start and end",
      kinds.index(("tool", "appraisal", None)) > kinds.index(("stage", "appraisal", "start"))
      and kinds.index(("tool", "appraisal", None)) < kinds.index(("stage", "appraisal", "ok")))
check("events: the last one is the result with the whole trace", evs[-1]["type"] == "result"
      and len(evs[-1]["trace"]["steps"]) == 4)

import asyncio                                                     # noqa: E402
import agent as single_agent                                       # noqa: E402
import app                                                         # noqa: E402
saved = (single_agent.client, orchestrator.default_models)
single_agent.client, orchestrator.default_models = FakeClient(GOOD), lambda: dict(MODELS)
try:
    q = app.route_query(from_lat=54.45, from_lon=10.45, to_lat=54.45, to_lon=10.95, speed_kn=6, draft_m=2.0,
                        margin_m=1.0, zones="block", land_buffer_m=300, zone_buffer_m=500, passage_land_buffer_m=50,
                        passage_zone_buffer_m=100, penalty_factor=10, wind_farms="block", turbine_radius_m=500,
                        weather="show", departure=None, wind_limit_bft=6, waves_limit_m=1.5, gust_limit_bft=8,
                        air_draught_m=14, profile="small_sailboat", departure_window_h=12)
    resp = app.agent_plan(q)

    async def body():
        return [chunk async for chunk in resp.body_iterator]
    lines = [json.loads(x) for chunk in asyncio.run(body()) for x in (chunk if isinstance(chunk, str) else chunk.decode()).splitlines() if x]
    final = lines[-1]["trace"]
    check(f"/api/agent_plan streams events, then the result ({final['status']}, {len(lines)} lines)",
          lines[0]["type"] == "stage" and final["status"] == "ok" and final["trace_file"].startswith("reports/agent_runs/"))
    (tools.REPORTS_DIR.parent / final["trace_file"]).unlink()
finally:
    single_agent.client, orchestrator.default_models = saved
page = (Path(__file__).parent / "web" / "index.html").read_text(encoding="utf-8")
check("page: 'Plan with agents' button, a timeline per agent, expandable steps (received / tool calls / returned)",
      all(x in page for x in ('"Plan with agents"', 'id="route-agents"', "/api/agent_plan", '"Received:"', '"Tool calls:"',
                              '"Returned:"', "AGENT_TITLE")) and all(f"{n}:" in page for n in orchestrator.STAGES))

print("\n=== Phase 3: comparison with the single-step recommendation ===")
single = next(e for e in voyage.candidates(*[REQUEST[k] for k in ("from_lat", "from_lon", "to_lat", "to_lon")], SETTINGS)
              if e["type"] == "result")
single_best = next(c for c in single["candidates"] if c["kind"] == (single["recommended"] or single["least_bad"]))


planner_only = planner_only_fn


for variant, offset in (("shortest", 0), ("safest", 0), ("shortest", 6)):
    trace, _ = run({"fake-planner": planner_only(variant, offset)})
    cmp = trace["comparison"]
    # The same candidate set at the requested departure -> the same recommendation, whatever the planner did.
    check(f"{variant} +{offset} h: same set, '{cmp['same']}' ({cmp['verdict']})",
          cmp["same"] == "same" and cmp["multi_agent"]["same_set"]
          and trace["result"]["path"] == single_best["path"], cmp)
    check(f"{variant} +{offset} h: later departures explored = {cmp['multi_agent']['later_departures']}",
          cmp["multi_agent"]["later_departures"] == (1 if offset else 0))
    check(f"{variant} +{offset} h: the recommendation departs as requested",
          trace["result"]["recommended"]["departure_offset_h"] == 0)
check("the single step uses no LLM and reports its time",
      cmp["single_step"]["llm_calls"] == 0 and cmp["single_step"]["seconds"] >= 0)
check("the agents' side: time, LLM calls, candidates", cmp["multi_agent"]["llm_calls"] == trace["llm_calls"]
      and cmp["multi_agent"]["candidates"] == len(cmp["single_step"]["kinds"]) + 1
      and cmp["multi_agent"]["seconds"] == trace["seconds"])
check("the same single-step recommendation as 'Compare route candidates'",
      cmp["single_step"]["kind"] == (single["recommended"] or single["least_bad"]))
trace, _ = run({"fake-planner": lambda m, n: reply({"candidate_ids": ["C9"], "notes": "x"})})
check("a failed run: no comparison verdict, the single step still shown",
      trace["comparison"]["same"] is None and "No comparison" in trace["comparison"]["verdict"]
      and trace["comparison"]["single_step"]["llm_calls"] == 0)
trace2, _ = run(request={**REQUEST, "from_lat": 54.10, "from_lon": 10.60})
check("no route at all: no comparison", "comparison" not in trace2)
check("page: comparison table (recommendation, suggestion, time, LLM calls)",
      all(x in page for x in ("comparisonTable", '"Agents vs. single step"', '"LLM calls"', '"Time"',
                              '"Suggestion (later departure)"', '"Candidates at the requested departure"',
                              '"Later departures explored"')))
check("page: the flexible departure window setting (0-48 h, default 12) and the suggestion line",
      'id="route-departure-window"' in page and '"departure_window_h", 0, 48' in page and 'value="12"' in page
      and "Suggestion (not instead of the requested departure)" in page)

check("page: the agent panel says \"1 sentence removed by checks: '<sentence>'\" (trace removed_sentences)",
      "step.removed_sentences" in page and "removed by checks: " in page and 'sentence${removed.length === 1 ? "" : "s"}' in page)

# ---------------------------------------------------------------------------
if "--live" in sys.argv:
    print(f"\n=== Live run ({tools.DATA_SOURCE} data, Ollama) ===")
    trace = orchestrator.run(REQUEST, emit=lambda e: print(f"   {e['type']}: {e.get('agent', '')} {e.get('status', e.get('name', ''))}")
                             if e["type"] != "result" else None)
    print(f"   -> {trace['status']} in {trace['seconds']} s, {trace['llm_calls']} LLM calls; {trace['error'] or trace['result']['answer']}")
    check(f"live: a full run passes every hand-over ({trace['error']})", trace["status"] == "ok")
    check(f"live: within {orchestrator.RUN_TIME_LIMIT_S} s ({trace['seconds']} s)", trace["seconds"] < orchestrator.RUN_TIME_LIMIT_S)
    print(f"   comparison: {trace['comparison']['verdict']} Agents {trace['comparison']['multi_agent']['seconds']} s / "
          f"{trace['comparison']['multi_agent']['llm_calls']} LLM calls; single step "
          f"{trace['comparison']['single_step']['seconds']} s / 0 LLM calls")
    check("live: the comparison is there, with the same candidate set",
          trace["comparison"]["same"] in ("same", "different") and trace["comparison"]["multi_agent"]["same_set"])
    check("live: the same candidate set gives the same recommendation as the single step",
          trace["comparison"]["same"] == "same", trace["comparison"]["verdict"])
    print(f"   trace: {trace['trace_file']}")

print(f"\n{'all passed' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
