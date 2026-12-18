"""Appraisal agent (LLM): APEM stage 1, "gather all the facts for the voyage".

Its tools (read-only, all computed in code from the shortest route with the request's settings):
  get_vessel_profile      draft, required depth, limits of the vessel
  get_route_area          start, destination, distances, narrow passages
  get_weather_along_route forecast at each leg's passing time: worst leg, rough legs, forecast end
  get_zones_near_route    restricted zones / wind farms avoided or crossed, nearest zone
  get_depth_situation     minimum depth, under-keel clearance, where
The hand-over (schemas.APPRAISAL): the key facts copied from the tools, plus 1-6 concerns and a
summary in the LLM's own words. Code checks it: every tool called, every copied fact equal to
the tool's value, every number in the texts from a tool result, no safety claims.
"""
import pandas as pd

import rule_checker
import tools
from agents import checks, schemas
from agents.context import Voyage
from agents.llm_agent import LLMAgent, Tool

NAME = "appraisal"

SYSTEM = """You are the APPRAISAL agent of a voyage-planning team (APEM: appraisal, planning,
execution, monitoring). Your job: gather the facts for one voyage with your tools, then hand
them over to the planner agent.

1. Call ALL five tools: get_vessel_profile, get_route_area, get_weather_along_route,
   get_zones_near_route, get_depth_situation (you may call several at once).
2. Then reply with ONLY one JSON object, no other text:
{"draft_m": <number from get_vessel_profile>,
 "required_depth_m": <number from get_vessel_profile>,
 "min_depth_m": <number from get_depth_situation>,
 "worst_wind_bft": <worst.wind_bft from get_weather_along_route, or null if there is no weather>,
 "wind_limit_bft": <number from get_vessel_profile>,
 "forecast_end_utc": "<forecast_end_utc from get_weather_along_route>",
 "zones_avoided": [<the names in zones_avoided from get_zones_near_route>],
 "concerns": [{"topic": "weather|depth|zones|forecast|bridges|other", "text": "<one short sentence>"}],
 "summary": "<two or three sentences for the planner>"}
Rules: copy every value exactly from the tools. Never compute or estimate a number. Use only
numbers that appear in tool results. 1 to 6 concerns, most important first. Base every concern
on a tool value and don't guess: wind_above_limit_somewhere, forecast_covers_whole_trip,
enough_depth_everywhere, rough_legs, zones_avoided / nearest_zone. Every tool also gives
rule_status: pass / warn / fail for each rule behind its facts. Use evaluative words
(insufficient, exceeds, too rough, too shallow, above the limit, critical ...) ONLY for a fact
whose rule status is warn or fail; otherwise state the value neutrally. Differences are already
computed (depth_margin_m, ukc_m, waves_margin_m, detour_km, forecast_hours_after_arrival): copy
them, never subtract. ukc_m is the water under the keel (minimum depth minus draft);
depth_margin_m is the spare over the required depth, which already includes squat and margin:
never mix them (not "above the UKC"). Never write "safe",
"ensure" or "guarantee": state the facts."""


# The rules behind each tool's facts: every tool returns their status (pass / warn / fail /
# not_modelled, from the shortest route's rule check), so the LLM never has to judge a value.
PART_RULES = {"vessel": ("R-AIR-01", "R-UKC-02"), "area": ("R-COLREG-09", "R-AREA-01", "R-CONT-01"),
              "weather": ("R-WX-01", "R-WX-02", "R-WX-03", "R-WX-04"),
              "zones": ("R-ZONE-01", "R-ZONE-02", "R-ZONE-03", "R-WIND-01", "R-BUF-01", "R-BUF-02"),
              "depth": ("R-UKC-01", "R-UKC-02", "R-UKC-03")}


def statuses(v: Voyage) -> dict[str, str]:
    return {r["id"]: r["status"] for r in v.shortest_rules["rows"]}


def flagged(v: Voyage) -> set[str]:
    """The rules with status warn / fail on the shortest route."""
    return {rid for rid, status in statuses(v).items() if status in ("warn", "fail")}


def weather_values(v: Voyage) -> dict:
    """{rule id: {"limit", "caution"}} of the shortest route's R-WX rules (rule_checker's rows)."""
    return checks.weather_values_from_rows(v.shortest_rules["rows"])


def facts(v: Voyage) -> dict:
    """Everything the appraisal tools return, computed in code (one shortest route)."""
    r = v.shortest
    s = r["settings"]
    w = r.get("weather") or {}
    e = v.explanation["summary"]
    worst = w.get("worst")
    profile = v.profile()
    start, end = v.forecast_window
    gust_limit = v.settings.get("gust_limit_bft", rule_checker.DEFAULT_GUST_LIMIT_BFT)
    limits = w.get("limits") or {}
    # arrival to the minute, as shown (arrival_utc), so forecast_hours_after_arrival agrees with it
    arrival = ((pd.Timestamp(w["departure_utc"]) + pd.Timedelta(hours=r["eta_hours"])).floor("min")
               if w.get("departure_utc") else None)
    depth_step = next((row for row in v.explanation["detour"] if row["step"].startswith("+ depth")), None)
    out = {
        "vessel": {"profile": profile["label"] if profile else "custom settings (no profile)",
                   "draft_m": s["draft_m"], "margin_m": s["margin_m"], "squat_m": s.get("squat_m", 0.0),
                   "required_depth_m": r["required_depth_m"],
                   "air_draught_m": v.settings.get("air_draught_m", rule_checker.DEFAULT_AIR_DRAUGHT_M),
                   "speed_kn": r["speed_kn"],
                   "wind_limit_bft": (w.get("limits") or {}).get("wind_limit_bft", v.settings.get("wind_limit_bft", 6)),
                   "waves_limit_m": (w.get("limits") or {}).get("waves_limit_m", v.settings.get("waves_limit_m", 1.5)),
                   "gust_limit_bft": gust_limit},
        "area": {"start": r["start"]["name"], "destination": r["end"]["name"],
                 "straight_line_km": e["straight_line_km"], "shortest_water_route_km": r["distance_km"],
                 "detour_km": round(r["distance_km"] - e["straight_line_km"], 2),     # water route - straight line
                 "eta_text": r["eta_text"], "via": r.get("via", []), "narrow_passages_used": r.get("passages_used", []),
                 "detour_side": (e.get("detour_side") or {}).get("side")},
        "weather": {"departure_utc": w.get("departure_utc"), "forecast_start_utc": start, "forecast_end_utc": end,
                    "legs": len(w.get("legs") or []), "worst": None if not worst else
                    {k: worst[k] for k in ("leg", "time_utc", "wind_bft", "gust_bft", "waves_m", "status")},
                    "rough_legs": w.get("rough_count", 0), "no_forecast_legs": len(w.get("no_forecast_legs") or []),
                    "limits": w.get("limits"),
                    # Differences computed in code, so the LLM copies them instead of subtracting:
                    "waves_margin_m": (round(limits["waves_limit_m"] - worst["waves_m"], 2)
                                       if worst and worst.get("waves_m") is not None and "waves_limit_m" in limits else None),
                    "arrival_utc": arrival.strftime("%Y-%m-%dT%H:%MZ") if arrival is not None else None,
                    "forecast_hours_after_arrival": (round((pd.Timestamp(end) - arrival) / pd.Timedelta(hours=1), 1)
                                                     if arrival is not None else None),
                    "source": w.get("source"), "note": w.get("note") or r.get("weather_error"),
                    # Yes/no facts computed in code, so the LLM never has to infer them:
                    "forecast_covers_whole_trip": bool(w.get("legs")) and not w.get("no_forecast_legs"),
                    "wind_above_limit_somewhere": bool(worst) and worst["wind_bft"] > (w.get("limits") or {}).get("wind_limit_bft", 99)},
        "zones": {"zones_avoided": e.get("zones_avoided", []), "zones_crossed": e.get("zones_crossed", []),
                  "wind_farms_avoided": e.get("wind_farms_avoided", []), "wind_farms_crossed": e.get("wind_farms_crossed", []),
                  "exercise_areas_crossed": e.get("exercise_areas_crossed", []),
                  "nearest_zone": e.get("nearest_zone"), "nearest_zone_km": e.get("min_zone_distance_km")},
        "depth": {"min_depth_m": r["min_depth_m"], "required_depth_m": r["required_depth_m"],
                  "ukc_m": round(r["min_depth_m"] - s["draft_m"], 2),                       # min depth - draft
                  "depth_margin_m": round(r["min_depth_m"] - r["required_depth_m"], 2),     # min depth - required depth
                  "min_depth_at": r.get("min_depth_at"),
                  "depth_rule_extra_km": depth_step["extra_km"] if depth_step else None,
                  "enough_depth_everywhere": r["min_depth_m"] >= r["required_depth_m"]},
    }
    status = statuses(v)
    for part, ids in PART_RULES.items():
        out[part]["rule_status"] = {rid: status.get(rid) for rid in ids}
    return out


TOOL_NAMES = {"vessel": "get_vessel_profile", "area": "get_route_area", "weather": "get_weather_along_route",
              "zones": "get_zones_near_route", "depth": "get_depth_situation"}
DESCRIPTIONS = {
    "vessel": "The vessel: profile, draft, required depth (draft + squat + margin), air draught, speed and the "
              "wind / waves / gust limits.",
    "area": "The route area: start and destination names, straight-line and shortest water-route distance, "
            "detour_km (water route minus straight line), ETA, narrow passages used.",
    "weather": "Weather along the shortest route at each leg's passing time: departure, forecast start and end, "
               "the worst leg (time, Beaufort, gusts, waves), rough legs, legs without forecast, waves_margin_m (waves "
               "limit minus worst waves), arrival_utc and forecast_hours_after_arrival.",
    "zones": "Restricted zones and wind farms the route avoids or crosses, and the nearest zone.",
    "depth": "Depth along the route: minimum depth, required depth, ukc_m (minimum depth minus draft), "
             "depth_margin_m (minimum depth minus required depth), where.",
}


def make_tools(v: Voyage) -> dict[str, Tool]:
    def tool(part):
        def read(**_ignored):
            return facts(v)[part]
        read.__name__ = TOOL_NAMES[part]
        return Tool(tools._as_json(read), tools._spec(TOOL_NAMES[part], DESCRIPTIONS[part]))
    return {TOOL_NAMES[p]: tool(p) for p in TOOL_NAMES}


def _same_time(a, b) -> bool:
    try:
        return pd.Timestamp(a) == pd.Timestamp(b)
    except (ValueError, TypeError):
        return False


def make_check(v: Voyage):
    def check(out: dict, results: list[str], trace: dict) -> list[str]:
        f = facts(v)
        problems = []
        called = {c["name"] for c in trace["tool_calls"]}
        missing = [n for n in TOOL_NAMES.values() if n not in called]
        if missing:
            problems.append(f"call these tools first: {', '.join(missing)}")
        expected = {"draft_m": f["vessel"]["draft_m"], "required_depth_m": f["vessel"]["required_depth_m"],
                    "min_depth_m": f["depth"]["min_depth_m"], "wind_limit_bft": f["vessel"]["wind_limit_bft"],
                    "worst_wind_bft": (f["weather"]["worst"] or {}).get("wind_bft")}
        for key, want in expected.items():
            if out[key] != want:
                problems.append(f"{key}: you wrote {out[key]}, the tool says {want}")
        if not _same_time(out["forecast_end_utc"], f["weather"]["forecast_end_utc"]):
            problems.append(f"forecast_end_utc: you wrote {out['forecast_end_utc']!r}, "
                            f"the tool says {f['weather']['forecast_end_utc']!r}")
        if sorted(out["zones_avoided"]) != sorted(f["zones"]["zones_avoided"]):
            problems.append(f"zones_avoided: the tool lists {f['zones']['zones_avoided']}")
        text = " ".join([out["summary"], *(c["text"] for c in out["concerns"])])
        return (problems + checks.numbers_problems(text, results) + checks.claim_problems(text)
                + checks.wording_problems(text, lambda sentence: flagged(v))
                + checks.weather_value_problems(text, lambda sentence: weather_values(v))
                + checks.exceed_problems(text, lambda sentence: statuses(v))
                + checks.ukc_margin_problems(text, f["depth"]["depth_margin_m"], f["depth"]["ukc_m"]))
    return check


def make_repair(v: Voyage):
    def repair(out: dict, problems: list[str]) -> dict | None:
        """After the retry, like the chat: if the ONLY problems left are safety claims or evaluative
        words without a warn / fail status, drop those sentences (summary and concerns; a concern
        left empty is dropped)."""
        if not checks.only_strippable(problems):
            return None
        drop = lambda text: checks.drop_bad_sentences(text, lambda sentence: flagged(v))   # noqa: E731
        concerns = [{**c, "text": drop(c["text"])} for c in out["concerns"]]
        return {**out, "summary": drop(out["summary"]), "concerns": [c for c in concerns if c["text"].strip()]}
    return repair


def make(v: Voyage, model: str) -> LLMAgent:
    return LLMAgent(NAME, model, SYSTEM, make_tools(v), schemas.APPRAISAL, make_check(v),
                    repair=make_repair(v), max_llm_calls=6, max_tool_calls=8)

