"""Checker (CODE ONLY, no LLM): every planned candidate against the rulebook, then a ranking.

For each id in the planner's hand-over: rule_checker.check_route() on the route the planner
computed (rules/passage_rules.yaml), then voyage.summarize() and the same score as the
single-step recommendation (voyage.score: any failed rule = not recommended; then fewer
warnings, lower worst wind, lower waves, shorter). The hand-over (schemas.CHECKED) is what the
explainer gets: compact candidates with failed / warned rule ids, the ranking, the code's
recommended id and the reasons for the order.

The recommendation is always for the REQUESTED departure (offset 0): it is the best of those
candidates. A later departure (within the flexible departure window) that ranks better is only
a suggestion next to it (suggestion_id, suggestion_reason), never a replacement.
"""
import time

import rule_checker
import voyage
from agents.context import Voyage

NAME = "checker"


def label(c: dict) -> str:
    """'C2 (balanced, +3 h)' - the name used in the reasons and the explanation."""
    return f"{c['id']} ({c['variant']}, +{c['departure_offset_h']} h)"


def run(v: Voyage, plan: dict, trace: dict) -> dict:
    started = time.monotonic()
    trace.update({"agent": NAME, "kind": "code", "model": None, "input": plan, "tool_calls": [], "llm_calls": 0,
                  "retries": 0, "problems": [], "status": "running"})
    checked, passed, duplicates = [], {}, []
    for cid in plan["candidate_ids"]:
        c = v.candidates[cid]
        s = c["settings"]
        t0 = time.monotonic()
        c["result"]["rule_check"] = rule_checker.check_route(
            c["result"], weather_error=c["weather_error"],
            **{k: s[k] for k in ("air_draught_m", "gust_limit_bft") if k in s}, **voyage.vessel_args(s.get("profile")))
        summary = voyage.summarize(cid, "", c["result"])
        summary.update({"id": cid, "variant": c["variant"], "departure_offset_h": c["offset_h"],
                        "departure_utc": c["summary"]["departure_utc"]})
        summary["label"] = label(summary)
        rows = c["result"]["rule_check"]["rows"]
        passed[cid] = [r["id"] for r in rows if r["status"] == "pass"]
        summary["rules"] = [{k: r.get(k) for k in ("id", "status", "value", "limit")}
                            for r in rows if r["status"] in ("fail", "warn")]
        same = next((o for o in checked if o["path"] == summary["path"]
                     and o["departure_offset_h"] == summary["departure_offset_h"]), None)
        if same:                                  # the same route at the same time: listed, not ranked twice
            duplicates.append({"id": cid, "variant": c["variant"], "departure_offset_h": c["offset_h"],
                               "same_route_as": same["id"]})
        else:
            checked.append(summary)
        trace["tool_calls"].append({"name": "rule_checker.check_route", "args": {"id": cid},
                                    "seconds": round(time.monotonic() - t0, 2),
                                    "result": f"{summary['counts']}; fails {summary['fails']}; warnings {summary['warnings']}"})
    every = voyage.recommend(checked)                               # the order of all candidates
    requested = [c for c in checked if c["departure_offset_h"] == 0]
    rec = voyage.recommend(requested)                               # the recommendation: requested departure
    best = next(c for c in requested if c["id"] == (rec["recommended"] or rec["least_bad"]))
    top = next(c for c in checked if c["id"] == every["ranking"][0])
    later = top["departure_offset_h"] > 0 and voyage.score(top) < voyage.score(best)
    for c in checked:
        c["passed"] = passed[c["id"]]                               # the status of every checked rule
    keep = ("id", "label", "variant", "departure_offset_h", "departure_utc", "distance_km", "eta_text",
            "worst_wind_bft", "worst_wind_at", "worst_gust_bft", "worst_waves_m", "rough_legs", "no_forecast_legs",
            "min_ukc_m", "fails", "warnings", "counts", "rules", "passed")
    out = {"candidates": [{k: c[k] for k in keep} for c in checked],
           "ranking": every["ranking"], "recommended_id": rec["recommended"], "least_bad_id": rec["least_bad"],
           "reasons": rec["reasons"], "scoring_rule": rec["rule"] + " (recommendation: requested departure only)",
           "duplicates": duplicates,                                    # same route as a ranked candidate
           "suggestion_id": top["id"] if later else None,
           # "1 warnings vs 2" (voyage.compare without its "X over Y: " prefix)
           "suggestion_reason": voyage.compare(top, best).split(": ", 1)[-1] + f" (against {best['id']})" if later else None}
    trace.update({"output": out, "status": "ok", "seconds": round(time.monotonic() - started, 2)})
    return out
