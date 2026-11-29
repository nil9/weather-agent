"""Comparison (code): the multi-agent result against the single-step recommendation.

The single-step recommendation is the existing one ("Compare route candidates" and the chat's
"Which route do you recommend?"): voyage.candidates() computes shortest / balanced / safest and the
alternative corridors at the requested departure, checks them and ranks them in code. It uses no
LLM at all. The agents check the SAME set at the requested departure (code adds it,
planner.ensure_standard_set); the only difference is that the planner explores later departures.

Same recommendation? Code compares the recommended routes (least bad if none passes). Both are
for the requested departure (the agents' recommendation never moves it):
  "same"        the same path
  "different"   another path
A later departure the agents found better is reported next to it, as their suggestion.
"""
import time

import voyage


def single_step(request: dict) -> dict:
    started = time.monotonic()
    points = [request[k] for k in ("from_lat", "from_lon", "to_lat", "to_lon")]
    result = next(e for e in voyage.candidates(*points, request["settings"]) if e["type"] == "result")
    seconds = round(time.monotonic() - started, 1)
    if not result.get("candidates"):
        return {"error": result.get("error", "no candidate"), "seconds": seconds, "llm_calls": 0}
    kind = result["recommended"] or result["least_bad"]
    best = next(c for c in result["candidates"] if c["kind"] == kind)
    kinds = [r["kind"] for r in result["rows"] if not r.get("error")] + [c["kind"] for c in result.get("corridors", [])]
    return {"recommended": result["recommended"] is not None, "kind": kind, "label": best["label"].split(" (")[0],
            "kinds": kinds,
            "distance_km": best["distance_km"], "eta_text": best["eta_text"], "fails": best["fails"],
            "warnings": best["warnings"], "worst_wind_bft": best["worst_wind_bft"],
            "candidates": len(result["candidates"]), "seconds": seconds, "llm_calls": 0, "path": best["path"]}


def compare(trace: dict, request: dict) -> dict:
    single = single_step(request)
    multi = {"seconds": trace["seconds"], "llm_calls": trace["llm_calls"], "status": trace["status"]}
    if trace["status"] == "ok":
        c = trace["result"]["recommended"]
        sug = trace["result"]["suggestion"]
        multi.update({"recommended": trace["result"]["recommended_id"] is not None, "label": c["label"],
                      "variant": c["variant"], "departure_offset_h": c["departure_offset_h"],
                      "distance_km": c["distance_km"], "eta_text": c["eta_text"], "fails": c["fails"],
                      "warnings": c["warnings"], "worst_wind_bft": c["worst_wind_bft"],
                      "candidates": len(trace["steps"][2]["output"]["candidates"]) + len(trace["steps"][2]["output"].get("duplicates", [])),
                      "kinds": [x["variant"] for x in trace["steps"][2]["output"]["candidates"]
                                + trace["steps"][2]["output"].get("duplicates", []) if x["departure_offset_h"] == 0],
                      "later_departures": sum(x["departure_offset_h"] > 0 for x in trace["steps"][2]["output"]["candidates"]),
                      "suggestion": None if not sug else {k: sug[k] for k in (
                          "label", "departure_offset_h", "departure_utc", "fails", "warnings", "worst_wind_bft", "reason")}})
    if trace["status"] != "ok" or "error" in single:
        same, verdict = None, ("No comparison: " + (trace["error"] if trace["status"] != "ok" else single["error"]))
    else:
        same_set = set(single["kinds"]) <= set(multi["kinds"])
        multi["same_set"] = same_set
        head = ("Same candidate set at the requested departure" if same_set else
                "Not the same candidate set (" + ", ".join(sorted(set(single["kinds"]) - set(multi["kinds"]))) + " missing)")
        head += f"; the agents also explored {multi['later_departures']} later departure(s). "
        if trace["result"]["path"] == single["path"]:
            same, verdict = "same", head + "Same recommendation: the same route at the requested departure."
        else:
            same, verdict = "different", head + (f"Different recommendation: the agents chose {multi['label']}, the single "
                                                 f"step the {single['label'].lower()} route.")
        if multi["recommended"] != single["recommended"]:
            verdict += (" Only the " + ("agents'" if multi["recommended"] else "single-step") +
                        " choice passes every rule.")
        if multi["suggestion"]:
            s = multi["suggestion"]
            verdict += (f" The agents also suggest departing {s['departure_offset_h']} h later ({s['label']}): "
                        f"{s['reason']}.")
    single.pop("path", None)
    return {"same": same, "verdict": verdict, "single_step": single, "multi_agent": multi}
