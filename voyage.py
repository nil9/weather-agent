"""Voyage planning: route candidates, a recommendation, and a passage plan (code only).

For two points, up to 3 candidate routes are computed and checked against the rulebook
(rule_checker.py). Code scores them and recommends one; the LLM only explains the result.
For analysis and learning only. Not for navigation.

Candidates (all with the user's settings, see CANDIDATES; plus up to 2 alternative corridors,
corridors(), ranked like the others):
  shortest   the shortest route that keeps the rules (weather shown, not avoided)
  balanced   weather-aware: rough legs cost extra
  safest     weather-aware, full buffers everywhere (no narrow-passage exception), and firing
             areas / wind farms always avoided (even if the Route tab allows them with a penalty)
Score (lower is better): any failed rule -> not recommended; then fewer warnings, then lower
worst wind, then lower waves, then shorter.
"""
import functools
import json
import math
import time
from datetime import datetime, timezone
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

import route_weather
import routing
import rule_checker
import tools

CANDIDATES = [
    ("shortest", "Shortest", {"weather": "show"}),
    ("balanced", "Balanced (weather-aware)", {"weather": "aware"}),
    ("safest", "Safest (weather-aware, full buffers, all zones avoided)",
     {"weather": "aware", "passages": False, "zones": "block", "wind_farms": "block"}),
]
FASTEST_LABEL = "fastest with wind"     # added to a candidate's label when it is a fastest route (step 4)
SAME_KM = 0.1                       # candidates this close in length, via the same places, are duplicates
RULE_KEYS = ("air_draught_m", "gust_limit_bft", "profile")     # settings only the rule checker uses
PLANNING_KEYS = ("departure_window_h",)                        # settings only the agents use (agents/)
DEFAULT_DEPARTURE_WINDOW_H = 12                                # flexible departure window: later departures, hours
MAX_DEPARTURE_WINDOW_H = 48


def route_with_weather(from_lat, from_lon, to_lat, to_lon, **settings) -> tuple[dict, str | None]:
    """routing.route(); if the departure is before the forecast starts, the route without
    weather and the reason (rule R-WX-04 then warns). Other errors are raised. (Legs AFTER the
    end of the forecast don't raise: they come as weather["no_forecast_legs"].)"""
    try:
        return routing.route(from_lat, from_lon, to_lat, to_lon, **settings), None
    except routing.RouteError as exc:
        if "outside the forecast" not in str(exc):
            raise
        return routing.route(from_lat, from_lon, to_lat, to_lon, **{**settings, "weather": "off"}), str(exc)


def vessel_args(profile: str | None) -> dict:
    """What the rule checker takes from a vessel profile (squat block coefficient, dwt)."""
    if not profile:
        return {}
    p = rule_checker.profile_settings(profile)
    return {"block_coefficient": p["block_coefficient"], "dwt": p["dwt"]}


def squat_m(profile: str | None, speed_kn: float) -> float:
    """The squat allowance the router adds to the required depth: Barrass Cb x V^2 / 100 with
    the profile's block coefficient and the route's speed (the profile fills the speed; the
    user may change it). 0 without a profile or for profiles without squat_in_router."""
    if not profile:
        return 0.0
    p = rule_checker.profile_settings(profile)
    return round(p["block_coefficient"] * speed_kn ** 2 / 100, 2) if p["squat_in_router"] else 0.0


def hull_args(profile: str | None) -> dict | None:
    """The profile's hull for the speed-loss estimate (wind/speed_loss.py): model, L, B, C_B,
    load condition. None without a profile. The draft and speed come from the route settings."""
    if not profile:
        return None
    p = rule_checker.profile_settings(profile)
    return {k: p[k] for k in ("speed_loss_model", "length_m", "beam_m", "block_coefficient", "load_condition")}


def router_settings(settings: dict) -> dict:
    """The Route tab's settings as routing.route() takes them: without the rule-only settings
    (air draught, gust limit, profile) and the agents' departure window, plus the profile's squat
    allowance (squat_m) and hull (for the estimated speed loss per leg; the ETA does not use it)."""
    out = {k: v for k, v in settings.items() if k not in RULE_KEYS + PLANNING_KEYS}
    squat = squat_m(settings.get("profile"), float(settings.get("speed_kn") or routing.DEFAULT_SPEED_KN))
    if squat:
        out["squat_m"] = squat
    hull = hull_args(settings.get("profile"))
    if hull:
        out["hull"] = hull
    return out


def checked_route(from_lat, from_lon, to_lat, to_lon, settings: dict) -> dict:
    """One route with its rule check. settings: route settings + air_draught_m, gust_limit_bft,
    profile (the rule-only settings). A RouteError names the vessel in its short reason
    ("Too shallow for Large ship: 0.0 m here, needs 16.1 m")."""
    rule_args = {k: settings[k] for k in ("air_draught_m", "gust_limit_bft") if k in settings}
    try:
        result, weather_error = route_with_weather(from_lat, from_lon, to_lat, to_lon, **router_settings(settings))
    except routing.RouteError as exc:
        if exc.kind == "shallow" and exc.short and settings.get("profile"):
            label = rule_checker.profile_settings(settings["profile"])["label"].split(" (")[0]
            exc.short = exc.short.replace("Too shallow:", f"Too shallow for {label}:", 1)
        raise
    if weather_error:
        result["weather_error"] = weather_error
    result["rule_check"] = rule_checker.check_route(result, weather_error=weather_error, **rule_args,
                                                    **vessel_args(settings.get("profile")))
    return result


def summarize(kind: str, label: str, r: dict) -> dict:
    """What the side-by-side table shows for one candidate."""
    w = r.get("weather") or {}
    legs = w.get("legs") or []
    top = max(legs, key=lambda g: (g["wind_bft"], g["wind_ms"])) if legs else None
    waves = [g["waves_m"] for g in legs if g.get("waves_m") is not None]
    gusts = [g["gust_bft"] for g in legs if g.get("gust_bft") is not None]
    rc = r["rule_check"]
    return {
        "kind": kind, "label": label, "distance_km": r["distance_km"], "distance_nm": r["distance_nm"],
        "eta_text": r["eta_text"], "eta_hours": r["eta_hours"], "via": r.get("via", []),
        # the ETA is an estimate when the wind was included (wind/eta.py); calm ETA for comparison
        "eta_estimated": r.get("eta_basis") == "estimated",
        "calm_eta_text": routing.eta_text(r["calm_eta_hours"]) if r.get("calm_eta_hours") is not None else r["eta_text"],
        "wind_delay_min": r.get("wind_delay_min"),
        # time-dependent routing (step 4, developer flag): only when it ran
        **({"route_mode": r["route_mode"], "fastest_text": w["fastest"]["text"]} if "route_mode" in r else {}),
        "worst_wind_bft": top["wind_bft"] if top else None,
        "worst_wind_at": f"{top['time_utc'][11:16]} UTC (leg {top['leg']})" if top else None,
        "worst_gust_bft": max(gusts) if gusts else None, "worst_waves_m": max(waves) if waves else None,
        "rough_legs": w.get("rough_count"), "no_forecast_legs": len(w.get("no_forecast_legs") or []),
        "min_ukc_m": round(r["min_depth_m"] - r["settings"]["draft_m"], 1),
        "fails": rc["blocking"], "warnings": rc["warnings"], "counts": rc["counts"],
        "weather_error": r.get("weather_error"), "path": r["path"],
    }


def score(c: dict) -> tuple:
    """Lower is better: no failed rule first, then fewer warnings, worst wind, waves, distance."""
    return (len(c["fails"]) > 0, len(c["warnings"]), c["worst_wind_bft"] if c["worst_wind_bft"] is not None else 99,
            c["worst_waves_m"] if c["worst_waves_m"] is not None else 99, c["distance_km"])


def _duplicate(c: dict, others: list[dict]) -> str | None:
    for o in others:
        if c["path"] == o["path"] or (abs(c["distance_km"] - o["distance_km"]) < SAME_KM and c["via"] == o["via"]):
            return o["kind"]
    return None


def recommend(cands: list[dict]) -> dict:
    """Rank the candidates in code and pick the recommended one (None if every one fails a rule)."""
    ranked = sorted(cands, key=score)
    best = ranked[0] if ranked else None
    ok = best is not None and not best["fails"]
    reasons = []
    if best is not None:
        for other in ranked[1:]:
            reasons.append(compare(best, other))
    return {"recommended": best["kind"] if ok else None, "least_bad": None if ok else (best["kind"] if best else None),
            "ranking": [c["kind"] for c in ranked], "reasons": reasons,
            "rule": "any failed rule = not recommended; then fewer warnings, lower worst wind, lower waves, shorter"}


def compare(best: dict, other: dict) -> str:
    """Why `best` ranks above `other`, from the score (first criterion that differs)."""
    a, b = score(best), score(other)
    name = f"{best['label']} over {other['label']}"
    if a[0] != b[0]:
        return f"{name}: {other['label']} fails {', '.join(other['fails'])}"
    if a[1] != b[1]:
        return f"{name}: {len(best['warnings'])} warnings vs {len(other['warnings'])}"
    if a[2] != b[2]:
        return f"{name}: worst wind Beaufort {best['worst_wind_bft']} vs Beaufort {other['worst_wind_bft']}"
    if a[3] != b[3]:
        return f"{name}: worst waves {best['worst_waves_m']} m vs {other['worst_waves_m']} m"
    return f"{name}: shorter ({best['distance_km']} km vs {other['distance_km']} km)"


def _with_time_routing(kind: str, overrides: dict) -> dict:
    """With the developer flag routing.TIME_ROUTING on (wind plan step 4), the "shortest"
    candidate stays the shortest route; the weather-aware ones may become fastest routes.
    Flag off: the overrides unchanged."""
    if routing.TIME_ROUTING and kind == "shortest":
        return {**overrides, "time_routing": False}
    return overrides


def fastest_label(label: str, r: dict) -> str:
    """'Balanced (weather-aware)' -> 'Balanced (weather-aware, fastest with wind)' for a fastest route."""
    if r.get("route_mode") != "fastest":
        return label
    return label[:-1] + f", {FASTEST_LABEL})" if label.endswith(")") else f"{label} ({FASTEST_LABEL})"


def candidates(from_lat, from_lon, to_lat, to_lon, settings: dict):
    """Yield progress events: {"type": "candidate", ...} per candidate (a duplicate says which
    one it equals, a failed one says why), then {"type": "result", "candidates": [...the
    different ones, ranked...], "rows": [...all three, in CANDIDATES order...], "corridors":
    [...the alternative corridor columns...], ...}. The corridors are ranked like the others
    (a corridor that is the same route as a standard candidate is shown as a duplicate)."""
    found, rows, started = [], [], time.time()
    for i, (kind, label, overrides) in enumerate(CANDIDATES, 1):
        head = {"type": "candidate", "kind": kind, "label": label, "index": i, "of": len(CANDIDATES)}
        try:
            r = checked_route(from_lat, from_lon, to_lat, to_lon, {**settings, **_with_time_routing(kind, overrides)})
        except routing.RouteError as exc:
            row = {"kind": kind, "label": label, "error": str(exc), "short": exc.short}
        else:
            c = summarize(kind, fastest_label(label, r), r)
            dup = _duplicate(c, found)
            if dup:
                dup_label = next(o["label"] for o in found if o["kind"] == dup)
                row = {"kind": kind, "label": label, "duplicate_of": dup, "duplicate_label": dup_label.split(" (")[0]}
            else:
                c["rule_check"] = r["rule_check"]
                found.append(c)
                row = {k: v for k, v in c.items() if k != "rule_check"}
        rows.append(row)
        yield {**head, **row, "seconds": round(time.time() - started, 1)}
    if not found:
        yield {"type": "result", "candidates": [], "rows": rows, "error": "No candidate route between these points."}
        return
    yield {"type": "progress", "text": "Looking for clearly different corridors…", "seconds": round(time.time() - started, 1)}
    corridor_cols, corridor_note = corridor_candidates(from_lat, from_lon, to_lat, to_lon, settings)
    for col in corridor_cols:
        dup = _duplicate(col, found)
        if dup:
            dup_label = next(o["label"] for o in found if o["kind"] == dup)
            col.update({"duplicate_of": dup, "duplicate_label": dup_label.split(" (")[0]})
        else:
            found.append(col)                     # ranked like the others (code only)
    yield {"type": "result", "candidates": found, "rows": rows, **recommend(found),
           "corridors": [{k: v for k, v in c.items() if k != "rule_check"} for c in corridor_cols],
           "corridor_note": corridor_note,
           "seconds": round(time.time() - started, 1),
           "note": "Candidates checked against rules/passage_rules.yaml in code. " + routing.NOT_FOR_NAVIGATION}


def corridor_candidates(from_lat, from_lon, to_lat, to_lon, settings: dict) -> tuple[list[dict], str | None]:
    """The alternative corridors as candidates (checked like the others, then ranked with them in
    candidates()). A corridor that fails a hard rule is dropped."""
    try:
        found = corridors(from_lat, from_lon, to_lat, to_lon, settings)
    except routing.RouteError as exc:
        return [], f"{NO_CORRIDOR} ({exc.short or exc})"
    cols, dropped = [], []
    for c in found["corridors"]:
        try:
            r = checked_route(from_lat, from_lon, to_lat, to_lon, {**settings, **c["overrides"]})
        except routing.RouteError as exc:
            dropped.append(f"{c['label']}: {exc.short or exc}")
            continue
        hard = _hard_fails(r["rule_check"])
        if hard:
            dropped.append(f"{c['label']} fails hard rule {', '.join(hard)}")
            continue
        col = summarize(c["kind"], c["label"], r)
        col["shares_with_shortest_pct"] = c["shares_with_shortest_pct"]
        col["rule_check"] = r["rule_check"]
        cols.append(col)
    note = None if cols else (found["note"] or NO_CORRIDOR)
    if dropped:
        note = ((note + "; ") if note else "") + "dropped: " + "; ".join(dropped)
    return cols, note


def candidate_settings(kind: str, settings: dict, points: list | None = None) -> dict:
    """The settings of a candidate: one of CANDIDATES, or an alternative corridor ("corridor_1",
    "corridor_2": needs the points, its avoid band comes from corridors())."""
    if kind in CORRIDOR_KINDS:
        if points is None:
            raise routing.RouteError(f"Candidate {kind!r} needs the route's points")
        found = {c["kind"]: c for c in corridors(*points, settings)["corridors"]}
        if kind not in found:
            raise routing.RouteError(f"{kind}: {NO_CORRIDOR}")
        return {**settings, **found[kind]["overrides"]}
    overrides = next((o for k, _, o in CANDIDATES if k == kind), None)
    if overrides is None:
        raise routing.RouteError(f"Unknown candidate {kind!r}; known: {[k for k, _, _ in CANDIDATES] + list(CORRIDOR_KINDS)}")
    return {**settings, **_with_time_routing(kind, overrides)}


def candidate_label(kind: str, points: list, settings: dict) -> str:
    if kind in CORRIDOR_KINDS:
        return next(c["label"] for c in corridors(*points, settings)["corridors"] if c["kind"] == kind)
    return next(lbl for k, lbl, _ in CANDIDATES if k == kind)


# ---------------------------------------------------------------------------
# Alternative corridors: clearly different ways (e.g. through the Fehmarnsund vs. around Fehmarn)
# ---------------------------------------------------------------------------

MAX_CORRIDORS = 2
CORRIDOR_KINDS = tuple(f"corridor_{i}" for i in range(1, MAX_CORRIDORS + 1))
CORRIDOR_MAX_SHARED = 0.5            # "clearly different": less than 50 % of its length near the shortest route
CORRIDOR_PENALTIES = (1.0, 3.0, 10.0)   # tried in this order: the smallest extra cost that gives another way
CORRIDOR_MAX_FACTOR = 2.0            # at most twice as long as the shortest route
NO_CORRIDOR = "no clearly different corridor found"


def _hard_fails(rule_check: dict) -> list[str]:
    return [r["id"] for r in rule_check["rows"] if r["status"] == "fail" and rule_checker.rule(r["id"])["type"] == "hard"]


@functools.lru_cache(maxsize=32)
def _corridors_cached(key: str) -> dict:
    points, settings = json.loads(key)
    base = {k: v for k, v in router_settings(settings).items() if k not in ("weather", "departure")}
    shortest = routing.route(*points, **base, weather="off", alternative=False)
    found, avoid = [], [shortest["path"]]
    for i, kind in enumerate(CORRIDOR_KINDS, 1):
        got = None
        for penalty in CORRIDOR_PENALTIES:
            r = routing.route(*points, **base, weather="off", alternative=False, avoid_paths=avoid, avoid_penalty=penalty)
            shared = max(routing.shared_fraction(r["path"], p) for p in avoid)   # vs. the shortest AND earlier corridors
            if shared < CORRIDOR_MAX_SHARED and r["distance_km"] <= CORRIDOR_MAX_FACTOR * shortest["distance_km"]:
                got = (r, penalty)
                break
        if got is None:
            break
        r, penalty = got
        # weather shown, like the shortest candidate (so every candidate is ranked with its weather)
        overrides = {"avoid_paths": [list(p) for p in avoid], "avoid_penalty": penalty, "weather": "show"}
        via = [v for v in r.get("via", []) if v not in shortest.get("via", [])]
        if not via:                             # no new place name: the side of the direct line it keeps to
            pts = [tools._to_km(lon, lat) for lat, lon in r["path"]]
            side = routing._side(pts, pts[0], pts[-1])
            where = f"{side['side']} side" if side and side.get("side") else "another way"
        else:
            where = f"via {', '.join(via)}"
        found.append({"kind": kind, "label": f"Corridor {i} ({where})",
                      "overrides": overrides, "distance_km": r["distance_km"],
                      "shares_with_shortest_pct": round(100 * routing.shared_fraction(r["path"], shortest["path"]))})
        avoid = avoid + [r["path"]]
    return {"corridors": found, "note": None if found else NO_CORRIDOR}


def corridors(from_lat, from_lon, to_lat, to_lon, settings: dict) -> dict:
    """Up to MAX_CORRIDORS routes that are clearly different from the shortest route (code only):
    steps near the routes found so far cost extra (routing avoid band), with the smallest penalty
    that gives a route sharing less than CORRIDOR_MAX_SHARED of its length with every earlier one.
    Every rule still applies (a cost, not a block); a corridor that fails a hard rule is dropped
    later (candidates()). {"corridors": [...], "note": None or NO_CORRIDOR}."""
    # Only route settings: callers (the chat's chosen candidate) may pass the whole route, with its
    # points and "candidate" in it; those must not reach routing.route() a second time.
    keep = {k: v for k, v in settings.items()
            if k not in ("departure", "weather", "candidate", "from_lat", "from_lon", "to_lat", "to_lon")}
    key = json.dumps([[from_lat, from_lon, to_lat, to_lon], keep], sort_keys=True, default=str)
    return _corridors_cached(key)


# ---------------------------------------------------------------------------
# Passage plan
# ---------------------------------------------------------------------------

def _bearing(a, b) -> float:
    """True course from a to b (degrees), in the local km grid (good enough over a few km)."""
    (x0, y0), (x1, y1) = tools._to_km(a[1], a[0]), tools._to_km(b[1], b[0])
    return round((math.degrees(math.atan2(x1 - x0, y1 - y0)) + 360) % 360)


def passage_plan(from_lat, from_lon, to_lat, to_lon, kind: str, settings: dict) -> dict:
    """The passage plan for one candidate: waypoints with ETA, weather per leg, minimum UKC,
    nearest port of refuge per leg, and the rule-check summary."""
    r = checked_route(from_lat, from_lon, to_lat, to_lon,
                      candidate_settings(kind, settings, [from_lat, from_lon, to_lat, to_lon]))
    speed_kmh = r["speed_kn"] * routing.KM_PER_NM
    departure = routing._departure((r.get("weather") or {}).get("departure_utc") or settings.get("departure"))
    path = r["path"]
    w = r.get("weather") or {}
    timed = [g for g in (w.get("legs") or []) + (w.get("no_forecast_legs") or []) if g.get("duration_h") is not None]
    timed.sort(key=lambda g: g["leg"])

    def hours_at(km: float, last: bool) -> float:
        """Hours from departure to km along the route: the wind-adjusted leg times (wind/eta.py)
        when the ETA is estimated, else distance / speed as before."""
        if r.get("eta_basis") != "estimated" or not timed:
            return km / speed_kmh
        if last:
            return r["eta_hours"]
        g = next((g for g in timed if km <= g["to_km"]), timed[-1])
        span = g["to_km"] - g["from_km"]
        frac = 0.0 if span <= 0 else min(max((km - g["from_km"]) / span, 0.0), 1.0)
        return g["start_h"] + frac * g["duration_h"]

    waypoints, dist = [], 0.0
    for i, p in enumerate(path):
        if i:
            dist += math.dist(tools._to_km(path[i - 1][1], path[i - 1][0]), tools._to_km(p[1], p[0]))
        eta = departure + pd.Timedelta(hours=hours_at(dist, i == len(path) - 1 and i > 0))
        port, port_km = rule_checker.harbour_distances(p[0], p[1])
        waypoints.append({"wp": f"WP{i + 1:02d}", "lat": p[0], "lon": p[1],
                          "distance_nm": round(dist / routing.KM_PER_NM, 1), "eta_utc": eta.isoformat(),
                          "course_to_next_deg": _bearing(p, path[i + 1]) if i + 1 < len(path) else None,
                          "nearest_port": port, "nearest_port_nm": round(port_km / routing.KM_PER_NM, 1)})
    draft = r["settings"]["draft_m"]
    legs = []
    for g in (w.get("legs") or []) + (w.get("no_forecast_legs") or []):
        pts = [tools._to_km(lon, lat) for lat, lon in g["coords"]]
        min_depth, _ = routing.depths_along(pts)
        port, port_km = rule_checker.harbour_distances(g["lat"], g["lon"])
        legs.append({**{k: g[k] for k in ("leg", "from_km", "to_km", "time_utc", "lat", "lon", "wind_bft",
                                         "gust_bft", "waves_m", "status")},
                     # the wind relative to the boat (wind/apparent_wind.py, computed in code)
                     **{k: g.get(k) for k in ("wind_dir_deg", "beta_deg", "v_rel_ms", "relative_wind")},
                     # the ESTIMATED speed loss (wind/speed_loss.py) and the leg's time (wind/eta.py)
                     **{k: g.get(k) for k in route_weather.LOSS_FIELDS + route_weather.TIMING_FIELDS},
                     "min_ukc_m": round(min_depth - draft, 1), "port_of_refuge": port,
                     "port_of_refuge_nm": round(port_km / routing.KM_PER_NM, 1)})
    rc = r["rule_check"]
    return {
        "kind": kind, "label": candidate_label(kind, [from_lat, from_lon, to_lat, to_lon], settings),
        "start": r["start"], "end": r["end"], "distance_km": r["distance_km"], "distance_nm": r["distance_nm"],
        "eta_text": r["eta_text"], "departure_utc": departure.isoformat(), "speed_kn": r["speed_kn"],
        "eta_estimated": r.get("eta_basis") == "estimated",
        "calm_eta_text": routing.eta_text(r["calm_eta_hours"]) if r.get("calm_eta_hours") is not None else r["eta_text"],
        "wind_delay_min": r.get("wind_delay_min"),
        "min_ukc_m": round(r["min_depth_m"] - draft, 1), "via": r.get("via", []), "waypoints": waypoints,
        "legs": legs, "weather_error": r.get("weather_error"),
        "no_forecast_legs": [g["leg"] for g in w.get("no_forecast_legs") or []],
        "forecast_end_utc": w.get("forecast_end_utc"),
        "rule_summary": {"counts": rc["counts"], "fails": rc["blocking"], "warnings": rc["warnings"],
                         "rows": [row for row in rc["rows"] if row["status"] in ("fail", "warn")]},
        "path": path, "note": routing.NOT_FOR_NAVIGATION,
    }


def gpx(plan: dict) -> str:
    """The passage plan as GPX 1.1 (a route with one point per waypoint, ETA as time)."""
    name = escape(f"{plan['start']['name']} to {plan['end']['name']} ({plan['label']})")
    pts = "\n".join(
        f'    <rtept lat="{w["lat"]:.5f}" lon="{w["lon"]:.5f}"><name>{w["wp"]}</name>'
        f'<time>{pd.Timestamp(w["eta_utc"]).strftime("%Y-%m-%dT%H:%M:%SZ")}</time>'
        f'<desc>{escape(f"{w["distance_nm"]} nm; nearest port {w["nearest_port"]} {w["nearest_port_nm"]} nm")}</desc></rtept>'
        for w in plan["waypoints"])
    created = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<gpx version="1.1" creator="weather-agent (learning project)" xmlns="http://www.topografix.com/GPX/1/1">\n'
            f'  <metadata><name>{name}</name><desc>Passage plan, {plan["distance_nm"]} nm, ETA {plan["eta_text"]}. '
            f'Checked against rules/passage_rules.yaml. NOT FOR NAVIGATION.</desc><time>{created}</time></metadata>\n'
            f'  <rte>\n    <name>{name}</name>\n{pts}\n  </rte>\n</gpx>\n')
