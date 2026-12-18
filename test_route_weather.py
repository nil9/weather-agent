"""Offline tests for route_weather.py and the weather-aware route (no network, no LLM).

Weather: tests/fixtures/route_weather_corridor.json, real batched Open-Meteo answers (Forecast +
Marine) for the corridor of the test route Kiel Bay -> west of Fehmarn. The routing data files
in data/ are used as in test_routing.py.
"""
import json
import math
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import dataclasses

import real_data
import route_weather as rw
from wind import apparent_wind as aw
import clock
import routing
import tools

FIX = json.loads((Path(__file__).parent / "tests" / "fixtures" / "route_weather_corridor.json").read_text())
A, B = (54.45, 10.45), (54.45, 10.95)          # Kiel Bay -> west of Fehmarn (around the firing areas)
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""))


def fixture_field() -> rw.Field:
    return rw.field_from_answers(FIX["points"], FIX["forecast"], FIX["marine"])


FIELD = fixture_field()
DEPARTURE = FIELD.times[0] + pd.Timedelta(hours=3)
clock.freeze(DEPARTURE)     # "now" (the default departure) is inside the saved forecast, on any day

# --- 1. The field from the batched answers --------------------------------------------
print("=== field from batched Open-Meteo answers ===")
check(f"one entry per point: {FIELD.wind_ms.shape} (points x hours)",
      FIELD.wind_ms.shape == (len(FIX["points"]), len(FIX["forecast"][0]["hourly"]["time"])))
check("gusts and waves present (real)", FIELD.gust_ms is not None and FIELD.waves_m is not None)
check("hourly UTC times", str(FIELD.times.tz) == "UTC" and (FIELD.times[1] - FIELD.times[0]) == pd.Timedelta(hours=1))
check(f"wind direction present (real), where the wind comes from: {FIELD.wind_dir_deg.shape}, all in [0, 360)",
      FIELD.wind_dir_deg is not None and FIELD.wind_dir_deg.shape == FIELD.wind_ms.shape
      and ((FIELD.wind_dir_deg >= 0) & (FIELD.wind_dir_deg < 360)).all())

# --- 2. Legs: passing times, lookup, Beaufort ---------------------------------------------
print("\n=== legs ===")
original_get = rw.get_field
rw.get_field = lambda points: FIELD                    # no network: the fixture field everywhere
try:
    r = routing.route(*A, *B, weather="show", departure=DEPARTURE)
finally:
    rw.get_field = original_get
legs = r["weather"]["legs"]
check(f"{len(legs)} legs of about {rw.LEG_KM} km cover the route ({r['distance_km']} km)",
      legs[0]["from_km"] == 0 and abs(legs[-1]["to_km"] - r["distance_km"]) < 0.2)
speed_kmh = r["speed_kn"] * routing.KM_PER_NM
ok_times = all(abs((pd.Timestamp(g["time_utc"]) - DEPARTURE) / pd.Timedelta(hours=1)
                   - (g["from_km"] + g["to_km"]) / 2 / speed_kmh) < 1.5 / 60 for g in legs)
check("passing time = departure + distance / speed (shown to the minute)", ok_times)
check("each leg uses the nearest forecast hour",
      all(abs(pd.Timestamp(g["forecast_hour_utc"]) - pd.Timestamp(g["time_utc"])) <= pd.Timedelta(minutes=30)
          for g in legs))
check("Beaufort is exact (tools._beaufort of the wind)", all(g["wind_bft"] == tools._beaufort(g["wind_ms"]) for g in legs))
idx = FIELD.nearest([legs[0]["lat"]], [legs[0]["lon"]])[0]
h = FIELD.hour_index([legs[0]["time_utc"]])[0]
check("the leg's values come from the nearest point and hour",
      legs[0]["wind_ms"] == round(float(FIELD.wind_ms[idx, h]), 1) and legs[0]["waves_m"] == round(float(FIELD.waves_m[idx, h]), 2))
check(f"worst leg: Bft {r['weather']['worst']['wind_bft']}, waves {r['weather']['worst']['waves_m']} m "
      f"({r['weather']['worst']['status']})", r["weather"]["worst"] in legs)

print("\n=== wind relative to the boat per leg (wind resistance step 1) ===")
NEW = ("wind_dir_deg", "heading_deg", "beta_deg", "v_rel_ms", "relative_wind")
check("every leg has wind_dir_deg, beta_deg, v_rel_ms and relative_wind", all(all(g[k] is not None for k in NEW) for g in legs))
check("the leg's direction comes from the same point and hour as its wind",
      legs[0]["wind_dir_deg"] == round(float(FIELD.wind_dir_deg[idx, h])) % 360)
boat_ms = r["speed_kn"] * aw.KN_TO_MS
wrong = [g["leg"] for g in legs
         if g["heading_deg"] != round(aw.heading_deg(*g["coords"][0], *g["coords"][-1]))
         or g["beta_deg"] != round(aw.beta_deg(aw.heading_deg(*g["coords"][0], *g["coords"][-1]), g["wind_dir_deg"]))
         or g["v_rel_ms"] != round(aw.v_rel(boat_ms, aw.heading_deg(*g["coords"][0], *g["coords"][-1]),
                                            g["wind_ms"], g["wind_dir_deg"])[0], 1)
         or g["relative_wind"] != aw.relative_label(aw.beta_deg(aw.heading_deg(*g["coords"][0], *g["coords"][-1]),
                                                                g["wind_dir_deg"]))]
check("β, V_rel and the label are what wind/apparent_wind.py computes (heading, boat speed in m/s)", not wrong, wrong)
# Only fields are added: without a direction the legs, the route and its ETA are the same.
no_dir = dataclasses.replace(FIELD, wind_dir_deg=None)
rw.get_field = lambda points: no_dir
try:
    r0 = routing.route(*A, *B, weather="show", departure=DEPARTURE)
finally:
    rw.get_field = original_get
strip = lambda gs: [{k: v for k, v in g.items() if k not in NEW + rw.LOSS_FIELDS} for g in gs]   # noqa: E731
check("without a direction: the same legs apart from the new fields (times, weather, statuses)",
      strip(r0["weather"]["legs"]) == strip(legs))
check("... the same path, distance and ETA (this step doesn't change routes or ETAs)",
      r0["path"] == r["path"] and r0["distance_km"] == r["distance_km"] and r0["eta_hours"] == r["eta_hours"])
check("... and the new fields are None there (no direction known)",
      all(g["beta_deg"] is None and g["v_rel_ms"] is None and g["relative_wind"] is None for g in r0["weather"]["legs"]))
check("... and the speed loss says no_direction there (step 2), not no_forecast",
      all(g["loss_status"] == "no_direction" and g["loss_pct"] is None for g in r0["weather"]["legs"]))

print("\n=== estimated speed loss per leg (wind resistance step 2) ===")
from wind import speed_loss as sl                                         # noqa: E402
COASTER_HULL = {"speed_loss_model": "kwon", "length_m": 88, "beam_m": 13.5, "block_coefficient": 0.75,
                "load_condition": "laden"}
check("without a hull (no profile): every leg 'not modelled', model 'none'",
      all(g["loss_status"] == "not_modelled" and g["loss_model"] == "none" and g["loss_pct"] is None for g in legs))
rw.get_field = lambda points: FIELD
try:
    rc = routing.route(*A, *B, weather="show", departure=DEPARTURE, speed_kn=10, draft_m=5.5, hull=COASTER_HULL)
    r10 = routing.route(*A, *B, weather="show", departure=DEPARTURE, speed_kn=10, draft_m=5.5)
finally:
    rw.get_field = original_get
cl = rc["weather"]["legs"]
check(f"coaster hull: every leg estimated, model 'kwon', label 'estimated (Kwon 2008)' "
      f"(losses {[g['loss_pct'] for g in cl]} %)",
      all(g["loss_status"] == "estimated" and g["loss_model"] == "kwon" and g["loss_label"] == "estimated (Kwon 2008)"
          for g in cl))
wrong = [g["leg"] for g in cl
         if (lambda e: (g["loss_pct"], g["v_eff_kn"], g["capped"]) != (e["loss_pct"], e["v_eff_kn"], e["capped"]))(
             sl.speed_loss(g["wind_bft"], g["beta_deg"], 10, 5.5, COASTER_HULL))]
check("each leg's loss is speed_loss(wind_bft, beta_deg, speed, draft, hull)", not wrong, wrong)

print("\n=== wind-adjusted ETA (wind resistance step 3, wind/eta.py) ===")
check("with the hull: the same path and distance as without (the route choice uses calm times)",
      rc["path"] == r10["path"] and rc["distance_km"] == r10["distance_km"])
check(f"coaster: ETA {rc['eta_hours']} h (est.) ≥ calm ETA {rc['calm_eta_hours']} h = the ETA without hull; "
      f"wind delay {rc['wind_delay_min']} min",
      rc["eta_basis"] == "estimated" and rc["eta_hours"] >= rc["calm_eta_hours"]
      and rc["calm_eta_hours"] == r10["eta_hours"] and rc["wind_delay_min"] is not None
      and abs(rc["wind_delay_min"] / 60 - (rc["eta_hours"] - rc["calm_eta_hours"])) < 0.002)
allc = sorted(cl + rc["weather"]["no_forecast_legs"], key=lambda g: g["leg"])
gaps = [g["leg"] for g, n in zip(allc, allc[1:]) if abs(g["start_h"] + g["duration_h"] - n["start_h"]) > 1e-4]
check("leg times are consecutive: each leg starts when the one before ends (no gaps)",
      not gaps and allc[0]["start_h"] == 0, gaps)
check("the durations add up to the ETA", abs(sum(g["duration_h"] for g in allc) - rc["eta_hours"]) < 0.002)
fmt = lambda h: (DEPARTURE + pd.Timedelta(hours=h)).strftime("%Y-%m-%dT%H:%MZ")      # noqa: E731
wrong = [g["leg"] for g in allc if g["start_utc"] != fmt(g["start_h"]) or g["time_utc"] != fmt(g["start_h"] + g["duration_h"] / 2)]
check("start_utc = departure + start_h; time_utc = start + duration / 2", not wrong, wrong)
wrong = [g["leg"] for g in cl if g["timing"] == "wind"
         and abs(g["duration_h"] * g["v_eff_kn"] * 1.852 - (g["to_km"] - g["from_km"])) > 0.1]
check("each wind-timed leg: duration = length / V_eff (km shown to 0.1)", not wrong, wrong)
check("without a model (sailboat, no hull): exactly the calm-time legs of legs_split(), ETA = calm, delay None",
      legs == rw.legs_split(r["path"], DEPARTURE, r["speed_kn"], FIELD)[0] and r["eta_hours"] == r["calm_eta_hours"]
      and r["wind_delay_min"] is None and r["eta_basis"] == "calm")
LARGE_HULL = {"speed_loss_model": "kwon", "length_m": 225, "beam_m": 32.3, "block_coefficient": 0.82, "load_condition": "laden"}
rw.get_field = lambda points: FIELD
try:
    r14 = routing.route(*A, *B, weather="show", departure=DEPARTURE, speed_kn=14, draft_m=5.5, hull=LARGE_HULL)
    r14c = routing.route(*A, *B, weather="show", departure=DEPARTURE, speed_kn=14, draft_m=5.5)
finally:
    rw.get_field = original_get
check("outside Kwon's range (large ship hull at 14 kn): ETA = calm ETA exactly, wind delay None (not 0), "
      f"basis calm ({r14['eta_basis_reason']})",
      r14["eta_hours"] == r14c["eta_hours"] == r14["calm_eta_hours"] and r14["wind_delay_min"] is None
      and r14["eta_basis"] == "calm" and "outside Kwon's range" in r14["eta_basis_reason"]
      and all(g["timing"] == "calm_speed" for g in r14["weather"]["legs"]))

print("\n=== timing note: wind-adjusted times reach rough weather the route choice did not see ===")
import rule_checker                                                                  # noqa: E402
late = fixture_field()
calm_end = pd.Timestamp(r10["weather"]["legs"][-1]["time_utc"])
rough_from = int(late.hour_index([calm_end])[0]) + 1           # the first hour after the calm passing times
late.wind_ms[:, :rough_from] = 12.0                              # Bft 6: slows the coaster, not rough (limit Bft 6)
late.wind_ms[:, rough_from:] = 16.0                              # Bft 7 from that hour: rough
late.waves_m[:, :] = 0.5
late.gust_ms[:, :] = 14.0
rw.get_field = lambda points: late
try:
    rl = routing.route(*A, *B, weather="show", departure=DEPARTURE, speed_kn=10, draft_m=5.5, hull=COASTER_HULL,
                       time_routing=False)                      # step 3 behaviour (the flag may be on)
    rs = routing.route(*A, *B, weather="show", departure=DEPARTURE, speed_kn=10, draft_m=5.5)
finally:
    rw.get_field = original_get
wl = rl["weather"]
extra = wl["rough_count"] - wl["calm_rough_count"]
check(f"fake weather (Bft 6, Bft 7 from {late.times[rough_from]:%H:%M}): the coaster's timed legs have {wl['rough_count']} "
      f"rough legs, the calm-time legs {wl['calm_rough_count']}; delay {rl['wind_delay_min']} min",
      wl["calm_rough_count"] == 0 and extra > 0, (wl["rough_count"], wl["calm_rough_count"]))
check("the path is the same as without the wind timing", rl["path"] == rs["path"])
rep = rule_checker.check_route(rl)
want = (f"With wind-adjusted timing, {extra} leg{'s' if extra > 1 else ''} reach rough weather that the route "
        "choice did not see; time-dependent routing (step 4) will handle this.")
check(f"check report: timing_note with N = {extra}, also in the report's note",
      rep["timing_note"] == want and rep["note"].startswith(want), rep["timing_note"])
check("the R-WX rules use the timed legs (R-WX-01 sees the rough legs)",
      next(row for row in rep["rows"] if row["id"] == "R-WX-01")["status"] in ("fail", "warn"))
check("sailboat with the same weather: no timing note (calm times only)",
      rule_checker.check_route(rs)["timing_note"] is None)

print("\n=== step 4: time-dependent routing (developer flag routing.TIME_ROUTING) ===")
FLAG_ENV = __import__("os").environ.get("WEATHER_TIME_ROUTING") == "1"
check(f"the flag follows WEATHER_TIME_ROUTING (off unless set to 1; now {routing.TIME_ROUTING})",
      routing.TIME_ROUTING is FLAG_ENV)


def side_field(path, profile, every_km=1.0):
    """A fake field along `path`: points every km on the line and beside it; profile = [(offset km,
    wind m/s)], the wind blowing FROM the direction the route heads (head wind), the same each hour."""
    pts, dirs, speeds = [], [], []
    km = [tools._to_km(lon, lat) for lat, lon in path]
    for p, q in zip(km, km[1:]):
        length = math.dist(p, q)
        n = max(1, int(length / every_km))
        ux, uy = (q[0] - p[0]) / length, (q[1] - p[1]) / length
        head = math.degrees(math.atan2(ux, uy)) % 360
        for k in range(n):
            x, y = p[0] + ux * length * k / n, p[1] + uy * length * k / n
            for off, wind in profile:
                for side in ((1, -1) if off else (1,)):
                    lon, lat = routing.to_lonlat(x - uy * off * side, y + ux * off * side)
                    pts.append((float(lat), float(lon)))
                    dirs.append(head)
                    speeds.append(wind)
    hours = len(FIELD.times)
    return dataclasses.replace(FIELD, lat=np.array([a for a, _ in pts]), lon=np.array([b for _, b in pts]),
                               wind_ms=np.repeat(np.array(speeds)[:, None], hours, 1), gust_ms=None, waves_m=None,
                               wind_dir_deg=np.repeat(np.array(dirs)[:, None], hours, 1), source="fake", note=None)


COASTER = dict(speed_kn=10, draft_m=5.5, hull=COASTER_HULL)
SHIP13 = dict(speed_kn=13, draft_m=12.5, hull=LARGE_HULL)


KIEL_FEHMARN = ((54.60, 10.40), (54.60, 11.30))      # deep enough for the large ship (A -> B is not)


def both(field, weather="show", trip=(A, B), **kw):
    """(flag off, flag on) for the trip (default A -> B) with this field."""
    rw.get_field = lambda points: field
    try:
        return (routing.route(*trip[0], *trip[1], weather=weather, departure=DEPARTURE, time_routing=False, **kw),
                routing.route(*trip[0], *trip[1], weather=weather, departure=DEPARTURE, time_routing=True, **kw))
    finally:
        rw.get_field = original_get


off, default = both(FIELD, **COASTER)[0], None
rw.get_field = lambda points: FIELD
try:
    default = routing.route(*A, *B, weather="show", departure=DEPARTURE, **COASTER)
finally:
    rw.get_field = original_get
check("flag off: no new keys; without WEATHER_TIME_ROUTING, route() is exactly route(time_routing=False)",
      "route_mode" not in off and "time_routing" not in off["weather"] and (FLAG_ENV or default == off))

calm_field = dataclasses.replace(FIELD, wind_ms=np.zeros_like(FIELD.wind_ms), waves_m=None, gust_ms=None)
c_off, c_on = both(calm_field, **COASTER)
check(f"calm (BN 0), flag on: the same path and ETA as flag off ({c_on['eta_hours']} h), route_mode shortest, "
      f"{c_on['weather']['fastest']['text']!r}",
      c_on["path"] == c_off["path"] and c_on["eta_hours"] == c_off["eta_hours"] and c_on["route_mode"] == "shortest"
      and c_on["weather"]["time_routing"] and c_on["weather"]["fastest"]["saves_min"] == 0)

line = off["path"]
head_field = side_field(line, [(0, 20.0), (3, 0.0)])                # Bft 8 on the line, calm 3 km beside it
h_off, h_on = both(head_field, **COASTER)
f = h_on["weather"]["fastest"]
check(f"head wind (Bft 8) on the shortest line only, flag on: a different path, route_mode fastest "
      f"({h_off['distance_km']} -> {h_on['distance_km']} km)",
      h_on["path"] != h_off["path"] and h_on["route_mode"] == "fastest")
check(f"... its ETA {h_on['eta_hours']} h < the timed ETA of the shortest path {f['shortest_eta_hours']} h "
      f"(= flag off {h_off['eta_hours']} h); {f['text']!r}",
      h_on["eta_hours"] < f["shortest_eta_hours"] and abs(f["shortest_eta_hours"] - h_off["eta_hours"]) < 1e-3
      and f["saves_min"] > 0 and f["extra_km"] > 0 and f["avoided_wind"] == "head" and not f["corridor_limited"])
check("... the ETA is the wind-adjusted (step 3) ETA of the final path: legs timed with wind/eta.py, "
      "start_h increasing, no gaps",
      h_on["eta_basis"] == "estimated"
      and all(b["start_h"] > a["start_h"] and abs(a["start_h"] + a["duration_h"] - b["start_h"]) < 1e-4
              for a, b in zip(h_on["weather"]["legs"], h_on["weather"]["legs"][1:])))
rep_on = rule_checker.check_route(h_on)
hard = [row for row in rep_on["rows"] if re.match(r"R-(UKC|ZONE|BUF)-|R-WIND-01", row["id"]) and row["status"] == "fail"]
check(f"... no hard constraint broken (depth {h_on['min_depth_m']} m >= {h_on['required_depth_m']} m; no fail on "
      "R-UKC / R-ZONE / R-BUF / R-WIND-01)", not hard and h_on["min_depth_m"] >= h_on["required_depth_m"], hard)
check("... no step 3 timing note: the route choice saw the arrival-time weather", rep_on["timing_note"] is None)
ship_line = both(FIELD, trip=KIEL_FEHMARN, **SHIP13)[0]["path"]
ship_head = side_field(ship_line, [(0, 20.0), (3, 0.0)])
for name, fld, vessel, kw in (("fixture weather", FIELD, "coaster 10 kn", COASTER),
                              ("head wind on the line", head_field, "coaster 10 kn", COASTER),
                              ("fixture weather", FIELD, "large ship 13 kn, Kiel Bay -> Fehmarn Belt",
                               dict(SHIP13, trip=KIEL_FEHMARN)),
                              ("head wind on the line", ship_head, "large ship 13 kn, Kiel Bay -> Fehmarn Belt",
                               dict(SHIP13, trip=KIEL_FEHMARN))):
    if True:
        o, n = both(fld, **kw)
        check(f"never worse ({name}, {vessel}): fastest ETA {n['eta_hours']} h <= flag-off ETA {o['eta_hours']} h "
              f"(+0.5 min), route_mode {n['route_mode']}", n["eta_hours"] <= o["eta_hours"] + 0.5 / 60)
for vessel, fld, kw in (("sailboat", head_field, dict(speed_kn=6, draft_m=2.0)),
                        ("large ship 14 kn (outside Kwon's range)", ship_head,
                         dict(speed_kn=14, draft_m=12.5, hull=LARGE_HULL, trip=KIEL_FEHMARN))):
    o, n = both(fld, **kw)
    check(f"{vessel}, flag on: identical to flag off", o == n and "route_mode" not in n)

late_field = side_field(line, [(0, 20.0), (3, 0.0)])
rw.get_field = lambda points: late
try:
    t_on = routing.route(*A, *B, weather="show", departure=DEPARTURE, time_routing=True, **COASTER)
finally:
    rw.get_field = original_get
check("the step 3 timing-note weather with the flag on: no timing note (time_routing true)",
      t_on["weather"]["time_routing"] and rule_checker.check_route(t_on)["timing_note"] is None)
wide = side_field(line, [(0, 20.0)] + [(k, 20.0 - 1.6 * k) for k in range(1, 13)])   # head wind fading over 12 km
w_off, w_on = both(wide, **COASTER)
wf = w_on["weather"]["fastest"]
check(f"head wind fading over 12 km (wider than the {routing.TIME_CORRIDOR_KM:g} km corridor): corridor_limited "
      f"and the note ({w_on['route_mode']}, saves {wf['saves_min']} min)",
      wf["corridor_limited"] and "a faster route further away may exist" in w_on["weather"]["note"])
rw.get_field = lambda points: head_field
try:
    e = routing.explain(*A, *B, weather="show", departure=DEPARTURE, time_routing=True, **COASTER)
finally:
    rw.get_field = original_get
trow = e["detour"][-1]
buffers = next(row for row in e["detour"] if row["step"].startswith("+ safety buffers"))
check(f"explain(): a breakdown row '{trow['step']}' {trow['extra_text']} ({trow.get('reason')}); the buffer "
      f"step is by distance ({buffers['distance_km']} km = flag-off {h_off['distance_km']} km)",
      trow["step"].startswith("+ time-optimal (wind") and "min earlier" in trow["reason"]
      and abs(buffers["distance_km"] - h_off["distance_km"]) < 0.05)

print("\n=== status at the limits (wind > Bft 6, waves > 1.5 m = too rough) ===")
for args, expected in [((4, 0.9), "green"), ((5, None), "yellow"), ((4, 1.0), "yellow"), ((6, 1.5), "yellow"),
                       ((7, None), "red"), ((4, 1.6), "red"), ((5, 0.5, 4), "red")]:
    check(f"status{args} = {expected}", rw.status(*args) == expected, rw.status(*args))

# --- 3. Dummy mode --------------------------------------------------------------------
print("\n=== dummy mode ===")
saved = tools.DATA_SOURCE
tools.DATA_SOURCE = "dummy"
try:
    d = rw.dummy_field([(54.5, 10.6), (54.45, 10.9)])
finally:
    tools.DATA_SOURCE = saved
check("dummy: wind from the dummy forecast, no gusts or waves",
      d.gust_ms is None and d.waves_m is None and np.isfinite(d.wind_ms).all() and "wind only" in d.note)
check(f"dummy: a direction for every point and hour, in [0, 360), no NaN ({d.wind_dir_deg.shape})",
      d.wind_dir_deg is not None and d.wind_dir_deg.shape == d.wind_ms.shape and np.isfinite(d.wind_dir_deg).all()
      and ((d.wind_dir_deg >= 0) & (d.wind_dir_deg < 360)).all())
tools.DATA_SOURCE = "dummy"
try:
    run = tools._load_forecast_json()
    station = next(s["id"] for s in run["stations"] if s["status"] == "OK")
    at = tools._station_coords()[station]
    on = rw.dummy_field([(at["lat"], at["lon"])])
    own = tools._forecast_station_wind_uv(station, len(run["forecast"]["daily"]))["wind_dir_deg"].to_numpy()
finally:
    tools.DATA_SOURCE = saved
check(f"dummy: on top of station {station} (weight 1) the direction is that station's u / v forecast",
      np.allclose(on.wind_dir_deg[0], own))
check("u / v -> direction: wind from 270° (moving east, u = +10) and from 0° (moving south, v = -10)",
      float(tools._direction_from_uv(10, 0)) == 270.0 and float(tools._direction_from_uv(0, -10)) == 0.0)
check("u / v -> direction round trip for every 15°",
      all(abs(float(tools._direction_from_uv(-10 * math.sin(math.radians(t)), -10 * math.cos(math.radians(t)))) - t) < 1e-9
          for t in range(0, 360, 15)))
check("dummy: the waves rule is skipped", rw.status(5, None) == "yellow" and rw.status(4, None) == "green")

# --- 4. A rough leg changes the weather-aware route --------------------------------------
print("\n=== a rough leg changes the weather-aware route ===")
calm = fixture_field()
calm.wind_ms[:] = 5.0                                   # Bft 3 everywhere ...
calm.waves_m[:] = 0.3
# ... except one place on the shortest route: Bft 8 and 2 m waves at every hour.
short = routing.route(*A, *B, weather="off")
mid = short["path"][len(short["path"]) // 2]
p = calm.nearest([mid[0]], [mid[1]])[0]
calm.wind_ms[p, :] = 19.0
calm.waves_m[p, :] = 2.0
rw.get_field = lambda points: calm
try:
    shortest = routing.route(*A, *B, weather="show", departure=DEPARTURE)
    aware = routing.route(*A, *B, weather="aware", departure=DEPARTURE)
    e = routing.explain(*A, *B, weather="aware", departure=DEPARTURE)
finally:
    rw.get_field = original_get
check(f"the shortest route has rough legs ({shortest['weather']['rough_count']})", shortest["weather"]["rough_count"] > 0)
check(f"the weather-aware route has fewer ({aware['weather']['rough_count']})",
      aware["weather"]["rough_count"] < shortest["weather"]["rough_count"])
check(f"... on a different, longer path ({aware['distance_km']} vs {shortest['distance_km']} km)",
      aware["path"] != shortest["path"] and aware["distance_km"] > shortest["distance_km"])
check("... and keeps every other rule (no land, depth >= 3 m, no closed zone)",
      aware["min_depth_m"] >= 3.0 and aware["zones_crossed"] == [] and aware["min_zone_distance_km"] >= 0.5)
check(f"the comparison is returned ({aware['weather']['shortest']['distance_km']} km, "
      f"{aware['weather']['shortest']['rough_count']} rough legs)",
      aware["weather"]["shortest"]["rough_count"] == shortest["weather"]["rough_count"])
wrow = e["detour"][-1]
check(f"the breakdown has the weather step: {wrow['step']} {wrow['extra_text']} ({wrow.get('reason', '')[:80]}…)",
      wrow["step"].startswith("+ weather") and "rough leg" in wrow.get("reason", ""))

rw.get_field = lambda points: fixture_field()
try:
    same = routing.route(*A, *B, weather="aware", departure=DEPARTURE, wind_limit_bft=12, waves_limit_m=9)
finally:
    rw.get_field = original_get
check("nothing rough: the weather-aware route is the shortest route",
      same["path"] == short["path"] and same["weather"]["rough_count"] == 0)

# --- 5. Errors, cache ------------------------------------------------------------------
print("\n=== departure outside the forecast, cache ===")
rw.get_field = lambda points: FIELD
try:
    after = routing.route(*A, *B, weather="show", departure=FIELD.times[-1] + pd.Timedelta(days=2))
    check("departure after the forecast: a route, every leg in no_forecast_legs (no weather)",
          not after["weather"]["legs"] and after["weather"]["no_forecast_legs"]
          and all(g["status"] == "none" for g in after["weather"]["no_forecast_legs"]))
    try:
        routing.route(*A, *B, weather="show", departure=FIELD.times[0] - pd.Timedelta(days=1))
        check("departure before the forecast: error", False, "no error")
    except routing.RouteError as exc:
        check(f"departure before the forecast: clear error ({str(exc)[:70]}…)", "outside the forecast" in str(exc))
    try:
        rw.legs_along(after["path"], FIELD.times[-1] + pd.Timedelta(days=2), 6, FIELD)
        check("legs_along (all legs needed): error past the forecast", False, "no error")
    except rw.RouteWeatherError as exc:
        check("legs_along (all legs needed): error past the forecast", "outside the forecast" in str(exc))
finally:
    rw.get_field = original_get


class FakeHttp:
    def __init__(self):
        self.calls = 0

    def __call__(self, url, params, timeout):
        self.calls += 1
        n = len(params["latitude"].split(","))
        return (FIX["forecast"] if url == rw.FORECAST_URL else FIX["marine"])[:n]


saved_dir, saved_http = tools.DATA_DIR, real_data.http_get
tmp = Path(tempfile.mkdtemp())
tools.DATA_DIR = tmp
real_data.http_get = http = FakeHttp()
try:
    pts = [tuple(p) for p in FIX["points"]]
    now = pd.Timestamp(FIX["fetched_at"])
    first = rw.fetch_real(pts, now=now)
    check(f"one batched request per API for {len(pts)} points ({http.calls} requests)", http.calls == 2)
    again = rw.fetch_real(pts, now=now + pd.Timedelta(minutes=30))
    check("cached: no second request within 60 min", http.calls == 2 and np.allclose(first.wind_ms, again.wind_ms))
    check("the cached field has the direction", again.wind_dir_deg is not None)
    # An answer cached before the direction was fetched counts as stale: fetched again.
    path = rw._cache_path([(round(a, 2), round(b, 2)) for a, b in pts])
    old = json.loads(path.read_text(encoding="utf-8"))
    for f in old["forecast"]:
        f["hourly"].pop("wind_direction_10m", None)
    path.write_text(json.dumps(old), encoding="utf-8")
    refreshed = rw.fetch_real(pts, now=now + pd.Timedelta(minutes=31))
    check("an old cached answer without direction is fetched again (not used as it is)",
          http.calls == 4 and refreshed.wind_dir_deg is not None)
    path.write_text(json.dumps(old), encoding="utf-8")

    def failing(url, params, timeout):
        raise OSError("network down")
    real_data.http_get = failing
    fallback = rw.fetch_real(pts, now=now + pd.Timedelta(minutes=32))
    fb_legs, _ = rw.legs_split(r["path"], DEPARTURE, 6, fallback)
    check("... and if that refresh fails: the old answer, direction None, legs without β / V_rel",
          fallback.wind_dir_deg is None and "refresh failed" in (fallback.note or "")
          and all(g["beta_deg"] is None and g["v_rel_ms"] is None for g in fb_legs) and fb_legs)
finally:
    tools.DATA_DIR, real_data.http_get = saved_dir, saved_http
    shutil.rmtree(tmp)

print(f"\n{'all passed' if not failures else f'{failures} FAILED'}")
