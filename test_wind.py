"""Unit tests for the wind/ package (pure functions, offline, no data files).

Step 1 (docs/wind_resistance_plan.md): heading, β (true-wind angle to the bow) and the
apparent wind V_rel per leg.
Step 2: the estimated speed loss (wind/speed_loss.py). Kwon (2008) as published in the JMSE 2025
paper (docs/wind_resistance_plan.md, "Sources"): Equation (1) ΔV/V = C_β·C_U·C_Form, Equation (2)
Fn = V/√(gL), Table 2 (C_β), Table 3 (C_U), Table 4 (C_Form). The pinned values are hand-computed
from those tables (the formula is next to each), and the profile results come from the sanity
table of decision 10.

Step 3: the wind-adjusted ETA (wind/eta.py): legs walked in order, weather looked up at each
leg's start time, time = length / V_eff; calm speed where there is no estimate.

Run:  python test_wind.py
"""
import math
import sys

from wind import apparent_wind as aw
from wind import eta
from wind import speed_loss as sl
from datetime import datetime, timedelta, timezone

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"   -> {detail}"))
    failures += 0 if ok else 1


def close(a, b, tol=0.05):
    return abs(a - b) <= tol


print("=== apparent_wind.py: β and V_rel (wind 15 kn, boat 12 kn) ===")
speed, angle = aw.v_rel(12, 0, 15, 0)
check(f"head wind: heading 0°, wind from 0° -> β 0, V_rel 15 + 12 = {speed:.1f} kn",
      aw.beta_deg(0, 0) == 0 and close(speed, 27.0) and close(angle, 0), (speed, angle))
speed, angle = aw.v_rel(12, 0, 15, 180)
check(f"tail wind: wind from 180° -> β 180, V_rel 15 - 12 = {speed:.1f} kn",
      aw.beta_deg(0, 180) == 180 and close(speed, 3.0) and close(angle, 180), (speed, angle))
speed, angle = aw.v_rel(12, 0, 15, 90)
check(f"beam wind: wind from 90° -> β 90, V_rel √(15² + 12²) = {speed:.2f} kn (≈ 19.2)",
      aw.beta_deg(0, 90) == 90 and close(speed, math.sqrt(15 ** 2 + 12 ** 2), 1e-9) and close(speed, 19.2), speed)
check("beam wind from port and starboard: the same β and V_rel",
      aw.beta_deg(0, 270) == aw.beta_deg(0, 90) and close(aw.v_rel(12, 0, 15, 270)[0], aw.v_rel(12, 0, 15, 90)[0], 1e-9))
check("wrap-around: heading 350°, wind from 10° -> β 20°", close(aw.beta_deg(350, 10), 20, 1e-9), aw.beta_deg(350, 10))
check("wrap-around: heading 10°, wind from 350° -> β 20°", close(aw.beta_deg(10, 350), 20, 1e-9), aw.beta_deg(10, 350))
check("convention: heading 270°, wind from 270° -> β 0° (head wind)", aw.beta_deg(270, 270) == 0)
check("heading 270°, wind from 270° (15 kn, boat 12 kn) -> V_rel 27 kn", close(aw.v_rel(12, 270, 15, 270)[0], 27.0))
check("heading 270°, wind from 90° -> β 180° (from astern)", aw.beta_deg(270, 90) == 180)
check("no wind: V_rel = the boat's speed, from ahead", aw.v_rel(12, 45, 0, 0) == (12.0, 0.0))
speed, angle = aw.v_rel(0, 0, 15, 120)
check("boat stopped: V_rel = the wind, apparent angle = β", close(speed, 15) and close(angle, aw.beta_deg(0, 120), 1e-6))
check("nothing moving: V_rel 0", aw.v_rel(0, 0, 0, 0) == (0.0, 0.0))
check("1 kn = 1852 / 3600 m/s", close(aw.KN_TO_MS, 0.514444, 1e-6))

print("\n=== headings (Kiel Bay latitude) ===")
check("a leg due north: 0°", close(aw.heading_deg(54.4, 10.5, 54.5, 10.5), 0, 1e-9))
check("a leg due east: 90°", close(aw.heading_deg(54.4, 10.5, 54.4, 10.6), 90, 1e-9))
check("a leg due west: 270°", close(aw.heading_deg(54.4, 10.6, 54.4, 10.5), 270, 1e-9))
check("a leg due south: 180°", close(aw.heading_deg(54.5, 10.5, 54.4, 10.5), 180, 1e-9))
ne = aw.heading_deg(54.4, 10.5, 54.4 + 0.1, 10.5 + 0.1 / math.cos(math.radians(54.45)))
check(f"equal km north and east: 45° ({ne:.2f}°)", close(ne, 45, 0.1))

print("\n=== labels (head / bow / beam / quarter / tail) ===")
cases = [(0, "head"), (29.9, "head"), (30, "bow"), (59.9, "bow"), (60, "beam"), (90, "beam"), (120, "beam"),
         (120.1, "quarter"), (150, "quarter"), (150.1, "tail"), (180, "tail")]
wrong = [(b, aw.relative_label(b), want) for b, want in cases if aw.relative_label(b) != want]
check("sector boundaries: head < 30 ≤ bow < 60 ≤ beam ≤ 120 < quarter ≤ 150 < tail", not wrong, wrong)

print("\n=== leg_wind(): the four fields per leg ===")
leg = {"leg": 1, "coords": [[54.4, 10.6], [54.4, 10.55], [54.4, 10.5]], "wind_ms": 8.0, "wind_dir_deg": 270}
legs = [leg, {**leg, "leg": 2, "wind_dir_deg": None}]
out = aw.leg_wind(legs, 6 * aw.KN_TO_MS)
g, none = out
check("the input legs are not changed (new dicts)", "beta_deg" not in leg and out[0] is not leg)
check(f"a leg heading west with wind from 270°: heading 270, β 0, head ({g['heading_deg']}, {g['beta_deg']}, {g['relative_wind']})",
      g["heading_deg"] == 270 and g["beta_deg"] == 0 and g["relative_wind"] == "head")
check(f"V_rel = wind + boat speed in m/s ({g['v_rel_ms']} = 8.0 + 6 kn)", g["v_rel_ms"] == round(8.0 + 6 * aw.KN_TO_MS, 1))
check("the heading uses the leg's first and last point", g["heading_deg"] == round(aw.heading_deg(54.4, 10.6, 54.4, 10.5)))
check("no direction known: β, V_rel and the label are None (the heading is still given)",
      none["beta_deg"] is None and none["v_rel_ms"] is None and none["relative_wind"] is None and none["heading_deg"] == 270)
check("the other fields are kept", all(g[k] == leg[k] for k in ("leg", "coords", "wind_ms", "wind_dir_deg")))

# --- Step 2: speed_loss.py ----------------------------------------------------------------------
COASTER = {"speed_loss_model": "kwon", "length_m": 88, "beam_m": 13.5, "block_coefficient": 0.75, "load_condition": "laden"}
LARGE = {"speed_loss_model": "kwon", "length_m": 225, "beam_m": 32.3, "block_coefficient": 0.82, "load_condition": "laden"}
HEAD, BOW, BEAM, FOLLOWING = 0, 45, 90, 180

print("\n=== C_β (JMSE 2025, Table 2 gives 2·C_β; divided by 2) ===")
want = {  # (BN, β): value                         formula
    (3, HEAD): 1.0, (6, HEAD): 1.0, (8, HEAD): 1.0,                                    # 2 / 2
    (3, BOW): 0.835, (6, BOW): 0.79, (8, BOW): 0.61,                                   # (1.7 − 0.03(BN−4)²)/2
    (3, BEAM): 0.18, (6, BEAM): 0.45, (8, BEAM): 0.33,                                 # (0.9 − 0.06(BN−6)²)/2
    (3, FOLLOWING): -0.175, (6, FOLLOWING): 0.14, (8, FOLLOWING): 0.2,                 # (0.4 − 0.03(BN−8)²)/2
}
wrong = [(k, sl.c_beta(*k), v) for k, v in want.items() if not close(sl.c_beta(*k), v, 1e-9)]
check("every sector at BN 3, 6 and 8 matches Table 2 / 2", not wrong, wrong)
cases = [(0, "head"), (29.9, "head"), (30, "bow"), (59.9, "bow"), (60, "beam"), (150, "beam"),
         (150.1, "following"), (180, "following")]
wrong = [(b, sl.kwon_sector(b), w) for b, w in cases if sl.kwon_sector(b) != w]
check("Kwon's sectors: head < 30 ≤ bow < 60 ≤ beam ≤ 150 < following", not wrong, wrong)

print("\n=== C_U (JMSE 2025, Table 3) at Fn 0.15 (Fn² = 0.0225) ===")
want = {  # (C_B, load): value      a + b·Fn + c·Fn²
    (0.55, "laden"): 1.3235,        # 1.7 − 1.4·0.15 − 7.4·0.0225
    (0.60, "laden"): 1.60675,       # 2.2 − 2.5·0.15 − 9.7·0.0225
    (0.65, "laden"): 1.784,         # 2.6 − 3.7·0.15 − 11.6·0.0225
    (0.70, "laden"): 2.026,         # 3.1 − 5.3·0.15 − 12.4·0.0225
    (0.75, "laden"): 0.59625,       # 2.4 − 10.6·0.15 − 9.5·0.0225
    (0.80, "laden"): 0.29525,       # 2.6 − 13.1·0.15 − 15.1·0.0225
    (0.85, "laden"): -0.335,        # 3.1 − 18.7·0.15 − 28.0·0.0225
    (0.75, "ballast"): 0.42125,     # 2.6 − 12.5·0.15 − 13.5·0.0225
    (0.80, "ballast"): 0.069,       # 3.0 − 16.3·0.15 − 21.6·0.0225
    (0.85, "ballast"): -0.4505,     # 3.4 − 20.9·0.15 − 31.8·0.0225
}
wrong = [(k, sl.c_u(k[0], 0.15, k[1]), v) for k, v in want.items() if not close(sl.c_u(k[0], 0.15, k[1]), v, 1e-9)]
check("each row of Table 3 at Fn 0.15", not wrong, wrong)
mid = sl.c_u(0.82, 0.15, "laden")
check(f"C_B 0.82 is interpolated 40 % of the way from the 0.80 to the 0.85 row ({mid:.5f})",
      close(mid, 0.29525 + 0.4 * (-0.335 - 0.29525), 1e-9))
check("at a row C_B gives that row's value", close(sl.c_u(0.80, 0.15, "laden"), 0.29525, 1e-12))
check("outside the table: None (C_B 0.50 / 0.90, ballast 0.70, unknown load condition)",
      sl.c_u(0.50, 0.15) is None and sl.c_u(0.90, 0.15) is None and sl.c_u(0.70, 0.15, "ballast") is None
      and sl.c_u(0.75, 0.15, "container") is None)

print("\n=== C_Form (JMSE 2025, Table 4), ∇ 4 900.5 m³ ===")
want = {  # (BN, load): value          k·BN + BN^6.5 / (2.7·∇^(2/3)), k = 0.5 laden, 0.7 ballast
    (5, "laden"): 47.35192, (5, "ballast"): 48.35192, (8, "laden"): 955.83329, (8, "ballast"): 957.43329}
wrong = [(k, sl.c_form(k[0], 4900.5, {"load_condition": k[1]}), v) for k, v in want.items()
         if not close(sl.c_form(k[0], 4900.5, {"load_condition": k[1]}), v, 1e-4)]
check("laden and ballast at BN 5 and 8", not wrong, wrong)
check("c_form() reads load_condition from the profile: ballast > laden at the same BN and ∇",
      sl.c_form(6, 4900.5, {"load_condition": "ballast"}) > sl.c_form(6, 4900.5, {"load_condition": "laden"}))
check("no load_condition: laden", sl.c_form(6, 4900.5, {}) == sl.c_form(6, 4900.5, {"load_condition": "laden"}))

print("\n=== Fn (JMSE 2025, Equation (2)) and ∇ = C_B·L·B·T (decision 7) ===")
check(f"Fn: coaster 10 kn, L 88 m = 10·1852/3600 / √(9.81·88) = {sl.froude_number(10 * sl.KN_TO_MS, 88):.4f} (0.1751)",
      close(sl.froude_number(10 * sl.KN_TO_MS, 88), (10 * 1852 / 3600) / math.sqrt(9.81 * 88), 1e-12)
      and close(sl.froude_number(10 * sl.KN_TO_MS, 88), 0.1751, 1e-4))
check("∇ coaster at its draft: 0.75·88·13.5·5.5 = 4 900.5 m³", close(sl.displacement_m3(0.75, 88, 13.5, 5.5), 4900.5, 1e-9))
check("∇ at a draft of 4.5 m (changed in the Route tab): 4 009.5 m³", close(sl.displacement_m3(0.75, 88, 13.5, 4.5), 4009.5, 1e-9))

print("\n=== speed_loss(): pinned from the decision 10 sanity table ===")
r = sl.speed_loss(6, HEAD, 10, 5.5, COASTER)
check(f"coaster 10 kn, BN 6 head: {r['loss_pct']} % (37.85), V_eff {r['v_eff_kn']} kn = 10·(1 − 0.3785)",
      r["status"] == "estimated" and r["loss_pct"] == 37.85 and close(r["v_eff_kn"], 10 * (1 - 0.3785), 0.01)
      and not r["capped"], r)
check("the parts: C_β 1.0, C_U 0.2528, ∇ 4 900.5, Fn 0.1751",
      r["detail"]["c_beta"] == 1.0 and r["detail"]["c_u"] == 0.2528 and r["detail"]["displacement_m3"] == 4900.5
      and r["detail"]["fn"] == 0.1751, r["detail"])
r = sl.speed_loss(8, HEAD, 10, 5.5, COASTER)
check(f"coaster 10 kn, BN 8 head: Kwon 241.64 % -> capped at 50 % (decision 5), V_eff 5 kn",
      r["detail"]["kwon_pct"] == 241.64 and r["loss_pct"] == 50.0 and r["capped"] and r["v_eff_kn"] == 5.0, r)
r = sl.speed_loss(3, FOLLOWING, 10, 5.5, COASTER)
check("coaster 10 kn, BN 3 following: Kwon −0.14 % -> 0 % (never a speed gain), not capped",
      r["detail"]["kwon_pct"] == -0.14 and r["loss_pct"] == 0.0 and not r["capped"] and r["v_eff_kn"] == 10.0, r)
r = sl.speed_loss(7, BEAM, 10, 5.5, COASTER)
check(f"coaster 10 kn, BN 7 beam: {r['loss_pct']} % (42.80, between the limits: unchanged)",
      r["loss_pct"] == 42.8 and r["detail"]["kwon_pct"] == 42.8 and not r["capped"], r)
r8, r6 = sl.speed_loss(8, HEAD, 13, 12.5, LARGE), sl.speed_loss(6, HEAD, 13, 12.5, LARGE)
check(f"large ship 13 kn, BN 8 head: {r8['loss_pct']} % (32.75); BN 6 head: {r6['loss_pct']} % (5.54)",
      r8["loss_pct"] == 32.75 and r6["loss_pct"] == 5.54, (r8, r6))
r = sl.speed_loss(6, HEAD, 14, 12.5, LARGE)
check(f"large ship 14 kn: outside Kwon's range (C_U ≤ 0, decision 8): {r['reason']}",
      r["status"] == "outside_range" and r["loss_pct"] is None and r["v_eff_kn"] is None and "C_U ≤ 0" in r["reason"], r)

print("\n=== speed_loss(): general behaviour ===")
check("BN 0: zero loss for every β", all(sl.speed_loss(0, b, 10, 5.5, COASTER)["loss_pct"] == 0.0 for b in range(0, 181, 15)))
head = [sl.speed_loss(bn, HEAD, 10, 5.5, COASTER)["detail"]["kwon_pct"] for bn in range(1, 9)]
check("head sea: the loss grows with BN", all(a < b for a, b in zip(head, head[1:])), head)
small, big = sl.speed_loss(6, HEAD, 10, 5.5, COASTER), sl.speed_loss(6, HEAD, 10, 8.0, COASTER)
check(f"a larger ∇ loses less (draft 5.5 m: {small['loss_pct']} %, 8.0 m: {big['loss_pct']} %)",
      big["loss_pct"] < small["loss_pct"])

print("\n=== outside Kwon's range (decisions 8 and 9): no estimate, with the reason ===")
def outside(profile, speed_kn, words):
    r = sl.speed_loss(6, HEAD, speed_kn, 5.5, {**COASTER, **profile})
    return r["status"] == "outside_range" and r["model"] == "kwon" and r["loss_pct"] is None and words in r["reason"]
L_FN = lambda fn, length=88: fn * math.sqrt(9.81 * length) / sl.KN_TO_MS     # the speed in kn for that Fn
check("C_U ≤ 0: C_B 0.85 laden at Fn 0.15", outside({"block_coefficient": 0.85}, L_FN(0.15), "C_U ≤ 0"))
check("a ballast C_B of 0.70", outside({"block_coefficient": 0.70, "load_condition": "ballast"}, 10, "not in Kwon's table"))
check("C_B 0.50 and 0.90", outside({"block_coefficient": 0.50}, 10, "C_B 0.50") and outside({"block_coefficient": 0.90}, 10, "C_B 0.90"))
check("Fn 0.04 and Fn 0.31 (validity 0.05–0.30)",
      outside({}, L_FN(0.04), "Fn 0.040 is outside") and outside({}, L_FN(0.31), "Fn 0.310 is outside"))
check("Fn 0.05 is still inside (C_B 0.70 laden)", sl.speed_loss(6, HEAD, L_FN(0.0501), 5.5, {**COASTER, "block_coefficient": 0.70})["status"] == "estimated")

print("\n=== the interface: speed_loss() picks the model; every result has the same keys ===")
for prof in (None, {}, {"speed_loss_model": "none"}, {**COASTER, "speed_loss_model": "stawave2"}):
    r = sl.speed_loss(6, HEAD, 10, 5.5, prof)
    check(f"profile {prof and prof.get('speed_loss_model')!r}: not modelled, model 'none'",
          r["status"] == "not_modelled" and r["model"] == "none" and r["loss_pct"] is None
          and r["reason"] == "Wind effect not modelled for this vessel.", r)
results = [sl.speed_loss(6, HEAD, 10, 5.5, COASTER), sl.speed_loss(6, HEAD, 14, 12.5, LARGE), sl.speed_loss(6, HEAD, 10, 5.5, None)]
check("every result has the same keys", all(tuple(r) == sl.RESULT_KEYS for r in results))
check("an estimate carries model 'kwon' and the label 'estimated (Kwon 2008)'",
      results[0]["model"] == "kwon" and results[0]["label"] == "estimated (Kwon 2008)" and "estimated" in results[0]["label"])
calls = []
sl.MODELS["fake"] = lambda *a: calls.append(a) or sl.result("estimated", "fake", "estimated (fake)", loss_pct=1.0, v_eff_kn=9.9)
try:
    r = sl.speed_loss(6, HEAD, 10, 5.5, {"speed_loss_model": "fake"})
    check("a model registered in MODELS is called with the same arguments (the model can be swapped)",
          r["model"] == "fake" and calls == [(6, HEAD, 10, 5.5, {"speed_loss_model": "fake"})], (r, calls))
finally:
    del sl.MODELS["fake"]

# --- Step 3: eta.py ----------------------------------------------------------------------------
print("\n=== eta.py: leg times and the wind-adjusted ETA (coaster 10 kn, legs due east) ===")
DEP = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)
KM_PER_DEG_LON = 111.32 * math.cos(math.radians(54.4))


def east_legs(n=10, km=3.0):
    """n legs of `km` due east along 54.4° N (heading 90°)."""
    out = []
    for k in range(n):
        a, b = k * km, (k + 1) * km
        lon_a, lon_b = 10.5 + a / KM_PER_DEG_LON, 10.5 + b / KM_PER_DEG_LON
        out.append({"leg": k + 1, "from_km": a, "to_km": b, "coords": [[54.4, lon_a], [54.4, lon_b]],
                    "lat": 54.4, "lon": (lon_a + lon_b) / 2})
    return out


def steady(bn, wind_from):
    return lambda lat, lon, when: {"wind_ms": 2.0 * bn, "wind_dir_deg": wind_from, "bn": bn}


LEGS = east_legs()
CALM_H = 30.0 / (10 * 1.852)
calm = eta.leg_times(LEGS, DEP, 10, 5.5, COASTER, steady(0, 90))
check(f"calm (BN 0): ETA = calm ETA exactly ({calm['eta_hours']} h = 30 km / 18.52 km/h)",
      calm["eta_hours"] == calm["calm_eta_hours"] and close(calm["calm_eta_hours"], CALM_H, 1e-12)
      and calm["wind_delay_min"] == 0.0 and calm["basis"] == "estimated")
none = eta.leg_times(LEGS, DEP, 6, 2.0, {"speed_loss_model": "none"}, steady(6, 90))
check("model none (sailboat): constant-speed times, ETA = calm, wind delay None (not 0), every leg calm_speed",
      none["eta_hours"] == none["calm_eta_hours"] and none["wind_delay_min"] is None and none["basis"] == "calm"
      and all(g["timing"] == "calm_speed" and close(g["start_h"], g["from_km"] / (6 * 1.852), 1e-12) for g in none["legs"])
      and none["reason"] == "Wind effect not modelled for this vessel.")
out = eta.leg_times(LEGS, DEP, 14, 12.5, LARGE, steady(6, 90))
check(f"outside Kwon's range (large ship 14 kn): ETA = calm exactly, delay None, reason given ({out['reason'][:40]}…)",
      out["eta_hours"] == out["calm_eta_hours"] and out["wind_delay_min"] is None
      and all(g["timing"] == "calm_speed" and g["loss_status"] == "outside_range" for g in out["legs"]))
head = eta.leg_times(LEGS, DEP, 10, 5.5, COASTER, steady(6, 90))
follow = eta.leg_times(LEGS, DEP, 10, 5.5, COASTER, steady(6, 270))
check(f"steady head wind BN 6: ETA {head['eta_hours']:.3f} h > calm {CALM_H:.3f} h (delay {head['wind_delay_min']} min)",
      head["eta_hours"] > head["calm_eta_hours"] and all(g["beta_deg"] == 0 for g in head["legs"]))
check(f"following wind: less delay ({follow['wind_delay_min']} min) than head wind ({head['wind_delay_min']} min)",
      follow["wind_delay_min"] < head["wind_delay_min"])
check("head wind BN 6: each leg = 3 km / (10 kn · (1 − 37.85 %)) (sanity table)",
      all(close(g["duration_h"], 3.0 / (sl.speed_loss(6, 0, 10, 5.5, COASTER)["v_eff_kn"] * 1.852), 1e-12) for g in head["legs"]))
check("the durations add up to the ETA", close(sum(g["duration_h"] for g in head["legs"]), head["eta_hours"], 1e-9))
gaps = [g["leg"] for g, n in zip(head["legs"], head["legs"][1:])
        if abs(n["start"] - (g["start"] + timedelta(hours=g["duration_h"]))) > timedelta(milliseconds=1)]
check("each leg starts when the one before ends (no gaps), the first at the departure",
      not gaps and head["legs"][0]["start"] == DEP
      and abs(head["arrival"] - DEP - timedelta(hours=head["eta_hours"])) <= timedelta(milliseconds=1), gaps)
check("time = start + duration / 2",
      all(abs(g["time"] - g["start"] - timedelta(hours=g["duration_h"] / 2)) <= timedelta(milliseconds=1) for g in head["legs"]))
check(f"delay_min(): (2.5 h − 2.0 h) · 60 = {eta.delay_min(2.5, 2.0)} min", eta.delay_min(2.5, 2.0) == 30.0)

print("\n=== eta.py: time dependence, forecast end, cap ===")
seen = []


def after_noon(lat, lon, when):
    seen.append(when)
    return {"wind_ms": 12.0, "wind_dir_deg": 90, "bn": 6} if when.hour >= 12 else {"wind_ms": 0.0, "wind_dir_deg": 90, "bn": 0}


DEP11 = datetime(2026, 12, 16, 11, 20, tzinfo=timezone.utc)
td = eta.leg_times(LEGS, DEP11, 10, 5.5, COASTER, after_noon)
early = [g for g in td["legs"] if g["start"].hour < 12]
late_ = [g for g in td["legs"] if g["start"].hour >= 12]
check(f"strong wind only after 12:00 (departure 11:20): legs {[g['leg'] for g in early]} keep V0, "
      f"legs {[g['leg'] for g in late_]} slow down",
      early and late_ and all(g["extra_min"] == 0 and g["loss_pct"] == 0 for g in early)
      and all(g["extra_min"] > 0 for g in late_))
check("the weather is looked up at each leg's START time (in order)", seen == [g["start"] for g in td["legs"]])
slow_first = eta.leg_times(LEGS, DEP11, 10, 5.5, COASTER, lambda la, lo, w: steady(6, 90)(la, lo, w))
check("a slow leg pushes the later legs later: with wind from the start, leg 5 starts later",
      slow_first["legs"][4]["start"] > td["legs"][4]["start"])
END = DEP + timedelta(minutes=40)
fe = eta.leg_times(LEGS, DEP, 10, 5.5, COASTER,
                   lambda la, lo, w: None if w > END else {"wind_ms": 12.0, "wind_dir_deg": 90, "bn": 6})
beyond = [g for g in fe["legs"] if not g["forecast"]]
check(f"after the end of the forecast: legs {[g['leg'] for g in beyond]} keep V0, status no_forecast, calm_speed",
      beyond and all(g["loss_status"] == "no_forecast" and g["timing"] == "calm_speed" and g["extra_min"] == 0
                     and close(g["duration_h"], 3.0 / 18.52, 1e-12) for g in beyond))
nd = eta.leg_times(LEGS[:2], DEP, 10, 5.5, COASTER, lambda la, lo, w: {"wind_ms": 12.0, "wind_dir_deg": None, "bn": 6})
check("no wind direction: V0, status no_direction, delay None",
      all(g["loss_status"] == "no_direction" and g["timing"] == "calm_speed" for g in nd["legs"]) and nd["wind_delay_min"] is None)
cap = eta.leg_times(LEGS[:3], DEP, 10, 5.5, COASTER, steady(8, 90))
check("BN 8 head: the capped legs keep capped: true and use 50 % (V_eff 5 kn)",
      all(g["capped"] and g["v_eff_kn"] == 5.0 and close(g["duration_h"], 3.0 / (5 * 1.852), 1e-12) for g in cap["legs"]))
check("the input legs are not changed", "start" not in LEGS[0] and "timing" not in LEGS[0])

# --- Step 4: time-dependent routing (wind/time_routing.py), small synthetic grids ----------------
print("\n=== time_routing.py: fastest_cells on a small grid (1 km squares, coaster 10 kn) ===")
import numpy as np                                                                  # noqa: E402
from scipy.sparse import csr_matrix                                                 # noqa: E402
from scipy.sparse.csgraph import dijkstra                                           # noqa: E402
from wind import time_routing as tr                                                 # noqa: E402

ROWS, COLS, CELL = 3, 5, 1.0
V0, DRAFT = 10, 5.5


def grid_graph(blocked=(), penalty=(), factor=10.0):
    """8-neighbour steps between free squares; weight = km (x (1 + factor) INTO a penalty square,
    like routing._plan)."""
    src, dst, w = [], [], []
    for r in range(ROWS):
        for c in range(COLS):
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    rr, cc = r + dr, c + dc
                    if (dr or dc) and 0 <= rr < ROWS and 0 <= cc < COLS and (r, c) not in blocked and (rr, cc) not in blocked:
                        km = CELL * math.hypot(dr, dc)
                        src.append(r * COLS + c)
                        dst.append(rr * COLS + cc)
                        w.append(km * (1 + factor * ((rr, cc) in penalty)))
    return csr_matrix((w, (src, dst)), shape=(ROWS * COLS, ROWS * COLS))


def cell(r, c):
    return r * COLS + c


SLOW = {"bn": 8, "wind_dir_deg": 90, "rough": False}            # Bft 8 from the east: head wind going east
MIDDLE = {cell(1, 1), cell(1, 2), cell(1, 3)}
START, GOAL = cell(1, 0), cell(1, 4)


def search(graph, lookup, **kw):
    return tr.fastest_cells(graph.indptr, graph.indices, graph.data, COLS, CELL, START, GOAL, V0, DRAFT, COASTER,
                            lookup, **kw)


g = grid_graph()
calm = search(g, lambda c, t: None)
dist = dijkstra(g, indices=START)
check(f"no weather: time = distance Dijkstra / V0 ({calm['hours']:.4f} h = {dist[GOAL]:.0f} km / 18.52 km/h), "
      "the direct line", close(calm["hours"], dist[GOAL] / (V0 * 1.852), 1e-12)
      and calm["cells"] == [cell(1, c) for c in range(5)])
check("arrival times strictly increase along the path, the last one is the total",
      all(b > a for a, b in zip(calm["arrival_h"], calm["arrival_h"][1:])) and calm["arrival_h"][-1] == calm["hours"])
slow = search(g, lambda c, t: SLOW if c in MIDDLE else None)
check(f"head wind (Bft 8) on the middle squares: the path goes around ({len(slow['cells'])} squares, "
      f"{slow['hours']:.3f} h)", not MIDDLE & set(slow["cells"]) and slow["hours"] < 4 / (V0 * 1.852) * 2)
straight_slow = sum(tr.step_hours(1.0, 90, SLOW, V0, DRAFT, COASTER)[0] for _ in range(3)) + 1 / (V0 * 1.852)
check(f"... because going around is faster than the slow line ({slow['hours']:.3f} h < {straight_slow:.3f} h)",
      slow["hours"] < straight_slow)


def before_10(dep_hour):
    """Slow on the middle squares only before 10:00 (departure at dep_hour, t = hours after it)."""
    return lambda c, t: SLOW if c in MIDDLE and dep_hour + t < 10 else None


at9, at10 = search(g, before_10(9.0)), search(g, before_10(10.0))
check("slow only before 10:00: departing 09:00 goes around, departing 10:00 uses the direct line "
      "(a later departure changes the path)", MIDDLE & set(at10["cells"]) == MIDDLE and not MIDDLE & set(at9["cells"]))
near = search(g, before_10(9.95))
check(f"departing 09:57: the boat reaches the middle squares after 10:00 and uses them "
      f"(arrives {9.95 + near['arrival_h'][1]:.3f} h)", MIDDLE <= set(near["cells"]))
allowed = [r == 1 for r in range(ROWS) for _ in range(COLS)]
forced = search(g, lambda c, t: SLOW if c in MIDDLE else None, allowed=allowed)
check("allowed (a corridor): only row 1 allowed, so the path goes through the slow squares",
      forced["cells"] == [cell(1, c) for c in range(5)] and forced["hours"] > slow["hours"])
try:
    search(grid_graph(blocked={(r, 2) for r in range(ROWS)}), lambda c, t: None)
    check("an unreachable goal raises a clear error", False, "no error")
except ValueError as exc:
    check(f"an unreachable goal raises a clear error ({exc})", "No water route" in str(exc))
pen = search(grid_graph(penalty={(1, 1), (1, 2), (1, 3)}), lambda c, t: None)
check("a penalty zone (factor 10) is avoided as in distance mode (the factor applies to time)",
      not MIDDLE & set(pen["cells"]) and close(pen["hours"], (2 * math.sqrt(2) + 2) / (V0 * 1.852), 1e-9))
check("its hours are the REAL travel time (the penalty only orders the search)",
      close(pen["hours"], pen["arrival_h"][-1], 0))

print("\n=== time_routing.py: step_hours and active ===")
WIND6 = {"bn": 6, "wind_dir_deg": 90}
head_h, head_v = tr.step_hours(1.0, 90, WIND6, V0, DRAFT, COASTER)
tail_h, tail_v = tr.step_hours(1.0, 270, WIND6, V0, DRAFT, COASTER)
check(f"step_hours: head wind slower than tail wind ({head_v:.2f} kn vs {tail_v:.2f} kn)",
      head_h > tail_h and head_v < tail_v < V0 + 1e-9)
check("step_hours: head wind speed = Kwon's V_eff at BN 6, β 0 (via speed_loss())",
      close(head_v, sl.speed_loss(6, 0, V0, DRAFT, COASTER)["v_eff_kn"], 1e-12))
check("step_hours: no weather, no direction, no model or outside the range -> V0",
      tr.step_hours(1.0, 90, None, V0, DRAFT, COASTER)[1] == V0
      and tr.step_hours(1.0, 90, {"bn": 6, "wind_dir_deg": None}, V0, DRAFT, COASTER)[1] == V0
      and tr.step_hours(1.0, 90, WIND6, V0, DRAFT, {"speed_loss_model": "none"})[1] == V0
      and tr.step_hours(1.0, 90, WIND6, 14, 12.5, LARGE)[1] == 14)
check("active(): coaster 10 kn yes; no model, no profile, large ship 14 kn (outside Kwon's range) no",
      tr.active(10, 5.5, COASTER) and tr.active(13, 12.5, LARGE) and not tr.active(14, 12.5, LARGE)
      and not tr.active(6, 2.0, {"speed_loss_model": "none"}) and not tr.active(10, 5.5, None))

print(f"\n{'all passed' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
