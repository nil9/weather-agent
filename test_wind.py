"""Unit tests for the wind/ package (pure functions, offline, no data files).

Step 1 (docs/wind_resistance_plan.md): heading, β (true-wind angle to the bow) and the
apparent wind V_rel per leg.

Run:  python test_wind.py
"""
import math
import sys

from wind import apparent_wind as aw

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

print(f"\n{'all passed' if not failures else f'{failures} FAILED'}")
sys.exit(1 if failures else 0)
