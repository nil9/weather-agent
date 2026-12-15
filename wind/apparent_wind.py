"""Step 1: the wind relative to the boat, per leg (pure functions, no project imports).

Conventions:
  - Wind direction = where the wind comes FROM (meteorological), in degrees 0-360.
  - Heading = the direction the boat moves (course over ground), 0 = north, 90 = east.
  - β (beta) = the angle between the heading and the true wind direction, 0-180:
      0 = head wind (the wind comes from straight ahead), 90 = beam, 180 = from astern.
    A boat heading 270° with wind from 270° has β = 0 (head wind).
  - V_rel = the apparent wind: what the moving boat feels. The boat's own motion adds a wind
    from straight ahead, so V_rel = |true wind velocity - boat velocity| (vector sum).
"""
import math

KN_TO_MS = 1852 / 3600          # 1 knot in m/s

# Labels for β (the five sectors shown in the tables; Kwon's own sectors come in step 2).
LABELS = [(30, "head"), (60, "bow"), (120, "beam"), (150, "quarter"), (180, "tail")]


def heading_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Course over ground from point 1 to point 2, 0-360 (local flat approximation, good over a
    few km: east distance = Δlon · cos(mean latitude), north distance = Δlat)."""
    dx = (lon2 - lon1) * math.cos(math.radians((lat1 + lat2) / 2))
    dy = lat2 - lat1
    return math.degrees(math.atan2(dx, dy)) % 360


def beta_deg(heading: float, wind_from: float) -> float:
    """The true-wind angle to the bow, 0-180 (0 = head wind, 180 = from astern).
    The smallest angle between the two directions: 350° and 10° are 20° apart."""
    diff = abs((wind_from - heading) % 360)
    return min(diff, 360 - diff)


def v_rel(boat_speed: float, heading: float, wind_speed: float, wind_from: float) -> tuple[float, float]:
    """(apparent wind speed, apparent wind angle 0-180 to the bow). Same unit in as out
    (knots in -> knots out, m/s in -> m/s out).

    Vectors (east, north) of where things MOVE TO:
      true wind moves towards wind_from + 180°, the boat moves towards heading;
      the apparent wind is the true wind minus the boat's motion."""
    to_wind = math.radians(wind_from + 180)
    to_boat = math.radians(heading)
    ax = wind_speed * math.sin(to_wind) - boat_speed * math.sin(to_boat)
    ay = wind_speed * math.cos(to_wind) - boat_speed * math.cos(to_boat)
    speed = math.hypot(ax, ay)
    if speed < 1e-9:
        return 0.0, 0.0
    from_deg = (math.degrees(math.atan2(ax, ay)) + 180) % 360    # where the apparent wind comes FROM
    return speed, beta_deg(heading, from_deg)


def relative_label(beta: float) -> str:
    """head (< 30°), bow (< 60°), beam (≤ 120°), quarter (≤ 150°), tail (above 150°)."""
    if beta < 30:
        return "head"
    if beta < 60:
        return "bow"
    if beta <= 120:
        return "beam"
    if beta <= 150:
        return "quarter"
    return "tail"


def leg_wind(legs: list[dict], boat_speed_ms: float) -> list[dict]:
    """NEW leg dicts with heading_deg, beta_deg, v_rel_ms and relative_wind added.

    Each leg needs "coords" ([[lat, lon], ...], the leg's points in order), "wind_ms" and
    "wind_dir_deg" (None = no direction known: the four new fields are None). The input legs
    are not changed."""
    out = []
    for g in legs:
        (lat1, lon1), (lat2, lon2) = g["coords"][0], g["coords"][-1]
        head = heading_deg(lat1, lon1, lat2, lon2)
        if g.get("wind_dir_deg") is None or g.get("wind_ms") is None:
            out.append({**g, "heading_deg": round(head), "beta_deg": None, "v_rel_ms": None, "relative_wind": None})
            continue
        beta = beta_deg(head, g["wind_dir_deg"])
        speed, _ = v_rel(boat_speed_ms, head, g["wind_ms"], g["wind_dir_deg"])
        out.append({**g, "heading_deg": round(head), "beta_deg": round(beta), "v_rel_ms": round(speed, 1),
                    "relative_wind": relative_label(beta)})
    return out
