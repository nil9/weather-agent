"""Step 3: time per leg and the wind-adjusted ETA (pure functions, no project imports).

The legs are walked in order. Each leg starts when the one before ends, its weather is looked up
at that START time (the caller's `lookup`, an index into data already in memory), and its time is
leg length / V_eff, with V_eff from speed_loss.speed_loss() (the only entry point to the model).
So a slow leg pushes the later legs into later weather.

A leg without an estimate (status not_modelled, outside_range, no_direction, no_forecast) keeps
the calm-water speed V0 and is marked timing "calm_speed".

The ETA is built as calm ETA + the sum of each leg's extra time (len/V_eff - len/V0), so calm
weather (BN 0) or legs without an estimate give EXACTLY the calm ETA (no rounding drift).
The wind-adjusted ETA is an ESTIMATE (Kwon's model; docs/wind_resistance_plan.md, step 3).
"""
from datetime import timedelta

from wind import apparent_wind, speed_loss

KM_PER_NM = 1.852


def delay_min(eta_hours: float, calm_eta_hours: float) -> float:
    """The extra time of the wind-adjusted ETA over the calm one, in minutes."""
    return (eta_hours - calm_eta_hours) * 60


def _no_loss(status: str, label: str) -> dict:
    return {"loss_pct": None, "v_eff_kn": None, "capped": False, "loss_model": None,
            "loss_status": status, "loss_label": label}


def leg_times(legs: list[dict], departure, speed_kn: float, draft_m: float, profile: dict | None, lookup) -> dict:
    """Walk the legs in order (see the module text).

    legs:      leg geometry in route order: "leg", "from_km", "to_km", "coords", "lat", "lon".
    departure: a timezone-aware datetime (or pandas Timestamp).
    lookup(lat, lon, when) -> {"wind_ms", "wind_dir_deg", "bn", ...} or None after the end of the
               forecast. Every key it returns is copied into the leg.

    Returns {"legs", "eta_hours", "calm_eta_hours", "arrival", "wind_delay_min", "basis", "reason"}.
    Each leg gets start_h, duration_h, start, time (start + duration / 2), extra_min, timing
    ("wind" / "calm_speed"), the apparent-wind fields and the loss fields. wind_delay_min is None
    when no leg was estimated (basis "calm": no model, outside Kwon's range ...)."""
    v0_kmh = speed_kn * KM_PER_NM
    out, elapsed_h, extra_h, reason = [], 0.0, 0.0, None
    for g in legs:
        length = g["to_km"] - g["from_km"]
        start = departure + timedelta(hours=elapsed_h)
        weather = lookup(g["lat"], g["lon"], start)
        if weather is None:
            leg = {**g, "wind_ms": None, "wind_dir_deg": None, "heading_deg": None, "beta_deg": None,
                   "v_rel_ms": None, "relative_wind": None, **_no_loss("no_forecast", "no forecast"), "forecast": False}
        else:
            leg = apparent_wind.leg_wind([{**g, **weather}], speed_kn * apparent_wind.KN_TO_MS)[0]
            leg["forecast"] = True
            if leg["beta_deg"] is None:
                leg.update(_no_loss("no_direction", "no wind direction"))
            else:
                r = speed_loss.speed_loss(weather["bn"], leg["beta_deg"], speed_kn, draft_m, profile)
                leg.update({"loss_pct": r["loss_pct"], "v_eff_kn": r["v_eff_kn"], "capped": r["capped"],
                            "loss_model": r["model"], "loss_status": r["status"], "loss_label": r["label"]})
        estimated = leg["loss_status"] == "estimated" and leg["v_eff_kn"]
        speed_kmh = leg["v_eff_kn"] * KM_PER_NM if estimated else v0_kmh
        duration = length / speed_kmh
        extra = duration - length / v0_kmh if estimated else 0.0
        if not estimated and reason is None:
            reason = leg["loss_label"]
        leg.update({"start_h": elapsed_h, "duration_h": duration, "start": start,
                    "time": start + timedelta(hours=duration / 2), "extra_min": round(extra * 60, 1),
                    "timing": "wind" if estimated else "calm_speed"})
        out.append(leg)
        elapsed_h += duration
        extra_h += extra
    calm = sum(g["to_km"] - g["from_km"] for g in legs) / v0_kmh
    any_estimated = any(g["timing"] == "wind" for g in out)
    eta = calm + extra_h
    return {"legs": out, "eta_hours": eta, "calm_eta_hours": calm, "arrival": departure + timedelta(hours=eta),
            "wind_delay_min": round(delay_min(eta, calm), 1) if any_estimated else None,
            "basis": "estimated" if any_estimated else "calm",
            "reason": None if any_estimated else reason}
