"""Weather along a route, at the time the boat passes each leg (code only, no LLM).

  - Legs: the route is cut into legs of LEG_KM; each leg's passing time is
    departure + (distance from the start to the leg's middle) / speed.
  - Weather field: hourly wind (speed and direction), gusts and waves at a set of points.
      real data:  Open-Meteo Forecast (wind, direction, gusts) + Open-Meteo Marine (waves), ONE batched
                  request per API for all points, cached 60 min in data/real/route_weather/
      dummy data: the dummy forecast reused: hourly Holt-Winters wind of the OK stations,
                  inverse-distance weighted to each point (tools._idw_weights); the direction
                  from the u / v wind components (tools._forecast_station_wind_uv), weighted
                  the same way. No gusts, no waves in the dummy data ("dummy data: wind only").
  - Each leg takes the nearest field point and the forecast hour of its passing time.
  - Status per leg: green / yellow / red ("too rough") from fixed, configurable limits.
  - Wind relative to the boat per leg (wind/apparent_wind.py, pure): heading, β (true-wind angle
    to the bow, 0 = head wind) and the apparent wind V_rel. Added fields only: leg times and
    routes don't change (wind resistance step 1).
"""
import hashlib
import json
import math
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

import clock
import real_data
import tools
from wind import apparent_wind, eta, speed_loss

FORECAST_URL = real_data.OPENMETEO_URL
MARINE_URL = os.environ.get("OPENMETEO_MARINE_URL", "https://marine-api.open-meteo.com/v1/marine")
ROUGH_WIND_BFT = 6            # above this: "too rough" (so Bft 7 and more)
ROUGH_WAVES_M = 1.5           # above this: "too rough"
CAUTION_BFT = 5               # Bft 5-6: yellow
CAUTION_WAVES_M = 1.0         # waves 1.0-1.5 m: yellow
LEG_KM = 3.0                  # leg length along the route
GRID_STEP_DEG = 0.1           # corridor grid for the weather-aware route
CORRIDOR_KM = 10.0
MAX_GRID_POINTS = 150
CACHE_MIN = 60
STATUS_ORDER = {"green": 0, "yellow": 1, "red": 2}
SOURCE = {"real": "Open-Meteo.com Forecast + Marine (CC BY 4.0)", "dummy": "dummy forecast (wind only)"}


class RouteWeatherError(ValueError):
    """Weather along the route can't be given (departure outside the forecast, no data)."""


@dataclass
class Field:
    """Hourly weather at a set of points: arrays [point, hour]."""
    lat: np.ndarray
    lon: np.ndarray
    times: pd.DatetimeIndex                 # hourly, UTC
    wind_ms: np.ndarray
    gust_ms: np.ndarray | None
    waves_m: np.ndarray | None
    source: str
    note: str | None = None
    wind_dir_deg: np.ndarray | None = None  # where the wind comes FROM; None = not known

    def nearest(self, lat, lon) -> np.ndarray:
        """Index of the nearest field point (in km) for each (lat, lon)."""
        x, y = tools._to_km(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
        fx, fy = tools._to_km(self.lon, self.lat)
        d = (np.asarray(x)[..., None] - fx) ** 2 + (np.asarray(y)[..., None] - fy) ** 2
        return d.argmin(axis=-1)

    def covers(self, when) -> np.ndarray:
        """True for each time inside the forecast period (nearest hour within 30 minutes)."""
        when = pd.DatetimeIndex(np.atleast_1d(pd.to_datetime(when, utc=True)))
        half = pd.Timedelta(minutes=30)
        return np.asarray((when >= self.times[0] - half) & (when <= self.times[-1] + half))

    def hour_index(self, when) -> np.ndarray:
        """Index of the nearest forecast hour; RouteWeatherError if outside the forecast."""
        when = pd.DatetimeIndex(np.atleast_1d(pd.to_datetime(when, utc=True)))
        first, last = self.times[0], self.times[-1]
        if (when < first - pd.Timedelta(minutes=30)).any() or (when > last + pd.Timedelta(minutes=30)).any():
            raise RouteWeatherError(
                f"The trip ({when.min():%a %d %b %H:%M}–{when.max():%a %d %b %H:%M} UTC) is outside the "
                f"forecast ({first:%a %d %b %H:%M}–{last:%a %d %b %H:%M} UTC). Choose another departure time.")
        hours = (when - first) / pd.Timedelta(hours=1)
        return np.clip(np.round(np.asarray(hours)).astype(int), 0, len(self.times) - 1)


# ---------------------------------------------------------------------------
# Getting the field
# ---------------------------------------------------------------------------

def _as_list(answer):
    return answer if isinstance(answer, list) else [answer]


def _cache_path(points: list[tuple[float, float]]):
    key = hashlib.sha1(json.dumps(points).encode()).hexdigest()[:16]
    return tools._safe_path(tools.DATA_DIR, f"real/route_weather/{key}.json")


def fetch_real(points: list[tuple[float, float]], now: pd.Timestamp | None = None) -> Field:
    """Open-Meteo for all points: one batched Forecast request and one batched Marine request,
    cached CACHE_MIN minutes. On failure the last good answer is used (with a note)."""
    now = now or clock.now()
    points = [(round(a, 2), round(b, 2)) for a, b in points]
    path = _cache_path(points)
    cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    note = None
    # An answer cached before the wind direction was fetched counts as stale (the cache key is
    # only the point list), so it is fetched again.
    no_direction = cached is not None and "wind_direction_10m" not in cached["forecast"][0]["hourly"]
    if cached is None or no_direction or now - pd.Timestamp(cached["fetched_at"]) >= pd.Timedelta(minutes=CACHE_MIN):
        lats = ",".join(f"{a:.2f}" for a, _ in points)
        lons = ",".join(f"{b:.2f}" for _, b in points)
        try:
            wind = real_data.http_get(FORECAST_URL, {
                "latitude": lats, "longitude": lons, "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m",
                "wind_speed_unit": "ms", "timezone": "UTC", "forecast_days": 4}, real_data.REQUEST_TIMEOUT_S)
            marine = real_data.http_get(MARINE_URL, {
                "latitude": lats, "longitude": lons, "hourly": "wave_height",
                "timezone": "UTC", "forecast_days": 4}, real_data.REQUEST_TIMEOUT_S)
            cached = {"fetched_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "points": points,
                      "forecast": _as_list(wind), "marine": _as_list(marine)}
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cached), encoding="utf-8")
            tmp.replace(path)
        except (OSError, ValueError, KeyError) as exc:
            if cached is None:
                raise RouteWeatherError(f"Weather along the route is not available ({type(exc).__name__}).") from exc
            note = f"weather data from {pd.Timestamp(cached['fetched_at']):%Y-%m-%d %H:%M} UTC; refresh failed"
    return field_from_answers(cached["points"], cached["forecast"], cached["marine"], note)


def field_from_answers(points, forecast: list, marine: list, note: str | None = None) -> Field:
    """Open-Meteo answers (one entry per point, same order) -> Field. Pure (tested on fixtures)."""
    times = pd.DatetimeIndex(pd.to_datetime(forecast[0]["hourly"]["time"]).tz_localize("UTC"))

    def stack(answers, key):
        rows = []
        for a in answers:
            t = pd.DatetimeIndex(pd.to_datetime(a["hourly"]["time"]).tz_localize("UTC"))
            s = pd.Series(a["hourly"][key], index=t, dtype=float).reindex(times)
            rows.append(s.to_numpy())
        return np.array(rows)

    waves = stack(marine, "wave_height") if marine else None
    # Older answers (cache, fallback) have no direction: then the legs show none.
    direction = stack(forecast, "wind_direction_10m") if "wind_direction_10m" in forecast[0]["hourly"] else None
    return Field(lat=np.array([p[0] for p in points], dtype=float), lon=np.array([p[1] for p in points], dtype=float),
                 times=times, wind_ms=stack(forecast, "wind_speed_10m"), gust_ms=stack(forecast, "wind_gusts_10m"),
                 waves_m=waves, source=SOURCE["real"], note=note, wind_dir_deg=direction)


def dummy_field(points: list[tuple[float, float]]) -> Field:
    """The dummy forecast reused: hourly wind of the stations the last agent run marked OK,
    inverse-distance weighted to each point. No gusts or waves exist in the dummy data."""
    run = tools._load_forecast_json()
    ok = [s["id"] for s in run["stations"] if s["status"] == "OK"]
    days = len(run["forecast"]["daily"])
    hourly = {s: tools._forecast_station_hourly(s, days)["wind_speed_ms"] for s in ok}
    uv = {s: tools._forecast_station_wind_uv(s, days) for s in ok}
    times = pd.DatetimeIndex(hourly[ok[0]].index)
    times = times.tz_localize("UTC") if times.tz is None else times.tz_convert("UTC")
    wind, direction = [], []
    for lat, lon in points:
        w = tools._idw_weights(ok, lat, lon)
        wind.append(sum(w[s] * hourly[s].to_numpy() for s in ok))
        # The direction from the weighted u / v components (a vector mean, not a mean of angles).
        u = sum(w[s] * uv[s]["u_ms"].to_numpy() for s in ok)
        v = sum(w[s] * uv[s]["v_ms"].to_numpy() for s in ok)
        direction.append(tools._direction_from_uv(u, v))
    return Field(lat=np.array([p[0] for p in points], dtype=float), lon=np.array([p[1] for p in points], dtype=float),
                 times=times, wind_ms=np.array(wind), gust_ms=None, waves_m=None,
                 source=SOURCE["dummy"], note="dummy data: wind only (no gusts or waves)",
                 wind_dir_deg=np.array(direction))


def get_field(points: list[tuple[float, float]]) -> Field:
    return fetch_real(points) if tools.DATA_SOURCE == "real" else dummy_field(points)


def corridor_points(path: list[list[float]], ends: list[list[float]]) -> list[tuple[float, float]]:
    """A ~0.1° grid over the route's corridor (route + ends + CORRIDOR_KM), at most MAX_GRID_POINTS."""
    lats = [p[0] for p in path + ends]
    lons = [p[1] for p in path + ends]
    pad_lat = CORRIDOR_KM / tools._KM_PER_DEG_LAT
    pad_lon = CORRIDOR_KM / tools._KM_PER_DEG_LON
    lat0, lat1 = min(lats) - pad_lat, max(lats) + pad_lat
    lon0, lon1 = min(lons) - pad_lon, max(lons) + pad_lon
    step = GRID_STEP_DEG
    while math.ceil((lat1 - lat0) / step + 1) * math.ceil((lon1 - lon0) / step + 1) > MAX_GRID_POINTS:
        step *= 1.25
    return [(round(a, 3), round(b, 3)) for a in np.arange(lat0, lat1 + 1e-9, step)
            for b in np.arange(lon0, lon1 + 1e-9, step)]


# ---------------------------------------------------------------------------
# Legs
# ---------------------------------------------------------------------------

# Legs without weather (after the end of the forecast): no wind relative to the boat either.
NO_RELATIVE_WIND = {"wind_dir_deg": None, "heading_deg": None, "beta_deg": None, "v_rel_ms": None,
                    "relative_wind": None}
# The estimated speed loss per leg (wind/speed_loss.py; wind plan step 2: shown, not in the ETA yet).
LOSS_FIELDS = ("loss_pct", "v_eff_kn", "capped", "loss_model", "loss_status", "loss_label")
# The leg's own time (wind/eta.py, step 3): only on wind-timed routes (None otherwise).
TIMING_FIELDS = ("start_h", "duration_h", "extra_min", "timing")


def _no_loss(status: str, label: str) -> dict:
    return {"loss_pct": None, "v_eff_kn": None, "capped": False, "loss_model": None,
            "loss_status": status, "loss_label": label}


NO_FORECAST_LOSS = _no_loss("no_forecast", "no forecast")
NO_DIRECTION_LOSS = _no_loss("no_direction", "no wind direction")


def leg_speed_loss(legs: list[dict], speed_kn: float, draft_m: float | None, hull: dict | None) -> list[dict]:
    """NEW leg dicts with the estimated speed loss (LOSS_FIELDS), from speed_loss.speed_loss(),
    the only entry point to the model. A leg without a wind direction has no β: no_direction."""
    out = []
    for g in legs:
        if g.get("beta_deg") is None:
            out.append({**g, **NO_DIRECTION_LOSS})
            continue
        r = speed_loss.speed_loss(g["wind_bft"], g["beta_deg"], speed_kn, draft_m, hull)
        out.append({**g, "loss_pct": r["loss_pct"], "v_eff_kn": r["v_eff_kn"], "capped": r["capped"],
                    "loss_model": r["model"], "loss_status": r["status"], "loss_label": r["label"]})
    return out


def status(bft: int, waves: float | None, wind_limit_bft: int = ROUGH_WIND_BFT,
           waves_limit_m: float = ROUGH_WAVES_M) -> str:
    if bft > wind_limit_bft or (waves is not None and waves > waves_limit_m):
        return "red"
    if bft >= CAUTION_BFT or (waves is not None and waves >= CAUTION_WAVES_M):
        return "yellow"
    return "green"


def legs_along(path: list[list[float]], departure: pd.Timestamp, speed_kn: float, field: Field,
               wind_limit_bft: int = ROUGH_WIND_BFT, waves_limit_m: float = ROUGH_WAVES_M,
               leg_km: float = LEG_KM) -> list[dict]:
    """The route cut into legs of leg_km, each with its passing time and weather.
    RouteWeatherError if any leg is outside the forecast (legs_split() keeps those legs)."""
    legs, beyond = legs_split(path, departure, speed_kn, field, wind_limit_bft, waves_limit_m, leg_km)
    if beyond:
        field.hour_index([g["time_utc"] for g in legs + beyond])        # raises with the clear message
    return legs


def _geometry(path: list[list[float]], leg_km: float = LEG_KM) -> list[dict]:
    """The route cut into legs of about leg_km: "leg", "from_km", "to_km" (unrounded), the
    midpoint "lat" / "lon" (rounded as shown) and "coords" (the leg's points, for drawing)."""
    pts = [tools._to_km(lon, lat) for lat, lon in path]
    seg = [math.dist(p, q) for p, q in zip(pts, pts[1:])]
    total = sum(seg)
    if total == 0:
        bounds = [(0.0, 0.0)]
    else:
        n = max(1, math.ceil(total / leg_km))
        edges = np.linspace(0, total, n + 1)
        bounds = list(zip(edges[:-1], edges[1:]))
    cum = np.concatenate([[0.0], np.cumsum(seg)]) if seg else np.array([0.0])

    def point_at(d):
        if not seg:
            return pts[0]
        i = min(int(np.searchsorted(cum, d, side="right")) - 1, len(seg) - 1)
        t = 0 if seg[i] == 0 else (d - cum[i]) / seg[i]
        p, q = pts[i], pts[i + 1]
        return p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])

    def coords_between(a, b):
        """The route's points from km a to km b (for drawing the leg in its colour)."""
        out = [point_at(a)]
        out += [pts[i] for i in range(1, len(pts) - 1) if a < cum[i] < b]
        out.append(point_at(b))
        return [[round(float(y) / tools._KM_PER_DEG_LAT, 5), round(float(x) / tools._KM_PER_DEG_LON, 5)]
                for x, y in out]

    legs = []
    for k, (a, b) in enumerate(bounds):
        x, y = point_at((a + b) / 2)
        legs.append({"leg": k + 1, "from_km": float(a), "to_km": float(b),
                     "lat": round(float(y / tools._KM_PER_DEG_LAT), 4), "lon": round(float(x / tools._KM_PER_DEG_LON), 4),
                     "coords": coords_between(a, b), "_mid_lat": y / tools._KM_PER_DEG_LAT,
                     "_mid_lon": x / tools._KM_PER_DEG_LON})
    return legs


def _weather_at(field: Field, i: int, h: int, wind_limit_bft: int, waves_limit_m: float) -> dict:
    """The weather fields of a leg from field point i and hour h (wind, gusts, waves, status,
    forecast hour, wind direction)."""
    wind = float(field.wind_ms[i, h])
    gust = None if field.gust_ms is None or np.isnan(field.gust_ms[i, h]) else float(field.gust_ms[i, h])
    waves = None if field.waves_m is None or np.isnan(field.waves_m[i, h]) else float(field.waves_m[i, h])
    direction = (None if field.wind_dir_deg is None or np.isnan(field.wind_dir_deg[i, h])
                 else round(float(field.wind_dir_deg[i, h])) % 360)
    bft = tools._beaufort(wind)
    return {"wind_ms": round(wind, 1), "wind_bft": bft,
            "gust_ms": None if gust is None else round(gust, 1),
            "gust_bft": None if gust is None else tools._beaufort(gust),
            "waves_m": None if waves is None else round(waves, 2),
            "status": status(bft, waves, wind_limit_bft, waves_limit_m),
            "forecast_hour_utc": field.times[h].strftime("%Y-%m-%dT%H:%MZ"),
            "wind_dir_deg": direction}


NO_WEATHER = {"wind_ms": None, "wind_bft": None, "gust_ms": None, "gust_bft": None, "waves_m": None,
              "status": "none", "forecast_hour_utc": None}


def legs_split(path: list[list[float]], departure: pd.Timestamp, speed_kn: float, field: Field,
               wind_limit_bft: int = ROUGH_WIND_BFT, waves_limit_m: float = ROUGH_WAVES_M,
               leg_km: float = LEG_KM, hull: dict | None = None,
               draft_m: float | None = None) -> tuple[list[dict], list[dict]]:
    """(legs with weather, legs after the end of the forecast) at CALM-speed passing times
    (departure + distance / speed). The second list has the same leg fields without weather
    (status "none"), so a trip that runs past the forecast still gets a route; rule R-WX-04
    then warns. A departure BEFORE the forecast starts is an error (RouteWeatherError): choose
    another departure time. The route choice uses these legs; timed_legs() gives the
    wind-adjusted times of the chosen route."""
    geo = _geometry(path, leg_km)
    km_per_h = speed_kn * 1.852
    times = [departure + pd.Timedelta(hours=(g["from_km"] + g["to_km"]) / 2 / km_per_h) for g in geo]
    starts = [departure + pd.Timedelta(hours=g["from_km"] / km_per_h) for g in geo]
    inside = field.covers(times)
    after = ~inside & np.asarray(pd.DatetimeIndex(times) > field.times[-1])
    if (~inside & ~after).any():                    # before the forecast starts
        field.hour_index(times)                      # raises with the clear message
    idx = field.nearest([g["_mid_lat"] for g in geo], [g["_mid_lon"] for g in geo])
    hours = field.hour_index([t for t, ok in zip(times, inside) if ok]) if inside.any() else []
    legs, beyond = [], []
    for k, (g, i) in enumerate(zip(geo, idx)):
        base = {"leg": g["leg"], "from_km": round(g["from_km"], 1), "to_km": round(g["to_km"], 1),
                "start_utc": starts[k].strftime("%Y-%m-%dT%H:%MZ"), "time_utc": times[k].strftime("%Y-%m-%dT%H:%MZ"),
                "lat": g["lat"], "lon": g["lon"]}
        if not inside[k]:
            beyond.append({**base, **NO_WEATHER, "coords": g["coords"], **NO_RELATIVE_WIND, **NO_FORECAST_LOSS})
            continue
        w = _weather_at(field, i, hours[len(legs)], wind_limit_bft, waves_limit_m)
        legs.append({**base, **{k2: v for k2, v in w.items() if k2 != "wind_dir_deg"},
                     "coords": g["coords"], "wind_dir_deg": w["wind_dir_deg"]})
    # The wind relative to the boat (heading, β, apparent wind), then the ESTIMATED speed loss
    # (hull: the profile's; without one "not modelled"): added fields only, times unchanged.
    legs = apparent_wind.leg_wind(legs, speed_kn * apparent_wind.KN_TO_MS)
    return leg_speed_loss(legs, speed_kn, draft_m, hull), beyond


def lookup_from(field: Field, wind_limit_bft: int = ROUGH_WIND_BFT, waves_limit_m: float = ROUGH_WAVES_M):
    """The weather lookup for wind/eta.py: (lat, lon, time) -> the weather fields of the nearest
    point and hour, plus "bn" (Beaufort, Kwon's input); None after the end of the forecast.
    A time just before the first hour uses the first hour (legs_split() has already refused a
    departure outside the forecast). Reads the field in memory only."""
    def at(lat, lon, when):
        when = pd.Timestamp(when)
        if when > field.times[-1] + pd.Timedelta(minutes=30):
            return None
        when = max(when, field.times[0])
        i = int(field.nearest([lat], [lon])[0])
        w = _weather_at(field, i, int(field.hour_index([when])[0]), wind_limit_bft, waves_limit_m)
        return {**w, "bn": w["wind_bft"]}
    return at


def cell_lookup(field: Field, cell_latlon, departure: pd.Timestamp,
                wind_limit_bft: int = ROUGH_WIND_BFT, waves_limit_m: float = ROUGH_WAVES_M):
    """The weather lookup for wind/time_routing.py: (grid square, hours after departure) -> the
    weather of the square's nearest field point at the nearest forecast hour, with "bn" and
    "rough" (wind above the limit or waves above the limit, as routing._rough_squares); None
    after the end of the forecast. cell_latlon(cell) -> (lat, lon) of the square's centre.
    Cached: the nearest point once per square, one dict per (field point, hour), so the search
    reuses its speed for every square with the same weather. Reads the field in memory only."""
    offset = (departure - field.times[0]) / pd.Timedelta(hours=1)
    last = len(field.times) - 1
    point_of, by_point = {}, {}

    def at(cell, t):
        h_float = offset + t
        if h_float > last + 0.5:
            return None
        h = min(max(int(round(h_float)), 0), last)
        i = point_of.get(cell)
        if i is None:
            lat, lon = cell_latlon(cell)
            i = point_of[cell] = int(field.nearest([lat], [lon])[0])
        w = by_point.get((i, h))
        if w is None:
            w = _weather_at(field, i, h, wind_limit_bft, waves_limit_m)
            w = by_point[(i, h)] = {**w, "bn": w["wind_bft"], "rough": w["status"] == "red"}
        return w
    return at


def timed_legs(path: list[list[float]], departure: pd.Timestamp, speed_kn: float, field: Field,
               wind_limit_bft: int = ROUGH_WIND_BFT, waves_limit_m: float = ROUGH_WAVES_M,
               leg_km: float = LEG_KM, hull: dict | None = None, draft_m: float | None = None) -> dict:
    """The chosen route's legs with wind-adjusted times (wind/eta.py, step 3), for a vessel with
    a speed-loss model; otherwise exactly legs_split(). Returns {"legs", "beyond", "delay_h",
    "wind_delay_min", "basis", "reason", "calm_rough_count"}: delay_h is the extra time over the
    calm ETA (0 without an estimate); wind_delay_min is None when no leg was estimated."""
    calm_legs, calm_beyond = legs_split(path, departure, speed_kn, field, wind_limit_bft, waves_limit_m, leg_km,
                                        hull, draft_m)          # also refuses a departure before the forecast
    calm_rough = sum(g["status"] == "red" for g in calm_legs)
    model = (hull or {}).get("speed_loss_model")
    if model not in speed_loss.MODELS:
        reason = (calm_legs[0]["loss_label"] if calm_legs else speed_loss.NOT_MODELLED)
        return {"legs": calm_legs, "beyond": calm_beyond, "delay_h": 0.0, "wind_delay_min": None,
                "basis": "calm", "reason": reason, "calm_rough_count": calm_rough}
    geo = _geometry(path, leg_km)
    walk = eta.leg_times(geo, departure, speed_kn, draft_m, hull, lookup_from(field, wind_limit_bft, waves_limit_m))
    legs, beyond = [], []
    for g in walk["legs"]:
        leg = {k: v for k, v in g.items() if not k.startswith("_") and k not in ("start", "time", "forecast", "bn")}
        leg.update({"from_km": round(g["from_km"], 1), "to_km": round(g["to_km"], 1),
                    "start_utc": g["start"].strftime("%Y-%m-%dT%H:%MZ"), "time_utc": g["time"].strftime("%Y-%m-%dT%H:%MZ"),
                    "start_h": round(g["start_h"], 5), "duration_h": round(g["duration_h"], 5)})
        if g["forecast"]:
            legs.append(leg)
        else:
            beyond.append({**leg, **NO_WEATHER})
    return {"legs": legs, "beyond": beyond, "delay_h": walk["eta_hours"] - walk["calm_eta_hours"],
            "wind_delay_min": walk["wind_delay_min"], "basis": walk["basis"], "reason": walk["reason"],
            "calm_rough_count": calm_rough}


def summarize(legs: list[dict]) -> dict:
    """Worst leg and rough legs of a route."""
    if not legs:
        return {"worst": None, "rough_legs": [], "rough_count": 0}
    worst = max(legs, key=lambda g: (STATUS_ORDER[g["status"]], g["wind_bft"], g["waves_m"] or 0))
    rough = [g for g in legs if g["status"] == "red"]
    return {"worst": worst, "rough_legs": rough, "rough_count": len(rough),
            "max_wind_bft": max(g["wind_bft"] for g in legs),
            "max_waves_m": max((g["waves_m"] for g in legs if g["waves_m"] is not None), default=None)}
