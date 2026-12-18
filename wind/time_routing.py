"""Step 4: time-dependent routing (pure functions, no project imports beyond wind/).

A Dijkstra whose cost is travel TIME, not distance: each step's time is its length divided by
the estimated speed through the water (speed_loss.speed_loss(), the only entry point to the
model), with the weather of the square the boat steps into, at the time it gets there.
The result is a route that is fastest rather than shortest (an ESTIMATE, like the ETA of step 3).
docs/wind_resistance_plan.md, step 4. Only used behind the developer flag routing.TIME_ROUTING.

The graph is routing.Plan.graph (CSR arrays): its steps already keep every hard rule (depth /
under-keel clearance, closed zones, buffers, wind farms, narrow passages, no corner cutting),
and its weights are km including the zone penalty factor. Here the same factor is applied to
time: cost of a step = real time x (weight_km / step_km), x (1 + rough_penalty) if the square is
rough at the arrival time (the weather-aware mode's rough cost, now at the real arrival time).
Each square carries two values: the cost (for the search order) and the real arrival time
(for the weather lookups).

Limits (accepted approximations):
- No waiting: the search never stops at a square to wait for better weather.
- FIFO: with hourly weather, a later start can in rare cases arrive earlier at hour boundaries.
- Corridor: the caller may restrict the search to `allowed` squares (a band around the
  shortest route, for speed); a faster route outside it is not found.
"""
import heapq
import math

from wind import apparent_wind, speed_loss

KM_PER_NM = 1.852
PROBE_BN = 4            # active(): Kwon's range checks (C_B, Fn, C_U) do not depend on BN or β


def active(speed_kn: float, draft_m: float | None, profile: dict | None) -> bool:
    """True when the vessel's speed loss is ESTIMATED at this speed and draft (a model, and
    inside its range); False for no model (sailboat, motor yacht) or outside Kwon's range."""
    if not profile or draft_m is None:
        return False
    return speed_loss.speed_loss(PROBE_BN, 0.0, speed_kn, draft_m, profile)["status"] == "estimated"


def step_hours(length_km: float, heading_deg: float, weather: dict | None, speed_kn: float,
               draft_m: float | None, profile: dict | None) -> tuple[float, float]:
    """(hours, speed in knots) for one step of length_km on this heading, in this weather
    (a dict with "bn" and "wind_dir_deg"; None = no forecast). Without an estimate (no weather,
    no wind direction, no model, outside the model's range) the calm-water speed V0 is used,
    the same fallback as wind/eta.py."""
    v = speed_kn
    if weather is not None and weather.get("wind_dir_deg") is not None and weather.get("bn") is not None:
        beta = apparent_wind.beta_deg(heading_deg, weather["wind_dir_deg"])
        loss = speed_loss.speed_loss(weather["bn"], beta, speed_kn, draft_m, profile)
        if loss["status"] == "estimated":
            v = loss["v_eff_kn"]
    return length_km / (v * KM_PER_NM), v


def fastest_cells(indptr, indices, weights_km, cols: int, cell_km: float, start: int, goal: int,
                  speed_kn: float, draft_m: float | None, profile: dict | None, lookup,
                  allowed=None, rough_penalty: float = 0.0) -> dict:
    """The fastest chain of squares from start to goal (flat square indices, row * cols + col).

    lookup(cell, t): the weather dict of square `cell` at t hours after departure ("bn",
    "wind_dir_deg", "rough"), or None after the end of the forecast. The same dict object must
    be returned for the same square and forecast hour (the caller caches); a step whose arrival
    falls into another forecast hour is computed again with the arrival hour's weather.
    allowed: optional sequence of bools per square (the corridor); start and goal always allowed.

    Returns {"cells": [flat indices], "arrival_h": [hours after departure, per cell],
    "hours": total, "expanded": squares settled}. Raises ValueError if the goal can't be reached."""
    cost = {start: 0.0}
    time_at = {start: 0.0}
    pred = {}
    done = set()
    heap = [(0.0, start)]
    speeds = {}                       # (id(weather), dr, dc) -> (hours per km, knots)

    def per_km(weather, dr, dc):
        key = (id(weather), dr, dc)
        hit = speeds.get(key)
        if hit is None:
            heading = math.degrees(math.atan2(dc, dr)) % 360        # rows go north, columns east
            hours, v = step_hours(1.0, heading, weather, speed_kn, draft_m, profile)
            hit = speeds[key] = hours
        return hit

    while heap:
        c, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        if u == goal:
            break
        t_u = time_at[u]
        ur, uc = divmod(u, cols)
        for j in range(indptr[u], indptr[u + 1]):
            v = int(indices[j])
            if v in done or (allowed is not None and v != goal and not allowed[v]):
                continue
            vr, vc = divmod(v, cols)
            dr, dc = vr - ur, vc - uc
            step_km = cell_km * math.hypot(dr, dc)
            w = lookup(v, t_u)
            dt = step_km * per_km(w, dr, dc)
            w_arrival = lookup(v, t_u + dt)
            if w_arrival is not w:                                   # arrives in another forecast hour
                w = w_arrival
                dt = step_km * per_km(w, dr, dc)
            step_cost = dt * (float(weights_km[j]) / step_km)
            if rough_penalty and w is not None and w.get("rough"):
                step_cost *= 1 + rough_penalty
            nc = c + step_cost
            if nc < cost.get(v, math.inf):
                cost[v] = nc
                time_at[v] = t_u + dt
                pred[v] = u
                heapq.heappush(heap, (nc, v))
    if goal not in done:
        raise ValueError("No water route between these points within the time-routing corridor.")
    cells = [goal]
    while cells[-1] != start:
        cells.append(pred[cells[-1]])
    cells.reverse()
    return {"cells": cells, "arrival_h": [time_at[x] for x in cells], "hours": time_at[goal],
            "expanded": len(done)}
