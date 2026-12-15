# Plan: wind resistance (`wind/` package)

Status: **plan approved** (with decisions 1–7 below). **Step 1 built** (2026-12-15); steps 2–4
not yet. Each step below is one build step; only the step that is asked for gets built.

## Goal

Today every ETA assumes the boat keeps its set speed whatever the wind does. This package adds
the speed lost to wind and waves, and with it more realistic leg times, ETAs and (optionally)
routes that are fastest rather than shortest.

## Rules

- `wind/` contains **pure functions only**: numbers in, numbers out. No file or network access,
  no LLM, no global state, and no imports from the project (`tools`, `routing`,
  `route_weather` …); only `math` and `numpy`. The project imports `wind/`, never the other
  way round.
- Weather comes in as plain values, or as a lookup function that the caller builds from data
  already in memory (`route_weather.Field`). `wind/` never fetches anything.
- **Code computes, the chat only explains.** Speed loss, leg times and ETAs are computed in
  code. The chat tools return them, and the existing answer checks (numbers from tool results
  only) keep applying.
- With the new settings off, or for a profile without a speed-loss model, every result stays
  exactly as it is today. The existing suites must pass unchanged.

## What exists today (starting point)

| Topic | Where | Today |
|---|---|---|
| Leg passing times | `route_weather.legs_split()` | time = departure + distance / constant speed (`km_per_h`) |
| Route ETA | `routing.route()` | `eta_hours = distance_nm / speed_kn` |
| Passage plan ETAs | `voyage.passage_plan()` | per waypoint `dist / speed_kmh` |
| Weather along the route | `route_weather.Field` | wind speed, gusts, waves per point and hour: **no wind direction** |
| Real forecast | `route_weather.fetch_real()` | Open-Meteo `wind_speed_10m,wind_gusts_10m` + marine `wave_height` |
| Dummy forecast | `tools._forecast_station_hourly()` | Holt-Winters for temperature, pressure, wind speed (no direction) |
| Vessel profiles | `rules/vessel_profiles.yaml`, `rule_checker.load_profiles()` / `profile_settings()` | draft, speed, limits, `block_coefficient`; **no length, beam or load condition** |
| Course per leg | `voyage._bearing()` | true course between two points (local km grid) |
| Weather-aware routing | `routing._rough_squares()`, `_with_rough_penalty()` | arrival time approximated as distance / speed, rough squares cost extra |
| Search | `routing.shortest_cells()` on `routing.Plan.graph` | scipy Dijkstra, cost = distance |

## Package layout

```
wind/
  __init__.py         short overview (the four steps)
  apparent_wind.py    step 1: heading, β and V_rel per leg
  speed_loss.py       step 2: Kwon's speed loss
  eta.py              step 3: time per leg, the new ETA
  time_routing.py     step 4: Dijkstra with time as the cost (behind a flag)
test_wind.py          unit tests for all four modules (offline, pure, like the other test_*.py)
```

## How the modules connect

```mermaid
flowchart LR
    subgraph DATA["Inputs (existing code, unchanged role)"]
        field["route_weather.Field<br/>wind speed + NEW wind direction<br/>per point and hour"]
        profiles["rules/vessel_profiles.yaml<br/>+ NEW length_m, beam_m,<br/>load_condition, speed_loss_model"]
        draft["Route tab draft_m<br/>(current draft T)"]
        plan["routing.Plan<br/>grid + step graph"]
        path["route path<br/>(routing.route)"]
    end

    subgraph WIND["wind/ (pure functions)"]
        aw["apparent_wind.py<br/>heading, β, V_rel"]
        sl["speed_loss.py<br/>Kwon: ΔV/V, V_eff"]
        eta["eta.py<br/>leg times, ETA"]
        tr["time_routing.py<br/>time-dependent Dijkstra"]
    end

    subgraph USE["Callers (code)"]
        legs["route_weather.legs_split()<br/>legs with time, β, loss"]
        route["routing.route()<br/>eta_hours, path"]
        voy["voyage.py<br/>candidates, passage plan"]
        rules["rule_checker.py<br/>R-WX-04 (ETA inside forecast)<br/>NEW R-SPD-01 (loss capped)"]
        chat["chat.py<br/>explains only"]
        web["web/index.html<br/>legs table, ETA"]
    end

    field -->|"wind at (place, time)"| aw
    path -->|"leg coordinates"| aw
    aw -->|"β"| sl
    profiles -->|"L, B, C_B, load_condition, V0"| sl
    draft -->|"T: ∇ = C_B·L·B·T"| sl
    sl -->|"V_eff per leg"| eta
    field -->|"lookup at arrival time"| eta
    aw --> eta
    plan -->|"steps, cells"| tr
    aw --> tr
    sl --> tr
    field -->|"lookup at arrival time"| tr
    eta --> legs
    legs --> route
    tr -->|"flag on: time-optimal cells"| route
    route --> voy
    route --> rules
    voy --> chat
    legs --> chat
    route --> web
```

`wind/` modules only call each other downward: `eta.py` and `time_routing.py` use
`apparent_wind.py` and `speed_loss.py`. Everything to the left and right of the `wind/` box
is existing code.

---

## Step 1: `apparent_wind.py`: β and V_rel per leg ✅ built

**What it computes.** For each leg, it computes the angle between the ship's heading and the
direction the true wind comes from, and the wind the moving ship feels.

| Function | Inputs | Output |
|---|---|---|
| `heading_deg(lat1, lon1, lat2, lon2)` | leg start and end (degrees) | course over ground, 0–360° (same local km grid as `voyage._bearing`) |
| `relative_angle_deg(heading_deg, wind_from_deg)` | heading, true wind direction (meteorological: where it comes FROM) | **β**, 0–180°: 0 = head wind, 90 = beam, 180 = from astern |
| `apparent_wind(boat_speed_ms, heading_deg, wind_speed_ms, wind_from_deg)` | boat speed and heading, true wind | **V_rel** (m/s, the apparent wind speed) and the apparent wind angle (0–180°) |
| `leg_wind(legs, boat_speed_ms)` | legs (`coords`, `wind_ms`, `wind_dir_deg`) | the same legs with `heading_deg`, `beta_deg`, `v_rel_ms`, `apparent_angle_deg` |

Kwon's method (step 2) uses **β**, the true-wind angle. **V_rel** is shown and explained, and
kept for a later added-resistance model.

**Prerequisite: wind direction in the weather field.** It isn't there yet.

| Existing file | Change |
|---|---|
| `route_weather.py` | `Field` gets `wind_dir_deg` (point × hour); `fetch_real()` also asks Open-Meteo for `wind_direction_10m` (free, no key); `dummy_field()` fills it; `legs_split()` adds `wind_dir_deg` to each leg and calls `wind.apparent_wind.leg_wind()` |
| `tools.py` | dummy data: a separate function `_forecast_station_wind_uv()` forecasts the wind's **u / v components** (from `wind_speed_ms` and `wind_dir_deg`) with the same Holt-Winters model and training window as `_forecast_station_hourly()`, then turns them back into a direction (`_direction_from_uv()`, decision 1). It is separate so the agent's forecast and the daily tools don't change; the forecast wind speed stays as today |
| `tests/fixtures/route_weather_corridor.json` | `wind_direction_10m` **added** for the same points and hours (a separate Open-Meteo request with `start_date` / `end_date`); every other value is the original recording (see the fixture's `note`) |
| `voyage.py` | `_bearing()` may later call `wind.apparent_wind.heading_deg()` (one formula, not two) |
| `chat.py` | `route_weather_tool()` returns `beta_deg` and `v_rel_ms` per leg (explained, never computed by the LLM) |
| `web/index.html` | legs table: wind direction and "relative wind" (head / bow / beam / following) columns |

**Unit tests** (`test_wind.py`):
- Heading: a leg due north is 0°, due east is 90° (at Kiel Bay latitude).
- Head wind: heading 0°, wind from 0° gives β = 0 and V_rel = V_wind + V_boat.
- Wind from astern: β = 180 and V_rel = |V_wind − V_boat|.
- Beam wind from 90°: β = 90 and V_rel = √(V_wind² + V_boat²).
- Angle wrap: heading 350°, wind from 10° gives β = 20.
- Port and starboard give the same β.
- No wind: V_rel = V_boat, apparent wind from ahead.
- Boat stopped: V_rel = V_wind and the apparent angle equals β.

Integration (`test_route_weather.py`): every leg has `wind_dir_deg`, `beta_deg` and `v_rel_ms`,
and the existing fields are unchanged.

---

## Step 2: `speed_loss.py`: Kwon's speed loss

**What it computes.** Kwon (2008): the percentage of speed lost in wind and waves, from the
Beaufort number BN, the weather direction β and the ship's form.

```
ΔV/V (%) = C_β · C_U · C_Form            V_eff = V0 · (1 − ΔV/V / 100)

C_Form  (form coefficient, BN and displacement ∇ in m³):
        laden / normal ships:  0.5·BN + BN^6.5 / (2.7 · ∇^(2/3))
        ballast:               0.7·BN + BN^6.5 / (2.7 · ∇^(2/3))
        container ships:       0.7·BN + BN^6.5 / (22  · ∇^(2/3))
C_β     (direction reduction, from β):
        head      (0–30°):    2·C_β = 2
        bow      (30–60°):    2·C_β = 1.7 − 0.03·(BN − 4)²
        beam     (60–150°):   2·C_β = 0.9 − 0.06·(BN − 6)²
        following (150–180°): 2·C_β = 0.4 − 0.03·(BN − 8)²
C_U     (speed reduction, from C_B and the Froude number Fn = V / √(g·L)):
        one quadratic in Fn per block coefficient (C_B 0.55 … 0.85, laden / ballast rows)
```

The coefficient table will be copied from Kwon's paper and checked against it before any code
is written. The unit tests pin the published values, so a typo fails a test.

**What BN stands for.** Kwon's Beaufort number describes the whole weather state: the wind
**plus the typical wind-generated waves** that go with that Beaufort force. The waves are
included through BN; they are not a separate input. Kwon is used as published (decision 3).
Real wave height and swell from Open-Meteo Marine are left for a possible later step (see the
end of this document).

| Function | Inputs | Output |
|---|---|---|
| `froude_number(speed_ms, length_m)` | V, L | Fn |
| `c_form(bn, displacement_m3, profile)` | BN, ∇ (from `displacement_m3()` below), the profile's `load_condition` (`"laden"` / `"ballast"`) | C_Form |
| `c_beta(bn, beta_deg)` | BN, β | C_β |
| `c_u(block_coefficient, froude)` | C_B, Fn | C_U (interpolated between table rows) |
| `speed_loss(bn, beta_deg, speed_kn, draft_m, profile)` | BN, β, V0, the current draft, the profile (`length_m`, `beam_m`, `block_coefficient`, `load_condition`); ∇ is computed inside from the draft | `{"loss_pct", "v_eff_kn", "c_beta", "c_u", "c_form", "fn", "displacement_m3", "capped"}`, or `None` with a reason when C_B is outside the table. `loss_pct` is limited to 0–50 % (decision 5): never a speed gain, and `capped: true` when Kwon's value was above 50 % |

BN is passed in (`route_weather` already computes `wind_bft` per leg with `tools._beaufort`), so
`wind/` needs no project import.

**Displacement is computed, not stored.** ∇ depends on the draft, and the user can change the
draft in the Route tab. So the profile stores the hull's dimensions, and code computes
∇ = C_B · L · B · T from the **current** draft T (the route's `draft_m` setting) each time:

| Function | Inputs | Output |
|---|---|---|
| `displacement_m3(block_coefficient, length_m, beam_m, draft_m)` | C_B, L, B, T (the current draft) | ∇ in m³ |

**New vessel-profile values** (`rules/vessel_profiles.yaml`; proposed example values, not data
of a real vessel). `block_coefficient` is already there.

| Profile | `length_m` (L) | `beam_m` (B) | `load_condition` | `speed_loss_model` | ∇ at the profile's draft (computed, for reference) |
|---|---|---|---|---|---|
| small_sailboat | 10 | 3.3 | — (ignored) | `none` (decision 2: C_B 0.40 is outside Kwon's table) | not used |
| motor_yacht | 14 | 4.2 | — (ignored) | `none` (decision 2: C_B 0.45 is outside Kwon's table) | not used |
| coaster | 88 | 13.5 | `laden` | `kwon` | 0.75 · 88 · 13.5 · 5.5 ≈ 4 900 m³ |
| large_ship | 225 | 32.3 | `laden` | `kwon` | 0.82 · 225 · 32.3 · 12.5 ≈ 74 500 m³ |

- **`load_condition`** picks Kwon's C_Form row: `laden` (default) or `ballast`. It is read from
  the profile by `c_form()` and ignored for profiles without a model.
- **Container ships:** Kwon also has a container-ship row; no profile uses it, so it is not
  offered.

| Existing file | Change |
|---|---|
| `rules/vessel_profiles.yaml` | `length_m`, `beam_m`, `load_condition`, `speed_loss_model` per profile, with a header comment (Kwon, units, ∇ = C_B·L·B·T computed from the current draft, load_condition only for `kwon`) |
| `rule_checker.py` | `load_profiles()` validates the new keys: `length_m` and `beam_m` positive; `speed_loss_model` one of `kwon` / `none`; `load_condition` one of `laden` / `ballast`, required for `kwon` (default `laden`), ignored for `none`. `profile_settings()` returns them |
| `app.py` | `/api/vessel_profiles` returns them (shown in the Route tab's profile note) |

**Unit tests** (`test_wind.py`):
- BN 0 gives zero loss for every β.
- Pinned values: C_Form, C_β and C_U at points from Kwon's tables (hand-computed in the test,
  with the formula next to them).
- Order of losses at the same BN: head > bow > beam > following.
- The loss grows with BN, and is smaller for a larger ∇ (a bigger ship loses less).
- `displacement_m3()`: the coaster at its profile draft (C_B 0.75, L 88 m, B 13.5 m,
  T 5.5 m) gives ≈ 4 900 m³ (exactly 4 900.5); at a draft of 4.5 m it gives 4 009.5 m³, so a
  draft changed in the Route tab changes ∇.
- `c_form()` reads `load_condition` from the profile: `ballast` gives a larger C_Form than
  `laden` at the same BN and ∇.
- `froude_number` matches a hand calculation.
- C_B between two table rows is interpolated, at a row it gives that row's value, and outside
  the table it returns `None` with a reason.
- Limits (decision 5): a negative Kwon value (following sea at low BN) becomes 0 % (no speed
  gain); a value above 50 % becomes 50 % with `capped: true`; values in between are unchanged.
- `rule_checker.load_profiles()` (`test_voyage.py`):
  - **Refused:** a `kwon` profile with a missing or negative `length_m` or `beam_m`, and an
    unknown `load_condition`.
  - **Accepted:** a `none` profile without `load_condition`.
  - **Coaster:** `profile_settings("coaster")` gives `load_condition: laden`.

---

## Step 3: `eta.py`: time per leg and the new ETA

**What it computes.** It goes along the route leg by leg. Each leg's weather is read at the
time the boat actually gets there, which depends on how slow the previous legs were. Then:

```
start(leg 1) = departure
for each leg:
    weather   = lookup(leg midpoint, start time)        # caller's lookup, from Field in memory
    β         = apparent_wind.relative_angle_deg(heading, wind_from)
    V_eff     = speed_loss.speed_loss(BN, β, V0, profile …)   (V0 if no model / no forecast)
    duration  = leg length / V_eff
    start(next leg) = start + duration
ETA = start of the last leg + its duration
```

| Function | Inputs | Output |
|---|---|---|
| `leg_times(legs, departure, speed_kn, profile, lookup)` | leg geometry (`from_km`, `to_km`, `coords`), departure (UTC), V0, the current draft (`draft_m`), profile values (L, B, C_B, load_condition, model; ∇ computed from the draft), `lookup(lat, lon, time) -> {wind_ms, wind_dir_deg, bn}` or `None` after the forecast | per leg `start_utc`, `time_utc` (midpoint), `duration_h`, `v_eff_kn`, `loss_pct`, `beta_deg`; plus `eta_hours`, `arrival_utc`, and `calm_eta_hours` (the constant-speed ETA, for comparison) |
| `delay(eta_hours, calm_eta_hours)` | both ETAs | the extra time in minutes (for the code-built chat sentence) |

The `lookup` is pure: an index into `Field` arrays that `route_weather.py` builds and passes in.
Legs after the end of the forecast keep V0 and are marked, as today (rule R-WX-04 warns).

| Existing file | Change |
|---|---|
| `route_weather.py` | `legs_split()` takes the profile and, if it has a model, gets the leg times from `wind.eta.leg_times()` instead of `distance / km_per_h`; without a model, nothing changes |
| `routing.py` | `route()`: with weather on, `eta_hours` / `eta_text` come from the legs; adds `calm_eta_hours` and `wind_delay_min` |
| `voyage.py` | `summarize()` uses the new ETA (candidate table and ranking stay code-only); `passage_plan()` waypoint ETAs come from the leg times instead of `dist / speed_kmh` |
| `rule_checker.py` | R-WX-04 / R-CONT-01 read the leg times (no logic change: they already use `legs[-1]["time_utc"]`); the new rule below warns when a leg's loss was capped |
| `rules/passage_rules.yaml` | a new rule **R-SPD-01** "Speed loss in wind (Kwon)", type `check`: **warn** when any leg's loss hit the 50 % cap (decision 5: "speed loss capped at 50 % on legs 4–6; Kwon's model is outside its range here, so the real ETA may be later"), pass otherwise, `not_modelled` for profiles without a model |
| `chat.py` | `route_weather_answer()`: arrival from the new ETA plus one code-built sentence, "head wind on legs 3–7 costs about 25 min"; for a profile without a model, the code-built sentence "Wind effect not modelled for this vessel." (decision 2); `route_weather_tool()` returns `loss_pct`, `v_eff_kn` and `capped` per leg |
| `agents/appraisal.py`, `agents/planner.py` | nothing to change: they read `eta_hours` / `eta_text` from the route |
| `web/index.html` | legs table: speed through the water and loss %; the route summary shows "ETA … (calm: …)" |

**Unit tests** (`test_wind.py`):
- No wind (lookup returns wind 0): the ETA equals distance / speed exactly, as today.
- Model `none` (sailboat): leg times equal today's constant-speed times.
- Steady head wind: ETA > calm ETA; steady following wind: less delay than head wind.
- Leg durations add up to the ETA, start times increase, and each leg starts when the one
  before ends.
- Time dependence: a fake lookup with strong wind only after 12:00 makes only the legs reached
  after 12:00 slower.
- After the end of the forecast: V0, and the leg is marked.
- A leg whose loss hit the cap keeps `capped: true` in its leg result.

Integration:
- `test_route_weather.py`: coaster with the saved fixture: ETA ≥ calm ETA, and leg times are
  consistent.
- `test_routing.py`, `test_voyage.py`: unchanged results for the sailboat.
- `test_chat.py`: the delay sentence uses only numbers from the tool; for the sailboat and the
  motor yacht the answer says "Wind effect not modelled for this vessel."
- `test_voyage.py`: R-SPD-01 warns when a leg is capped (a fake leg list), passes otherwise,
  and is `not_modelled` for the sailboat.

---

## Step 4: `time_routing.py`: Dijkstra with time as the cost (behind a flag)

**What it computes.** A route that is fastest, not shortest. Each step's cost is its travel
time at the effective speed, using the weather at the time the boat reaches it. Each square's
label is the earliest arrival time (a time-dependent Dijkstra with a heap).

| Function | Inputs | Output |
|---|---|---|
| `fastest_cells(neighbours, start, goal, departure, speed_kn, profile, lookup, allowed=None)` | the step graph as arrays (from `routing.Plan.graph`: neighbour indices and step lengths in km), cell centres (lat, lon), start and goal cell, departure, V0, profile values, the same `lookup` as step 3, an optional mask of allowed cells (a corridor, for speed) | cells of the fastest path, arrival time per cell, total hours, squares expanded |
| `step_hours(length_km, heading_deg, at_time, cell, …)` | one step | its travel time (uses `apparent_wind` + `speed_loss`) |

**Config flag (decision 4).** A developer setting first: `routing.TIME_ROUTING` (default
`False`), switched on with the environment variable `WEATHER_TIME_ROUTING=1` (like
`WEATHER_DATA_SOURCE`). It only acts when weather is on and the profile has a speed-loss model.
With the flag off, `routing.route()` behaves exactly as today. A Route-tab toggle ("fastest
instead of shortest") comes only after the step 4 tests pass, as a separate step.

| Existing file | Change |
|---|---|
| `routing.py` | `TIME_ROUTING` flag; `route()` uses `wind.time_routing.fastest_cells()` instead of `shortest_cells()` when on, then straightens as usual (`_best_line`); the legs shown are recomputed with `eta.py` on the final path; `explain()` gets a step "+ time-optimal (wind)" with the time saved |
| `route_weather.py` | builds the cell lookup (nearest field point per grid cell, hourly), the same data `_rough_squares()` uses |
| `voyage.py` | candidates show "fastest (wind)" only when the flag is on; ranking unchanged (code) |
| `README.md`, `docs/architecture.md` | the flag, what it does, its limits |

**Limits, written down in the module:**
- **No waiting:** the search doesn't stop at a square to wait for better weather.
- **FIFO:** with hourly weather it can in rare cases be violated at hour boundaries (a later
  start arriving earlier). It's an accepted approximation, and it's documented.
- **Speed:** pure-Python Dijkstra over the whole 0.25 km grid can take seconds. The search is
  restricted to a corridor (the same idea as `route_weather.corridor_points`) to stay near the
  3 s route budget; if that is not enough, the flag uses a coarser grid.

**Unit tests** (`test_wind.py`, small synthetic grids, no data files):
- No weather: the same path and time as a distance Dijkstra (time = distance / V0).
- A square that is slow at the arrival time is avoided when going around is faster.
- A square that is slow only before 10:00 is used by a boat that arrives after 10:00.
- A later departure changes the path when the slow time window moves.
- An unreachable goal raises a clear error, and `allowed` restricts the search.
- Arrival times increase along the path.

Integration (`test_routing.py`):
- Flag off: every existing test result is unchanged.
- Flag on with the coaster and a fixture: the route is no slower than the shortest route
  (time computed with `eta.py`) and keeps every rule (depth, zones, buffers).

---

## Order and gates

1. Step 1, then step 2, then step 3, then step 4. Each step is built only when asked.
2. After each step: `test_wind.py` plus all existing suites (`test_tools`, `test_routing`,
   `test_route_weather`, `test_real_data`, `test_compare`, `test_voyage`, `test_chat` in both
   modes, `test_agents`). `docs/architecture.md` (progress table and diagram marks) and the
   README are updated at the end of each step.
3. Nothing is committed by me.

## Decisions (answered before step 1)

1. **Wind direction for the dummy data:** forecast the wind's u / v components with the same
   Holt-Winters model and compute the direction from them (step 1, `tools.py`), so the wind
   shift shows when the low passes.
2. **Small sailboat and motor yacht:** no speed-loss model (`speed_loss_model: none`; their
   C_B is outside Kwon's table, and a sailboat would need a polar diagram). Their ETA stays as
   today, and the chat says "Wind effect not modelled for this vessel." (step 3, code-built).
3. **Kwon as published:** BN is the input, and it stands for the wind plus the typical
   wind-generated waves of that Beaufort force (not wind only). Real wave height and swell:
   see "Possible later step" below.
4. **Time routing:** a developer setting (environment variable `WEATHER_TIME_ROUTING=1`)
   first. A Route-tab toggle only after the step 4 tests pass.
5. **Limits on the loss:** never a speed gain (floor at 0 %), the loss is capped at 50 %, and
   the check report warns when the cap is hit. That warning is its own rule, R-SPD-01
   (step 3), not a note on R-WX-01.
6. **Load condition:** each profile gets `load_condition` (`laden` for the coaster and the
   large ship; ignored for profiles without a model). `c_form()` reads it from the profile
   (step 2).
7. **Displacement computed, not stored:** the profiles store `beam_m` (and the existing
   `block_coefficient`), and code computes ∇ = C_B·L·B·T from the **current** draft, so it
   stays right when the user changes the draft in the Route tab. A test pins the coaster at
   ≈ 4 900 m³ (step 2).

## Possible later step (not planned yet)

**Real waves and swell.** Open-Meteo Marine also gives wave height, swell height and direction
(free, no key; wave height is already fetched for rule R-WX-03). A later step could replace
Kwon's "typical waves for this BN" with the forecast sea state, for example an added-resistance
model that uses the wave height and the encounter angle. That would need its own plan.
