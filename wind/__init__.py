"""Wind resistance (docs/wind_resistance_plan.md): pure functions only, no I/O, no LLM, no
imports from the project. The project imports this package, never the other way round.

  apparent_wind.py   step 1 (built): heading, β (true-wind angle to the bow) and V_rel per leg
  speed_loss.py      step 2 (planned): Kwon's speed loss
  eta.py             step 3 (planned): time per leg and the new ETA
  time_routing.py    step 4 (planned): Dijkstra with time as the cost, behind a flag

Wind direction everywhere = where the wind comes FROM (meteorological convention).
"""
