"""Wind resistance (docs/wind_resistance_plan.md): pure functions only, no I/O, no LLM, no
imports from the project. The project imports this package, never the other way round.

  apparent_wind.py   step 1 (built): heading, β (true-wind angle to the bow) and V_rel per leg
  speed_loss.py      step 2 (built): estimated speed loss; speed_loss() is the only entry point,
                     the model (Kwon 2008) is chosen by the profile's speed_loss_model
  eta.py             step 3 (built): time per leg (weather at each leg's start), the ETA (est.)
  time_routing.py    step 4 (built): Dijkstra with time as the cost (fastest route), behind the
                     developer flag routing.TIME_ROUTING (WEATHER_TIME_ROUTING=1)

Wind direction everywhere = where the wind comes FROM (meteorological convention).
"""
