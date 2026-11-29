"""The voyage being planned: the request and what code computed for it during one run.

All agents' tools read from (and the planner's compute_candidate adds to) ONE Voyage object,
so a route is computed once and every agent sees the same numbers. Nothing here is written
to disk.
"""
import functools
from dataclasses import dataclass, field

import pandas as pd

import route_weather as rw
import routing
import rule_checker
import voyage


@dataclass
class Voyage:
    from_lat: float
    from_lon: float
    to_lat: float
    to_lon: float
    settings: dict                                       # the Route tab's settings (RouteRequest)
    candidates: dict = field(default_factory=dict)       # "C1" -> {"variant", "offset_h", "result", ...}

    @property
    def points(self) -> list[float]:
        return [self.from_lat, self.from_lon, self.to_lat, self.to_lon]

    @functools.cached_property
    def departure(self) -> pd.Timestamp:
        """The requested departure (the Route tab's), or "now" (clock.now: dummy calendar / real)."""
        return routing._departure(self.settings.get("departure"))

    @functools.cached_property
    def shortest(self) -> dict:
        """The shortest route with the request's settings, weather shown (the appraisal's facts)."""
        settings = {**voyage.router_settings(self.settings), "weather": "show",
                    "departure": self.departure.isoformat()}
        result, error = voyage.route_with_weather(*self.points, **settings)
        result["weather_error"] = error
        return result

    @functools.cached_property
    def explanation(self) -> dict:
        import chat                                       # routing_args: only what explain() takes
        return routing.explain(**chat.routing_args({**dict(zip(("from_lat", "from_lon", "to_lat", "to_lon"), self.points)),
                                                    **self.settings, "weather": "off"}, routing.explain))

    @functools.cached_property
    def forecast_window(self) -> tuple[str, str]:
        times = rw.get_field([(self.from_lat, self.from_lon)]).times
        return times[0].strftime("%Y-%m-%dT%H:%MZ"), times[-1].strftime("%Y-%m-%dT%H:%MZ")

    @property
    def window_h(self) -> int:
        """The flexible departure window (hours): how much later the planner may depart."""
        return int(self.settings.get("departure_window_h", voyage.DEFAULT_DEPARTURE_WINDOW_H))

    @functools.cached_property
    def shortest_rules(self) -> dict:
        """The shortest route's rule check: the pass / warn / fail status of every fact."""
        s = self.settings
        return rule_checker.check_route(self.shortest, weather_error=self.shortest.get("weather_error"),
                                        **{k: s[k] for k in ("air_draught_m", "gust_limit_bft") if k in s},
                                        **voyage.vessel_args(s.get("profile")))

    def profile(self) -> dict | None:
        name = self.settings.get("profile")
        return rule_checker.profile_settings(name) if name else None

