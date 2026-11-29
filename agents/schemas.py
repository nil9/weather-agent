"""The hand-over schemas: what each agent must return, checked in code.

Every hand-over between two stages is a JSON object. Before it is passed on, the orchestrator
(and each LLM agent itself) checks it against the schema below. The validator is a small
subset of JSON Schema, written out here so it is easy to read:

    type        "object", "array", "string", "number", "integer", "boolean", "null"
                (or a list of them, e.g. ["string", "null"])
    properties  per-key schemas of an object; required: keys that must be there;
                additionalProperties: False = no other keys allowed
    items       the schema of every array element; minItems / maxItems
    enum        the allowed values; minimum / maximum for numbers; maxLength for strings

validate(obj, schema) returns a list of problems ([] = valid), each naming the path:
    "concerns[0].topic: 'storm' is not one of ['weather', 'depth', ...]"
"""

TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


def _type_ok(value, name: str) -> bool:
    if name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return isinstance(value, TYPES[name])


def validate(value, schema: dict, path: str = "") -> list[str]:
    where = path or "(top)"
    names = schema.get("type")
    if names:
        names = names if isinstance(names, list) else [names]
        if not any(_type_ok(value, n) for n in names):
            return [f"{where}: expected {' or '.join(names)}, got {type(value).__name__}"]
    problems = []
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{where}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            problems.append(f"{where}: {value} is below {schema['minimum']}")
        if "maximum" in schema and value > schema["maximum"]:
            problems.append(f"{where}: {value} is above {schema['maximum']}")
    if isinstance(value, str) and "maxLength" in schema and len(value) > schema["maxLength"]:
        problems.append(f"{where}: longer than {schema['maxLength']} characters")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                problems.append(f"{path + '.' if path else ''}{key}: missing")
        if schema.get("additionalProperties") is False:
            for key in value:
                if key not in props:
                    problems.append(f"{path + '.' if path else ''}{key}: not allowed (allowed: {list(props)})")
        for key, sub in props.items():
            if key in value:
                problems += validate(value[key], sub, f"{path + '.' if path else ''}{key}")
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            problems.append(f"{where}: at least {schema['minItems']} item(s) needed")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            problems.append(f"{where}: at most {schema['maxItems']} item(s) allowed")
        if "items" in schema:
            for i, item in enumerate(value):
                problems += validate(item, schema["items"], f"{path}[{i}]")
    return problems


# ---------------------------------------------------------------------------
# The hand-overs
# ---------------------------------------------------------------------------

NUM = {"type": "number"}
TEXT = {"type": "string", "maxLength": 600}

# Orchestrator -> Appraisal: the voyage request (points and the Route tab's settings).
REQUEST = {
    "type": "object", "required": ["from_lat", "from_lon", "to_lat", "to_lon", "settings"],
    "properties": {"from_lat": NUM, "from_lon": NUM, "to_lat": NUM, "to_lon": NUM,
                   "settings": {"type": "object"}},
}

CONCERN_TOPICS = ["weather", "wind", "waves", "depth", "zones", "forecast", "bridges", "other"]

# Appraisal -> Planner. The facts are copied from the appraisal tools; code checks each one
# against the tool results (agents/appraisal.py), the concerns and the summary are the LLM's words.
APPRAISAL = {
    "type": "object", "additionalProperties": False,
    "required": ["draft_m", "required_depth_m", "min_depth_m", "worst_wind_bft", "wind_limit_bft",
                 "forecast_end_utc", "zones_avoided", "concerns", "summary"],
    "properties": {
        "draft_m": NUM, "required_depth_m": NUM, "min_depth_m": NUM,
        "worst_wind_bft": {"type": ["integer", "null"], "minimum": 0, "maximum": 12},
        "wind_limit_bft": {"type": "integer", "minimum": 1, "maximum": 12},
        "forecast_end_utc": {"type": "string", "maxLength": 25},
        "zones_avoided": {"type": "array", "maxItems": 12, "items": {"type": "string", "maxLength": 80}},
        "concerns": {"type": "array", "minItems": 1, "maxItems": 6, "items": {
            "type": "object", "additionalProperties": False, "required": ["topic", "text"],
            "properties": {"topic": {"enum": CONCERN_TOPICS}, "text": {"type": "string", "maxLength": 300}}}},
        "summary": TEXT,
    },
}

# Planner -> Checker: which of the computed candidates to check.
PLAN = {
    "type": "object", "additionalProperties": False, "required": ["candidate_ids", "notes"],
    "properties": {
        "candidate_ids": {"type": "array", "minItems": 0, "maxItems": 10,    # 5 + the code-added standard set
                          "items": {"type": "string", "maxLength": 10}},
        "notes": TEXT,
    },
}

# Checker (code) -> Explainer: every candidate with its rule check and the code's ranking.
CHECKED_CANDIDATE = {
    "type": "object",
    "required": ["id", "variant", "departure_offset_h", "departure_utc", "distance_km", "eta_text",
                 "worst_wind_bft", "fails", "warnings", "passed", "counts"],
    "properties": {
        "id": {"type": "string"}, "variant": {"type": "string"},
        "departure_offset_h": {"type": "integer"}, "departure_utc": {"type": "string"},
        "distance_km": NUM, "eta_text": {"type": "string"},
        "worst_wind_bft": {"type": ["integer", "null"]},
        "fails": {"type": "array", "items": {"type": "string"}},
        "warnings": {"type": "array", "items": {"type": "string"}},
        "passed": {"type": "array", "items": {"type": "string"}},
        "counts": {"type": "object"},
    },
}
CHECKED = {
    "type": "object", "required": ["candidates", "ranking", "recommended_id", "least_bad_id", "reasons", "scoring_rule",
                                   "suggestion_id", "suggestion_reason"],
    "properties": {
        "candidates": {"type": "array", "minItems": 1, "items": CHECKED_CANDIDATE},
        "ranking": {"type": "array", "items": {"type": "string"}},
        "recommended_id": {"type": ["string", "null"]},
        "least_bad_id": {"type": ["string", "null"]},
        "reasons": {"type": "array", "items": {"type": "string"}},
        "scoring_rule": {"type": "string"},
        "duplicates": {"type": "array", "items": {"type": "object", "required": ["id", "same_route_as"]}},
        "suggestion_id": {"type": ["string", "null"]},          # a later departure that ranks better
        "suggestion_reason": {"type": ["string", "null"]},
    },
}

# Explainer -> Orchestrator: the recommendation in words (checked in code: agents/explainer.py).
EXPLANATION = {
    "type": "object", "additionalProperties": False, "required": ["recommended_id", "explanation", "cited_rules"],
    "properties": {
        "recommended_id": {"type": ["string", "null"], "maxLength": 10},
        "explanation": {"type": "string", "maxLength": 1200},
        "cited_rules": {"type": "array", "minItems": 1, "maxItems": 10, "items": {"type": "string", "maxLength": 20}},
    },
}
