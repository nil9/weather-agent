"""Code checks shared by the LLM agents: the same guardrails as the chat (chat.py).

- numbers_problems: every number in a text must come from the agent's input or tool results
- claim_problems:   no safety claims or guarantees ("a safe route", "ensures")
- rule_id_problems: every rule id (R-UKC-01, ...) must exist in the rulebook
- wording_problems: evaluative words ("insufficient", "exceeds", "too shallow" ...) only for a
                    fact whose rule status is warn or fail
After the one retry, sentences that are only wrong in these two ways (claims, wording) are
dropped (drop_bad_sentences), like the chat does with safety claims.
"""
import re

import chat
import rule_checker

RULE_ID = re.compile(r"\bR-[A-Z]+-\w+\b")


def numbers_problems(text: str, results: list[str]) -> list[str]:
    """Numbers (dates removed first) that are in none of the input / tool results."""
    allowed = chat.allowed_numbers(results, "")
    unknown = sorted(chat._numbers(chat.strip_dates(text)) - allowed)
    if not unknown:
        return []
    shown = ", ".join(f"{x:g}" for x in unknown[:6])
    return [f"numbers not in your input or tool results: {shown} (use only numbers from them)"]


def claim_problems(text: str) -> list[str]:
    problems = chat.claim_problems(text)
    if chat.BFT_RANGE.search(text):
        problems.append("Beaufort ranges (e.g. 'Beaufort 5-6') are not allowed: give the exact value")
    return problems


# ---------------------------------------------------------------------------
# Evaluative wording must match the status (pass / warn / fail) of the fact it is about
# ---------------------------------------------------------------------------

WORDING_PROBLEM = "evaluative wording without a warn/fail status"
EVALUATIVE = re.compile(
    r"\b(insufficient\w*|inadequate\w*|not enough|exceed\w*|surpass\w*|too (rough|shallow|strong|high|close|windy|low)|"
    r"(above|over|beyond) (the|its|their|this) (\w+ )?limits?|violat\w*|breach\w*|dangerous\w*|unsafe|hazardous|"
    r"critical\w*|risky|problematic)\b", re.I)
# Which rules a sentence is about, by its words (plus any rule id it names).
TOPIC_RULES = [
    (re.compile(r"\b(depth|deep|shallow\w*|ukc|under-keel|keel|draft|draught|squat)\b", re.I), ("R-UKC-01", "R-UKC-02", "R-UKC-03")),
    (re.compile(r"\b(wind\w*|beaufort|bft|gusts?)\b", re.I), ("R-WX-01", "R-WX-02")),
    (re.compile(r"\b(waves?|sea state|rough\w*)\b", re.I), ("R-WX-03",)),
    (re.compile(r"\bforecast\w*\b", re.I), ("R-WX-04",)),
    (re.compile(r"\b(zones?|firing|restricted|exercise|no-entry|wind farms?|turbines?|buffers?|clearing)\b", re.I),
     ("R-ZONE-01", "R-ZONE-02", "R-ZONE-03", "R-WIND-01", "R-BUF-01", "R-BUF-02")),
    (re.compile(r"\b(bridges?|air draught|clearance)\b", re.I), ("R-AIR-01",)),
    (re.compile(r"\b(narrow|channel|fehmarnsund)\b", re.I), ("R-COLREG-09",)),
]
STRIPPABLE = (chat.CLAIM_PROBLEM, WORDING_PROBLEM)


def sentence_rules(sentence: str) -> set[str]:
    rules = set(RULE_ID.findall(sentence))
    for pattern, ids in TOPIC_RULES:
        if pattern.search(sentence):
            rules |= set(ids)
    return rules


# "the depth exceeds the required depth": a margin, not a problem (not evaluative).
POSITIVE_EXCEED = re.compile(r"\bexceed\w*\s+(?:the\s+)?(?:required|needed|minimum required|necessary)\b", re.I)


def wording_issues(text: str, flagged) -> list[tuple[str, str]]:
    """(sentence, word) for each sentence with an evaluative word that is not about a rule with
    status warn / fail. flagged(sentence) -> the rule ids with warn / fail that may apply."""
    issues = []
    for sentence in chat._sentences(text):
        m = EVALUATIVE.search(POSITIVE_EXCEED.sub("is more than the required", sentence))
        if m and not (sentence_rules(sentence) & flagged(sentence)):
            issues.append((sentence, m.group(0)))
    return issues


def wording_problems(text: str, flagged) -> list[str]:
    return [f"{WORDING_PROBLEM}: '{word}' in \"{sentence[:90]}\" - the rules it is about "
            f"({', '.join(sorted(sentence_rules(sentence))) or 'none named'}) are not warn/fail; "
            "use neutral words or report the status" for sentence, word in wording_issues(text, flagged)]


def only_strippable(problems: list[str]) -> bool:
    """Only safety claims / wrong evaluative wording left: the sentences can be dropped."""
    return bool(problems) and all(p.startswith(STRIPPABLE) for p in problems)


def drop_bad_sentences(text: str, flagged=lambda sentence: set()) -> str:
    """After the retry: drop the sentences that make a safety claim or use evaluative words
    without a warn / fail status."""
    bad = {s for s, _ in wording_issues(text, flagged)}
    return " ".join(s for s in chat._sentences(chat.without_claims(text)) if s not in bad)


def known_rule_ids() -> set[str]:
    return {r["id"] for r in rule_checker.load_rules()}


def rule_id_problems(text: str) -> list[str]:
    unknown = sorted(set(RULE_ID.findall(text)) - known_rule_ids())
    return [f"unknown rule ids: {', '.join(unknown)}"] if unknown else []


# ---------------------------------------------------------------------------
# Claims about values and candidates must match the numbers in code
# ---------------------------------------------------------------------------

# "too rough" is an exceed claim too: rough = over the limit (route_weather's red legs).
EXCEED = re.compile(r"\b(exceed\w*|surpass\w*|too rough|(above|over|beyond) (the|its|their|this) (\w+ )?limits?)\b", re.I)
# A Beaufort value written any of these ways: "Beaufort 5", "Bft 5", "Beaufort scale of 5", "5 bft", "5 Beaufort".
BFT = re.compile(r"\b(?:(?:Beaufort|Bft)(?:\s+scale\s+of)?\s*(?P<a>\d{1,2})\b|(?P<b>\d{1,2})\s*(?:bft|Beaufort)\b)", re.I)
WAVE_M = re.compile(r"\b(\d+(?:\.\d+)?)\s*m\b")
WAVE_SENTENCE = re.compile(r"\b(waves?|sea state)\b", re.I)
NOT_WAVES = re.compile(r"\b(depth|deep|shallow\w*|ukc|under-keel|keel|draft|draught|clearance|km|nm)\b", re.I)

WX_BFT_RULES = ("R-WX-01", "R-WX-02")    # the rules a Beaufort value is about (wind, gusts)
WX_RULES = WX_BFT_RULES + ("R-WX-03",)   # + waves
STATUS_WHY = {
    "warn": "{rid} is a warn because {v} is at the caution level, not over the limit",
    "pass": "{rid} passes: {v} is within the limit",
}


def bft_values(sentence: str) -> list[int]:
    return [int(m["a"] or m["b"]) for m in BFT.finditer(sentence)]


def wave_values(sentence: str) -> list[float]:
    """Metre values of a sentence about waves only (not depth / distance, where 'm' means something else)."""
    if not WAVE_SENTENCE.search(sentence) or NOT_WAVES.search(sentence):
        return []
    return [float(v) for v in WAVE_M.findall(sentence)]


def exceed_problems(text: str, statuses=None) -> list[str]:
    """'Beaufort 5 ... exceeding the limit of Beaufort 8': a value can't exceed a larger limit.
    In a sentence that says something exceeds (or is "too rough"), the first Beaufort value must be
    above the last; the same for the metre values of a sentence about waves.
    statuses(sentence) -> {rule id: status} (optional): names the real status in the message, and
    "too rough" for a weather rule that only warns or passes is refused even without two values."""
    problems = []
    for sentence in chat._sentences(text):
        m = EXCEED.search(sentence)
        if not m:
            continue
        phrase = sentence[m.start():].split(",")[0].split("(")[0].strip().rstrip(".")
        status = statuses(sentence) if statuses is not None else {}
        found = False
        for values, rules, fmt in ((bft_values(sentence), WX_BFT_RULES, lambda x: f"Beaufort {x:g}"),
                                   (wave_values(sentence), ("R-WX-03",), lambda x: f"{x:g} m")):
            if len(values) >= 2 and values[0] <= values[-1]:
                rid = next((r for r in rules if r in sentence), rules[0])
                why = ("; " + STATUS_WHY[status[rid]].format(rid=rid, v=fmt(values[0]))
                       if status.get(rid) in STATUS_WHY else "")
                problems.append(f"{WORDING_PROBLEM}: '{phrase}' is wrong, {fmt(values[0])} does not exceed "
                                f"{fmt(values[-1])}{why}")
                found = True
                break
        rough = re.search(r"\btoo rough\b", sentence, re.I)
        if rough and not found and status:
            named = [r for r in WX_RULES if r in sentence]
            rid = named[0] if named else ("R-WX-03" if wave_values(sentence) and not bft_values(sentence) else "R-WX-01")
            if status.get(rid) in ("warn", "pass"):
                problems.append(f"{WORDING_PROBLEM}: 'too rough' is wrong, {rid} is a {status[rid]}; rough means over "
                                "the limit, so write the value and 'at the caution level' instead")
    return problems


# ---------------------------------------------------------------------------
# Numbers given as a weather rule's "caution level" or "limit" must be that rule's values
# ---------------------------------------------------------------------------

WEATHER_VALUE_PROBLEM = "wrong caution level / limit for a weather rule"
_NUM = r"(?P<bft>Beaufort|Bft)?\s*(?P<n>\d+(?:\.\d+)?)\s*(?P<unit>bft|beaufort|m)?\b"
CAUTION_NUM = re.compile(r"\bcaution(?:ary)?(?:\s+(?:level|threshold|limit|value|point))?\s*(?:of|at|from|is|:)?\s*" + _NUM, re.I)
LIMIT_NUM = re.compile(r"(?<!caution )\blimits?\s*(?:of|is|at|:)?\s*" + _NUM, re.I)
LIMIT_BEFORE = re.compile(r"\b(?P<bft>Beaufort|Bft)\s*(?P<n>\d+)\s+limit\b", re.I)
WEATHER_TOPIC = re.compile(r"\b(wind\w*|beaufort|bft|gusts?|waves?|sea state|R-WX-0\d)\b", re.I)
GUST = re.compile(r"\bgusts?\b", re.I)
WAVES = re.compile(r"\b(waves?|sea state)\b", re.I)
# R-WX rows of rule_checker: "≤ Beaufort 6 (caution from 5)", "≤ Beaufort 8", "≤ 1.5 m (caution from 1 m)"
WX_LIMIT_TEXT = re.compile(r"≤\s*(?:Beaufort\s*)?(?P<limit>\d+(?:\.\d+)?)(?:\s*m)?(?:\s*\(caution from (?P<caution>\d+(?:\.\d+)?)(?:\s*m)?\))?")


def weather_values_from_rows(rows: list[dict]) -> dict[str, dict[str, float]]:
    """{rule id: {"limit": x, "caution": y}} from a candidate's R-WX-01/02/03 rule rows (text written by
    rule_checker). A rule without a row (no forecast) has no values, so its numbers aren't checked."""
    out = {}
    for row in rows:
        if row.get("id") in ("R-WX-01", "R-WX-02", "R-WX-03") and row.get("limit"):
            m = WX_LIMIT_TEXT.search(row["limit"])
            if m:
                out[row["id"]] = {"limit": float(m["limit"]),
                                  **({"caution": float(m["caution"])} if m["caution"] else {})}
    return out


def _weather_rules_for(sentence: str, unit: str) -> list[str]:
    """The weather rules a number with this unit ('bft' / 'm') can be about in this sentence."""
    fits = ("R-WX-03",) if unit == "m" else ("R-WX-01", "R-WX-02")
    named = [r for r in RULE_ID.findall(sentence) if r in fits]
    if named:
        return named
    if unit == "m":
        return ["R-WX-03"]
    return ["R-WX-01", "R-WX-02"] if GUST.search(sentence) else ["R-WX-01"]


def weather_value_problems(text: str, values_for, who: str = "") -> list[str]:
    """'caution level of 6' / 'limit of Beaufort 8' must equal the rule's caution value / limit.
    values_for(sentence) -> {rule id: {"limit": x, "caution": y}} for the candidate the sentence is about."""
    problems = []
    for sentence in chat._sentences(text):
        if not WEATHER_TOPIC.search(sentence):
            continue
        values = values_for(sentence)
        claims = [("caution", m) for m in CAUTION_NUM.finditer(sentence)]
        claims += [("limit", m) for m in LIMIT_NUM.finditer(sentence)] + [("limit", m) for m in LIMIT_BEFORE.finditer(sentence)]
        for kind, m in claims:
            unit = ("m" if (m.groupdict().get("unit") or "").lower() == "m" else "bft" if m["bft"] or m.groupdict().get("unit")
                    else "m" if WAVES.search(sentence) and not re.search(r"\b(wind|beaufort|bft|gusts?)\b", sentence, re.I)
                    else "bft")
            rules = [r for r in _weather_rules_for(sentence, unit) if kind in values.get(r, {})]
            if not rules:
                continue                    # no such value for these rules (e.g. gusts have no caution level)
            n = float(m["n"])
            if any(abs(values[r][kind] - n) < 1e-9 for r in rules):
                continue
            real = "; ".join(f"{r}: " + ", ".join(f"{k} {'Beaufort ' if unit == 'bft' else ''}{v:g}{' m' if unit == 'm' else ''}"
                                                   for k, v in sorted(values[r].items())) for r in rules)
            problems.append(f"{WEATHER_VALUE_PROBLEM}: '{m.group(0).strip()}' is wrong{' for ' + who if who else ''} "
                            f"({real}); copy the caution level and limit from the input")
    return problems
