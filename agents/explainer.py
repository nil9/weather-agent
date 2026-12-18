"""Explainer agent (LLM): recommends one candidate and explains it, citing rule ids.

Input: the checker's hand-over (candidates with failed / warned rules, the code's ranking).
Its tool (read-only): get_rule(rule_id) - what a rule checks and where it comes from.
The hand-over (schemas.EXPLANATION): recommended_id, explanation, cited_rules.
Code checks (the same guardrails as the chat):
- recommended_id must be the checker's recommended id (code decides; null if no candidate
  passes every rule - then the explanation names the least bad one as not recommended)
- every cited rule id exists, is in the input, and appears in the explanation text
- "C1 avoids / passes R-WX-01" must match C1's rule status; "fewer warnings than C2", "lower
  wind than C2", "shorter than C2" must match the numbers in code (claim_problems)
- negated claims are checked too, the other way round: "C1 does not pass R-WX-01" needs R-WX-01 in
  C1's fails ("does not avoid": fails or warnings); "none of the candidates pass R-WX-01" needs no
  candidate that passes it (NEGATED)
- why the recommended candidate ranks first is written by code (agents/orchestrator.py)
- every number in the explanation comes from the input or a tool result; no safety claims
- a later departure that ranks better (the suggestion) is NOT the explainer's job: code adds that
  sentence to the answer (agents/orchestrator.py), like the chat's code-built sentences
- evaluative words ("exceeds", "too rough" ...) only about a rule with status warn / fail for the
  candidate(s) the sentence is about (checks.wording_problems)
After the retry, sentences that are only wrong by a claim or by such wording are dropped.
"""
import re

import rule_checker
import tools
from agents import checks, schemas
from agents.llm_agent import LLMAgent, Tool

NAME = "explainer"

SYSTEM = """You are the EXPLAINER agent of a voyage-planning team. The checker (code) checked
every candidate route against the passage-planning rules and ranked them (your INPUT).

Write the recommendation for the skipper:
- recommended_id: exactly the input's recommended_id (null if it is null).
- explanation: 2 to 4 plain sentences about the recommended candidate (by its id and label):
  its failed and warned rules, cited by id (like R-WX-01), with their values and limits copied
  from the input. If recommended_id is null, say that no candidate passes every rule and name the
  least bad one as NOT recommended. The recommendation is always for the requested departure.
- Do not write about later departures or the suggestion: code adds that sentence.
- Do not compare the candidates' numbers or explain the ranking order: code adds that sentence
  (why the recommended candidate ranks first). Explain the recommended candidate's rule results.
- Every candidate lists its rules by status: fails, warnings, passed. Use evaluative words
  (exceeds, insufficient, too rough, too shallow, above the limit, critical ...) ONLY for a rule
  that is in that candidate's fails or warnings; otherwise state the value neutrally.
- A warn on a weather rule (R-WX-*) means the caution level was reached, not that the limit was
  exceeded; write 'at the caution level', never 'exceeds the limit', unless the rule fails.
- If you use a word like critical, crucial or serious, name the rule id in that same sentence
  (e.g. "the critical rule R-WX-01").
- Never write "no other warnings" or "no other fails": list the candidate's warnings and fails
  exactly as given in the input.
- cited_rules: the rule ids you cite in the explanation (at least one).
You may call get_rule to look up what a rule checks. Use only numbers from the input or tool
results; never compute. Never write "safe route", "safe passage", "ensures" or "guarantee":
report the rule results instead (the "safest" variant is only a name).
Reply with ONLY one JSON object: {"recommended_id": ..., "explanation": "...", "cited_rules": [...]}"""


def make_tools() -> dict[str, Tool]:
    def get_rule(rule_id: str = "", **_ignored):
        known = checks.known_rule_ids()
        if rule_id not in known:
            raise ValueError(f"unknown rule id {rule_id!r}")
        r = rule_checker.rule(rule_id)
        return {k: r.get(k) for k in ("id", "factor", "type", "source", "reason") if r.get(k)}
    return {"get_rule": Tool(tools._as_json(get_rule), tools._spec(
        "get_rule", "What one passage-planning rule checks (factor, type, source).",
        {"rule_id": {"type": "string", "description": "a rule id, e.g. R-WX-01"}}, ["rule_id"]))}


def make_check(checked: dict):
    def check(out: dict, results: list[str], trace: dict) -> list[str]:
        problems = []
        want = checked["recommended_id"]
        if out["recommended_id"] != want:
            problems.append(f"recommended_id must be {want!r} (the checker's ranking decides), not {out['recommended_id']!r}")
        text = out["explanation"]
        named = want or checked["least_bad_id"]
        if named and named not in text:
            problems.append(f"the explanation must name {named}")
        in_input = set(checks.RULE_ID.findall(" ".join(results)))
        for rid in out["cited_rules"]:
            if rid not in in_input:
                problems.append(f"cited rule {rid} is not in your input")
            elif rid not in text:
                problems.append(f"cited rule {rid} is not mentioned in the explanation")
        problems += counting_problems(text, next(c for c in checked["candidates"] if c["id"] == named))
        problems += checks.wording_problems(text, flagged_for(checked))
        problems += checks.exceed_problems(text, statuses_for(checked)) + claim_problems(text, checked)
        problems += checks.weather_value_problems(text, weather_values_for(checked))
        return (problems + checks.rule_id_problems(text) + checks.numbers_problems(text, results)
                + checks.claim_problems(text))
    return check


NO_WARNINGS = re.compile(r"\bno (other )?warnings?\b|\bwithout (any )?warnings?\b", re.I)
NO_FAILS = re.compile(r"\bno failed rules?\b|\bfails no rules?\b", re.I)    # not "no candidate passes every rule"


def counting_problems(text: str, best: dict) -> list[str]:
    """'no warnings' / 'passes every rule' must match the named candidate's rule check."""
    problems = []
    if NO_WARNINGS.search(text) and best["warnings"]:
        problems.append(f"{best['id']} has warnings: {', '.join(best['warnings'])} (don't write 'no warnings')")
    if NO_FAILS.search(text) and best["fails"]:
        problems.append(f"{best['id']} fails {', '.join(best['fails'])} (don't write 'no failed rule')")
    return problems


CANDIDATE_ID = re.compile(r"\bC\d+\b")
AVOIDS = re.compile(r"\b(avoid\w*|without|free of|no)\s+(?:the\s+|any\s+)?(R-[A-Z]+-\w+)", re.I)
PASSES = re.compile(r"\b(pass\w*|meets?|compl(?:y|ies) with)\s+(?:the\s+)?(R-[A-Z]+-\w+)", re.I)
# Negation directly before an AVOIDS / PASSES verb (tested on the sentence text before the match):
# "does not / doesn't / never / cannot / fails to" (verb), or a negative subject:
# "none of the candidates / neither of C1 and C2 / no candidate (can)" (none).
NEGATED = checks.NEGATED                  # (moved to checks: the exceed check uses it too)
# "C1 has fewer warnings than C2": (pattern, value per candidate, which way is "smaller")
COMPARE = [
    (re.compile(r"\b(fewer|less|more)\s+warnings?\b.*?\bthan\s+(C\d+)", re.I), lambda c: len(c["warnings"])),
    (re.compile(r"\b(fewer|less|more)\s+(?:failed\s+rules?|fails|failures)\b.*?\bthan\s+(C\d+)", re.I),
     lambda c: len(c["fails"])),
    (re.compile(r"\b(lower|less|higher|more|stronger|weaker|calmer)\s+(?:worst\s+)?wind\w*\b.*?\bthan\s+(C\d+)", re.I),
     lambda c: c["worst_wind_bft"]),
    (re.compile(r"\b(shorter|longer)\b.*?\bthan\s+(C\d+)", re.I), lambda c: c["distance_km"]),
]
SMALLER = {"fewer", "less", "lower", "weaker", "calmer", "shorter"}


def claim_problems(text: str, checked: dict) -> list[str]:
    """Claims about rules and about other candidates, checked against the checker's numbers."""
    by_id = {c["id"]: c for c in checked["candidates"]}
    default = checked["recommended_id"] or checked["least_bad_id"]
    problems = []
    for sentence in chat_sentences(text):
        subject = next((i for i in CANDIDATE_ID.findall(sentence) if i in by_id), default)
        c = by_id[subject]
        named = [by_id[i] for i in dict.fromkeys(CANDIDATE_ID.findall(sentence)) if i in by_id]
        for m in AVOIDS.finditer(sentence):
            negation = _negation(sentence, m)
            if negation:
                problems += negated_problems(m.group(2), "avoid", negation, c, named or checked["candidates"])
            elif m.group(2) in c["fails"] + c["warnings"]:
                problems.append(f"{checks.WORDING_PROBLEM}: {subject} does not avoid {m.group(2)} "
                                f"(its status for {subject} is {'fail' if m.group(2) in c['fails'] else 'warn'})")
        for m in PASSES.finditer(sentence):
            negation = _negation(sentence, m)
            if negation:
                problems += negated_problems(m.group(2), "pass", negation, c, named or checked["candidates"])
            elif m.group(2) in c["fails"]:
                problems.append(f"{checks.WORDING_PROBLEM}: {subject} fails {m.group(2)}, it does not pass it")
        for pattern, value in COMPARE:
            for m in pattern.finditer(sentence):
                other = by_id.get(m.group(2))
                if other is None or other["id"] == subject:
                    continue
                a, b = value(c), value(other)
                if a is None or b is None:
                    continue
                smaller = m.group(1).lower() in SMALLER
                if (smaller and not a < b) or (not smaller and not a > b):
                    problems.append(f"{checks.WORDING_PROBLEM}: '{m.group(0)[:60]}' is wrong: {subject} has {a}, "
                                    f"{other['id']} has {b}")
    return problems


_negation = checks.negation


def _status(c: dict, rid: str) -> str:
    return ("fail" if rid in c["fails"] else "warn" if rid in c["warnings"]
            else "pass" if rid in c.get("passed", []) else "not checked")


def negated_problems(rid: str, verb: str, negation: str, subject: dict, scope: list[dict]) -> list[str]:
    """A negated claim must be true: 'C1 does not pass X' needs X in C1's fails ('does not avoid X':
    fails or warnings); 'none pass / avoid X' needs no candidate in scope that passes X."""
    if negation == "none":
        return [f"{checks.WORDING_PROBLEM}: {c['id']} passes {rid}, the text says no candidate does"
                for c in scope if rid in c.get("passed", [])]
    bad = subject["fails"] + (subject["warnings"] if verb == "avoid" else [])
    if rid in bad:
        return []
    status = _status(subject, rid)
    if status == "pass":
        return [f"{checks.WORDING_PROBLEM}: {subject['id']} passes {rid}, the text says it does not"]
    return [f"{checks.WORDING_PROBLEM}: {subject['id']} does not fail {rid} (its status is {status}), "
            f"the text says it does not {verb} it"]


def chat_sentences(text: str) -> list[str]:
    import chat
    return chat._sentences(text)


def flagged_for(checked: dict):
    """sentence -> the rules with warn / fail of the candidates it names (else the named one)."""
    by_id = {c["id"]: c for c in checked["candidates"]}
    default = checked["recommended_id"] or checked["least_bad_id"]

    def flagged(sentence: str) -> set[str]:
        ids = [i for i in CANDIDATE_ID.findall(sentence) if i in by_id] or [default]
        return {rid for i in ids for rid in by_id[i]["fails"] + by_id[i]["warnings"]}
    return flagged


def statuses_for(checked: dict):
    """sentence -> {rule id: status} of the first candidate it names (else the recommended one)."""
    by_id = {c["id"]: c for c in checked["candidates"]}
    default = checked["recommended_id"] or checked["least_bad_id"]

    def statuses(sentence: str) -> dict[str, str]:
        ids = [i for i in CANDIDATE_ID.findall(sentence) if i in by_id] or [default]
        c = by_id[ids[0]]
        return {rid: _status(c, rid) for rid in checks.WX_RULES}
    return statuses


def weather_values_for(checked: dict):
    """sentence -> {rule id: {"limit", "caution"}} of the candidate it names (else the recommended one),
    from its R-WX rule rows. A passed rule has no row; every candidate has the same limits (one request),
    so another candidate's row fills in."""
    by_id = {c["id"]: c for c in checked["candidates"]}
    default = checked["recommended_id"] or checked["least_bad_id"]
    common = {}
    for c in checked["candidates"]:
        common.update(checks.weather_values_from_rows(c.get("rules", [])))

    def values(sentence: str) -> dict:
        ids = [i for i in CANDIDATE_ID.findall(sentence) if i in by_id] or [default]
        return {**common, **checks.weather_values_from_rows(by_id[ids[0]].get("rules", []))}
    return values


def make_repair(checked: dict):
    def repair(out: dict, problems: list[str]) -> dict | None:
        """After the retry, like the chat: if the ONLY problems left are safety claims, evaluative
        words without a warn / fail status or values wrongly said to be over their limit (exceed
        check), drop those sentences; the rest is checked again (every check)."""
        exceed = [p for p in problems if p.startswith(checks.EXCEED_PROBLEM)]
        others = [p for p in problems if p not in exceed]
        if others and not checks.only_strippable(others):
            return None                     # any other problem: no repair, the run fails
        text = out["explanation"]
        if others:
            text = checks.drop_bad_sentences(text, flagged_for(checked))
        if exceed:                          # a value wrongly said to be over its limit: drop that sentence
            text = checks.drop_exceed_sentences(text, statuses_for(checked))
        # a dropped sentence may have been the only one citing a rule: keep the rules still cited
        return {**out, "explanation": text, "cited_rules": [r for r in out["cited_rules"] if r in text]}
    return repair


def make(checked: dict, model: str) -> LLMAgent:
    return LLMAgent(NAME, model, SYSTEM, make_tools(), schemas.EXPLANATION, make_check(checked),
                    repair=make_repair(checked), max_llm_calls=5, max_tool_calls=5)
