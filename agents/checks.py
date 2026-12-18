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

EXCEED = re.compile(r"\b(exceed\w*|surpass\w*|(above|over|beyond) (the|its|their|this) (\w+ )?limits?)\b", re.I)
BFT = re.compile(r"\b(?:Beaufort|Bft)\s*(\d{1,2})\b", re.I)


WX_BFT_RULES = ("R-WX-01", "R-WX-02")    # the rules a Beaufort value is about (wind, gusts)
STATUS_WHY = {
    "warn": "{rid} is a warn because Beaufort {v} is at the caution level, not over the limit",
    "pass": "{rid} passes: Beaufort {v} is within the limit",
}


def exceed_problems(text: str, statuses=None) -> list[str]:
    """'Beaufort 5 ... exceeding the limit of Beaufort 8': a value can't exceed a larger limit.
    In a sentence that says something exceeds, the first Beaufort value must be above the last.
    statuses(sentence) -> {rule id: status} (optional) only makes the message name the real status
    of the Beaufort rule; what is accepted or rejected doesn't depend on it."""
    problems = []
    for sentence in chat._sentences(text):
        values = [int(v) for v in BFT.findall(sentence)]
        m = EXCEED.search(sentence)
        if m and len(values) >= 2 and values[0] <= values[-1]:
            phrase = sentence[m.start():].split(",")[0].split("(")[0].strip().rstrip(".")
            why = ""
            if statuses is not None:
                status = statuses(sentence)
                rid = next((r for r in WX_BFT_RULES if r in sentence), WX_BFT_RULES[0])
                if status.get(rid) in STATUS_WHY:
                    why = "; " + STATUS_WHY[status[rid]].format(rid=rid, v=values[0])
            problems.append(f"{WORDING_PROBLEM}: '{phrase}' is wrong, Beaufort {values[0]} does not exceed "
                            f"Beaufort {values[-1]}{why}")
    return problems
