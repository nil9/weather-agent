"""Multi-agent voyage planning (APEM: appraisal, planning, execution, monitoring; IMO A.893(21)).

One file per agent; the principle stays: code decides and checks, LLMs plan and explain.
  appraisal.py     LLM: gathers the facts (vessel, area, weather, zones, depth) -> appraisal
  planner.py       LLM: decides which candidate routes to compute -> plan
  checker.py       code only: every candidate against the rulebook, ranking -> checked
  explainer.py     LLM: explains the checker's recommendation (explain only), cites rule ids -> explanation
  orchestrator.py  code: runs the stages, validates every hand-over, limits, trace
Shared: llm_agent.py (the loop), schemas.py (hand-overs), checks.py (guardrails), context.py.
Execution and monitoring (sailing the route, updating it underway) are not modelled; the stage-by-stage
coverage against docs/Ship_Voyage_Planning.txt is in docs/architecture.md, section 7.
"""
