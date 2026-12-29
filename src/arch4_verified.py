"""Architecture 4: the same agent as Arch 3, plus a verifier that checks the draft answer.

    START -> agent <-> tools
               |
               v
            verify -> END          (draft supported, or no retries left)
               |
               +----> agent        (draft rejected: try again with the feedback)
"""
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel
from .llm import call_json
from .arch3_agent import (AgentState, agent_node, tool_node, route, final_answer,
                          start_state, to_result)

MAX_RETRIES = 1        # how many times a draft may be sent back
RETRY_STEPS = 4        # extra agent turns after a rejection


class Verdict(BaseModel):
    supported: bool
    problem: str = ""     # what is wrong or missing, empty if supported


PROMPT = """You are a strict checker. Decide whether the draft answer is acceptable.

Reject it (supported=false) if any of these is true:
- a claim in the draft is not supported by the evidence
- the draft does not answer every part of the question
- a calculation uses the wrong numbers or has the wrong result
- the draft says "Not stated in the documents." but the evidence does contain the answer
Otherwise accept it (supported=true). If you reject it, say in one sentence what to fix.

Question: {question}

Evidence collected by the agent:
{notes}

Draft answer: {draft}"""


def verify_node(state: AgentState) -> dict:
    draft = final_answer(state)
    text = draft.answer if draft else "(no answer was produced)"
    verdict, call = call_json(PROMPT.format(question=state["question"], draft=text,
                              notes="\n\n".join(state["notes"]) or "(none)"), Verdict, tag="verify")
    ok = verdict is None or verdict.supported          # unreadable verdict: keep the draft
    update = {"llm_calls": [call], "trace": ["verify: ok" if ok else f"verify: rejected - {verdict.problem}"]}
    if not ok and state["retries"] < MAX_RETRIES:
        update["notes"] = [f"Your draft answer was: {text}\nA checker rejected it: {verdict.problem}\n"
                           "Fix this. Search again if you need more evidence."]
        update["retries"] = state["retries"] + 1
        update["steps_left"] = RETRY_STEPS
        update["step"] = None                          # None = "go back to the agent"
    return update


def after_verify(state: AgentState) -> str:
    return "retry" if state["step"] is None and state["steps_left"] > 0 else "done"


def build():
    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tool_node)
    g.add_node("verify", verify_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "agent": "agent", "done": "verify"})
    g.add_edge("tools", "agent")
    g.add_conditional_edges("verify", after_verify, {"retry": "agent", "done": END})
    return g.compile()


_GRAPH = None

def run(question: str) -> dict:
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build()
    return to_result(_GRAPH.invoke(start_state(question), {"recursion_limit": 50}))
