"""Architecture 3: an agent (LangGraph) that chooses its own searches and calculations.

    START -> agent -> tools -> agent -> ... -> END
"""
import operator
from typing import Annotated, Literal, Optional, TypedDict
from langgraph.graph import StateGraph, START, END
from pydantic import BaseModel
from .llm import call_json, Answer
from . import tools as T

MAX_STEPS = 6      # hard limit on agent turns, so it can never loop forever


class Step(BaseModel):
    """What the model must return on every turn: one thought and one action."""
    thought: str
    action: Literal["search", "calculate", "answer"]
    action_input: str = ""            # search query or arithmetic expression
    answer: str = ""                  # the last three are used only when action = "answer"
    section: Optional[str] = None
    found: bool = True


class AgentState(TypedDict):
    question: str
    notes: Annotated[list, operator.add]       # everything done so far (the agent's memory)
    llm_calls: Annotated[list, operator.add]
    retrieved: Annotated[list, operator.add]   # chunk ids
    trace: Annotated[list, operator.add]       # short log, used for failure analysis
    steps_left: int
    step: Optional[Step]                       # latest decision
    retries: int                               # used only by Arch 4


PROMPT = """You answer questions about four essays by using tools, one action per turn.
Essays: brain (whole-brain modelling), neanderthal (Neanderthals in science and fiction),
alphafold (AI as a scientific tool), hartz (Louis Hartz and American liberalism).

Actions:
- search: action_input = a short search query. Returns the 5 best passages.
- calculate: action_input = an arithmetic expression, e.g. 2010 - 1856
- answer: finish. Fill in answer, section (passage ids used) and found.

Rules:
- Search before you answer, and use ONLY what the passages say.
- If the question has several parts or several essays, search for each part separately.
- Use calculate for any arithmetic, and show the numbers you used in the answer.
- If two different searches do not show the answer, use action "answer" with found=false
  and answer exactly "Not stated in the documents."

Question: {question}

Work so far:
{notes}

{reminder}"""


def agent_node(state: AgentState) -> dict:
    """Ask the model for its next action."""
    last = state["steps_left"] <= 1
    reminder = ('This is your last turn: you must use action "answer" now.' if last
                else f"Turns left: {state['steps_left']}. Choose the next action.")
    prompt = PROMPT.format(question=state["question"], reminder=reminder,
                           notes="\n\n".join(state["notes"]) or "(nothing yet)")
    step, call = call_json(prompt, Step, tag="agent")
    update = {"step": step, "llm_calls": [call], "steps_left": state["steps_left"] - 1}
    if step is None:                                   # reply was not valid JSON
        update["notes"] = ["Your last reply was not valid JSON. Follow the schema."]
        update["trace"] = ["invalid JSON"]
    return update


def tool_node(state: AgentState) -> dict:
    """Run the action the model asked for and write the result into the notes."""
    s = state["step"]
    if s.action == "search":
        result, ids = T.search(s.action_input)
    else:
        result, ids = T.calculate(s.action_input), []
    line = f"{s.action}({s.action_input})"
    return {"notes": [f"Thought: {s.thought}\nAction: {line}\nResult:\n{result}"],
            "retrieved": ids,
            "trace": [line if ids else f"{line} = {result}"]}


def route(state: AgentState) -> str:
    """Conditional edge: where to go after the agent node."""
    s = state["step"]
    if s is not None and s.action == "answer":
        return "done"
    if state["steps_left"] <= 0:
        return "done"                                  # out of turns
    return "agent" if s is None else "tools"


def final_answer(state: AgentState) -> Optional[Answer]:
    s = state["step"]
    if s is None or s.action != "answer":
        return None                                    # never finished: counts as a failure
    return Answer(answer=s.answer, section=s.section, found=s.found)


def start_state(question: str) -> dict:
    return {"question": question, "notes": [], "llm_calls": [], "retrieved": [], "trace": [],
            "steps_left": MAX_STEPS, "step": None, "retries": 0}


def to_result(state: AgentState) -> dict:
    return {"answer": final_answer(state), "llm_calls": state["llm_calls"],
            "retrieved": list(dict.fromkeys(state["retrieved"])), "trace": state["trace"]}


def build():
    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", tool_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "agent": "agent", "done": END})
    g.add_edge("tools", "agent")
    return g.compile()


_GRAPH = None

def run(question: str) -> dict:
    global _GRAPH
    if _GRAPH is None:
        _GRAPH = build()
    return to_result(_GRAPH.invoke(start_state(question), {"recursion_limit": 50}))
