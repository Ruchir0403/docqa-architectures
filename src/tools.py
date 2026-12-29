"""The two tools the agents (Arch 3 and 4) can use: search and calculate."""
import ast, operator
from .retriever import Retriever, format_hits

_R = None

def search(query: str) -> tuple[str, list[str]]:
    """Semantic search over the essays. Returns (passages as text, chunk ids)."""
    global _R
    if _R is None:
        _R = Retriever()
    hits = _R.search(query)
    return format_hits(hits), [h["id"] for h in hits]


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}

def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / ** are allowed")

def calculate(expression: str) -> str:
    """Safe calculator. Errors are returned as text so the agent can fix its input."""
    try:
        clean = expression.replace(",", "").replace("^", "**").strip()
        return str(_eval(ast.parse(clean, mode="eval").body))
    except Exception as e:
        return f"Error: {e}"
