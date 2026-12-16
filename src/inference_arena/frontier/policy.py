import ast
import math
import operator

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: lambda x, y: x / y if abs(y) >= 1e-8 else 0.0,
    ast.Lt: operator.lt,
    ast.Gt: operator.gt,
    ast.LtE: operator.le,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
RULES = (
    "Submit a JSON object of numeric expression strings. Each expression supports its listed variables, "
    "decimal constants, + - * /, comparisons, min(a,b), max(a,b), abs(x), and Python's a if test else b. "
    "Division near zero returns zero. Results saturate at +/-1e9. Limit 320 characters and 80 AST nodes per field."
)


def bounded(value):
    return min(1e9, max(-1e9, value))


def expression(text, fields):
    if type(text) is not str or not text.isascii() or not 1 <= len(text) <= 320:
        raise ValueError("Expected a short expression string")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise ValueError("Expression is too complex")

    def build(node):
        match node:
            case ast.Constant(value=n) if (
                type(n) in (float, int) and math.isfinite(n) and abs(n) <= 1e9
            ):
                return lambda _: float(n)
            case ast.Name(id=k) if k in fields:
                return operator.itemgetter(k)
            case ast.UnaryOp(op=ast.USub(), operand=a):
                arg = build(a)
                return lambda s: -arg(s)
            case (
                ast.BinOp(left=a, op=op, right=b)
                | ast.Compare(left=a, ops=[op], comparators=[b])
            ) if type(op) in BINARY:
                f, left, right = BINARY[type(op)], build(a), build(b)
                return lambda s: bounded(f(left(s), right(s)))
            case ast.Call(func=ast.Name(id=fn), args=[a, b], keywords=[]) if fn in (
                "min",
                "max",
            ):
                combine = min if fn == "min" else max
                left, right = build(a), build(b)
                return lambda s: combine(left(s), right(s))
            case ast.Call(func=ast.Name(id="abs"), args=[a], keywords=[]):
                arg = build(a)
                return lambda s: abs(arg(s))
            case ast.IfExp(test=t, body=a, orelse=b):
                test, left, right = build(t), build(a), build(b)
                return lambda s: left(s) if test(s) else right(s)
            case _:
                raise ValueError(
                    f"Unsupported expression. Available variables: {', '.join(fields)}"
                )

    return build(tree.body)


def compile_policy(schema, candidate):
    if not isinstance(candidate, dict) or candidate.keys() != schema.keys():
        raise ValueError(f"Expected exactly {list(schema)}")
    return {k: expression(candidate[k], names.split()) for k, names in schema.items()}
