import ast

LAYOUT = {
    "variables": "p is the physical page, t is the logical token, h is the query head, lane is the output channel",
    "formula": "((p * 16 + t % 16) * 2 + h // 4) * 64 + lane",
    "domain": "Natural numbers, h < 8 and lane < 64. No machine overflow is modeled.",
    "syntax": "p, t, h, lane, constants 0..65536, addition, multiplication by a constant, // or % with a positive constant",
}


def translate(text):
    if (
        not isinstance(text, str)
        or not text.isascii()
        or not 1 <= len(text) <= 256
        or "#" in text
    ):
        raise ValueError("Expected a short index expression")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid index expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Index expression too complex")

    def visit(node):
        match node:
            case ast.Name(id=k) if k in ("p", "t", "h", "lane"):
                return k
            case ast.Constant(value=n) if type(n) is int and 0 <= n <= 65536:
                return str(n)
            case ast.BinOp(left=x, op=ast.Add(), right=y):
                return f"({visit(x)} + {visit(y)})"
            case ast.BinOp(left=x, op=ast.Mult(), right=y) if isinstance(
                x, ast.Constant
            ) or isinstance(y, ast.Constant):
                return f"({visit(x)} * {visit(y)})"
            case ast.BinOp(left=x, op=op, right=ast.Constant(value=n)) if (
                type(op) in (ast.FloorDiv, ast.Mod)
                and type(n) is int
                and 1 <= n <= 65536
            ):
                return (
                    f"({visit(x)} {'/' if isinstance(op, ast.FloorDiv) else '%'} {n})"
                )
            case _:
                raise ValueError(LAYOUT["syntax"])

    return visit(tree.body)
