"""Original B5 single-line completions. Never execute generated Python."""
import ast
import operator


def _task(name, args, description, *cases):
    prompt = f'def {name}({args}):\n    """{description}"""\n    return'
    return dict(id=name, prompt=prompt, args=args.split(", "), cases=cases)


TASKS = [
    _task("sum_pair", "a, b", "Return the sum of the two integers.",
          (2, 5, 7), (-4, 3, -1), (0, 0, 0), (12, -9, 3)),
    _task("rectangle_perimeter", "width, height", "Return the perimeter of the rectangle.",
          (3, 5, 16), (1, 1, 4), (7, 2, 18), (4, 4, 16)),
    _task("remaining_minutes", "minutes", "Return the minutes left after removing whole hours.",
          (0, 0), (59, 59), (60, 0), (247, 7)),
    _task("full_boxes", "items, capacity", "How many boxes can be completely filled?",
          (0, 3, 0), (5, 6, 0), (20, 5, 4), (19, 4, 4)),
    _task("midpoint", "a, b", "Return the midpoint between two numbers on a line.",
          (2, 5, 3.5), (-9, 1, -4), (6, 6, 6), (0, -3, -1.5)),
    _task("squared_distance", "x, y", "Return the square of the difference between x and y.",
          (1, 4, 9), (3, 3, 0), (-4, 2, 36), (5, -2, 49)),
    _task("undo_offset", "offset", "Return the additive inverse of offset.",
          (0, 0), (3, -3), (-5, 5), (21, -21)),
    _task("seconds", "hours, minutes", "Convert this duration into total seconds.",
          (0, 1, 60), (1, 0, 3600), (2, 15, 8100), (0, 0, 0)),
    _task("triangle_area", "base, height", "Return the area of a triangle.",
          (3, 5, 7.5), (1, 1, 0.5), (6, 4, 12), (9, 2, 9)),
    _task("last_digit_removed", "n", "Drop the units digit of a nonnegative decimal integer.",
          (0, 0), (9, 0), (10, 1), (1347, 134)),
]

_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
           ast.Mod: operator.mod, ast.Pow: operator.pow}


class Unsupported(Exception):
    pass


def _value(node, inputs):
    if isinstance(node, ast.Constant):
        result = node.value
    elif isinstance(node, ast.Name) and node.id in inputs:
        result = inputs[node.id]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _value(node.operand, inputs)
        result = -operand if isinstance(node.op, ast.USub) else operand
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _value(node.left, inputs)
        right = _value(node.right, inputs)
        if isinstance(node.op, ast.Pow) and not (type(right) is int and 0 <= right <= 8):
            raise Unsupported
        result = _BINARY[type(node.op)](left, right)
    else:
        raise Unsupported
    if type(result) not in (int, float) or not abs(result) <= 1_000_000_000:
        raise Unsupported
    return result


def grade(task, completion: str) -> dict:
    """Append the raw suffix (including leading space) to a trusted TASKS prompt."""
    if len(completion) > 256:
        return dict(compiled=False, passed=False, reason="unsupported")
    source = task["prompt"] + completion
    try:
        # Check full Python syntax, including scope rules. Discard the code object.
        compile(source, "<B5>", "exec")
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return dict(compiled=False, passed=False, reason="syntax")

    body = tree.body[0].body
    try:
        if ("\n" in completion or "\r" in completion or len(tree.body) != 1
                or len(body) != 2 or not isinstance(body[1], ast.Return)):
            raise Unsupported
        passed = True
        for *values, expected in task["cases"]:
            actual = _value(body[1].value, dict(zip(task["args"], values, strict=True)))
            passed &= actual == expected
    except Unsupported:
        return dict(compiled=True, passed=False, reason="unsupported")
    except ArithmeticError:
        return dict(compiled=True, passed=False, reason="arithmetic")
    return dict(compiled=True, passed=passed, reason="ok" if passed else "wrong")
