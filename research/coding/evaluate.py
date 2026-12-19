"""Score trace answers, regression tests and Python patches without running model code."""
import argparse
import ast
import json
import math
import operator
import statistics
from pathlib import Path

from cases import blind_panel, prompts


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub,
          ast.BitAnd: operator.and_, ast.BitOr: operator.or_}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
           ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def expression(source, fields):
    """Build a closed interpreter over bools and small ints. Check even unreachable nodes."""
    if not source or len(source) > 384 or len(source.splitlines()) != 1 or "#" in source:
        raise ValueError("Expected one short expression")
    tree = ast.parse(source, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Expression too large")

    def visit(node):
        if isinstance(node, ast.Name) and node.id in fields:
            return lambda env: env[node.id]
        if isinstance(node, ast.Constant) and type(node.value) in (int, bool) and 0 <= node.value <= 255:
            return lambda env: node.value
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            inner = visit(node.operand)
            return lambda env: not inner(env)
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            fn = BINARY[type(node.op)]
            lhs, rhs = visit(node.left), visit(node.right)
            return lambda env: fn(lhs(env), rhs(env))
        if isinstance(node, ast.BoolOp):
            operands = [visit(item) for item in node.values]
            is_or = isinstance(node.op, ast.Or)

            def boolean(env):
                for item in operands:
                    value = item(env)
                    if bool(value) == is_or:
                        return value
                return value
            return boolean
        if isinstance(node, ast.Compare) and all(type(op) in COMPARE for op in node.ops):
            ops = [COMPARE[type(op)] for op in node.ops]
            operands = [visit(node.left)] + [visit(x) for x in node.comparators]

            def compare(env):
                values = [item(env) for item in operands]
                return all(fn(x, y) for fn, x, y in zip(ops, values, values[1:]))
            return compare
        raise ValueError("Unsupported expression")

    solve = visit(tree.body)
    return lambda args: solve(dict(zip(fields, args)))


def same(x, y):
    return type(x) is type(y) and x == y


def failures(case):
    before = expression(case.original, case.domains)
    after = expression(case.fixed, case.domains)
    return [i for i, args in enumerate(case.inputs()) if not same(before(args), after(args))]


def unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def correct(row, answer):
    case = row["case"]
    target = expression(case.fixed, case.domains)
    if row["task"] == "patch":
        patch = expression(answer, case.domains)
        return all(same(patch(args), target(args)) for args in case.inputs())

    value = json.loads(answer, object_pairs_hook=unique_object)
    if row["task"] == "trace":
        if type(value) is not list or any(type(i) is not int for i in value):
            raise ValueError("Expected a list of integer indices")
        return sorted(value) == failures(case)

    if (type(value) is not dict or set(value) != {"args", "want"}
            or type(value["args"]) is not list or type(value["want"]) not in (int, bool)):
        raise ValueError("Expected a regression test")
    args = value["args"]
    if len(args) != len(case.domains) or not all(
        any(same(x, choice) for choice in domain)
        for x, domain in zip(args, case.domains.values())
    ):
        raise ValueError("Arguments outside the input domains")
    before = expression(case.original, case.domains)
    return same(value["want"], target(args)) and not same(value["want"], before(args))


def load(path, panel):
    ids = {row["id"] for row in panel}
    answers = {}
    with Path(path).open(encoding="utf-8") as records:
        for line in records:
            row = json.loads(line, object_pairs_hook=unique_object)
            if (not isinstance(row, dict) or not isinstance(row.get("id"), str)
                    or row["id"] not in ids or row["id"] in answers):
                raise ValueError("Expected exactly one entry per known ID")
            value = row.get("answer")
            if not isinstance(value, str):
                raise ValueError("Missing string answer")
            ms = row.get("ms")
            if ms is not None and (type(ms) not in (int, float) or ms < 0 or
                                   ms > 1e15 or not math.isfinite(ms)):
                raise ValueError("Invalid total latency")
            answers[row["id"]] = (value.strip(), ms)
    if set(answers) != ids:
        raise ValueError("Incomplete evaluation")
    return answers


def score(panel, answers):
    passed = set()
    invalid = []
    latencies = []
    by_task = {}
    for row in panel:
        key = row["id"]
        value, latency = answers[key]
        counts = by_task.setdefault(row["task"], {"correct": 0, "n": 0})
        counts["n"] += 1
        try:
            if len(value) > 2048:
                raise ValueError("Answer too long")
            if correct(row, value):
                passed.add(key)
                counts["correct"] += 1
        except (ValueError, SyntaxError, RecursionError):
            invalid.append(key)
        if latency is not None:
            latencies.append(latency)
    return dict(n=len(panel), correct=len(passed), by_task=by_task,
                failed=sorted(set(answers) - passed), invalid=sorted(invalid),
                median_ms=statistics.median(latencies) if len(latencies) == len(panel) else None), passed


def compare(panel, a, b):
    baseline, orig = score(panel, a)
    candidate, new = score(panel, b)
    # A gain on a new problem must not hide a lost answer in the overlap count.
    minimum = (92 * len(orig) + 99) // 100 if orig else None
    return dict(reference=baseline, candidate=candidate,
                score_retention_pct=round(100 * len(new) / len(orig), 3) if orig else None,
                retained_answers=len(orig & new), minimum_correct_for_92_pct=minimum,
                meets_92_pct=len(new) >= minimum if orig else None,
                regressions=sorted(orig - new), improvements=sorted(new - orig))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="command", required=True)
    cmd.add_parser("prompts")
    p = cmd.add_parser("compare")
    p.add_argument("baseline")
    p.add_argument("candidate")
    p.add_argument("--check-retention", action="store_true",
                   help="check 92%% score retention instead of demanding a perfect candidate")
    args = cli.parse_args()
    panel = blind_panel()
    if args.command == "prompts":
        for row in prompts(panel):
            print(json.dumps(row))
        return 0
    try:
        result = compare(panel, load(args.baseline, panel), load(args.candidate, panel))
    except (OSError, ValueError, RecursionError) as error:
        cli.error(str(error))
    print(json.dumps(result, indent=2))
    if args.check_retention:
        return int(result["meets_92_pct"] is not True)
    return int(bool(result["candidate"]["failed"]))


if __name__ == "__main__":
    raise SystemExit(main())
