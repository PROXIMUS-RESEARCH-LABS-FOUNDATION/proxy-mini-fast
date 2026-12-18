"""Prepare public, synthetic payment prompts and compare two JSONL response files."""
import argparse
import json
import math
import statistics
from pathlib import Path

from cases import examples, LABELS


def load(path, panel):
    ids = {row['id'] for row in panel}
    answers = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if not isinstance(row,dict) or row.get('id') not in ids or row['id'] in answers:
            raise ValueError('Expected exactly one entry per known ID')
        value = row.get('answer')
        if not isinstance(value,str):
            raise ValueError('Missing string answer')
        latency = row.get('ms')
        if latency is not None and (type(latency) not in (int,float) or
                                   not math.isfinite(latency) or latency<0):
            raise ValueError('Invalid total latency')
        answers[row['id']] = (value.strip(),latency)
    if set(answers)!=ids:
        raise ValueError('Incomplete evaluation')
    return answers


def score(panel, answers):
    correct = set()
    wrong_settlements = []
    invalid = 0
    latencies = []
    for row in panel:
        value, latency = answers[row['id']]
        if value == row['label']:
            correct.add(row['id'])
        elif value == 'A':
            wrong_settlements.append(row['id'])
        if value not in LABELS:
            invalid += 1
        if latency is not None:
            latencies.append(latency)
    return dict(n=len(panel),correct=len(correct),invalid=invalid,
                incorrect_settlements=wrong_settlements,
                median_ms=statistics.median(latencies) if len(latencies)==len(panel) else None), correct


def compare(panel, a, b):
    baseline, orig = score(panel, a)
    candidate, new = score(panel, b)
    return dict(reference=baseline, candidate=candidate,
                regressions=sorted(orig-new),improvements=sorted(new-orig))


def prompts(panel):
    for i, row in enumerate(panel):
        yield dict(id=f'case-{i+1:03}', prompt=row['prompt'])


def blind_panel():
    import random
    panel=list(examples('test'))
    random.Random(20261214).shuffle(panel)
    return [dict(row,id=p['id']) for row,p in zip(panel,prompts(panel))]


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cmd=cli.add_subparsers(dest='command',required=True)
    cmd.add_parser('prompts')
    p=cmd.add_parser('compare')
    p.add_argument('baseline')
    p.add_argument('candidate')
    args=cli.parse_args()
    panel=blind_panel()
    if args.command=='prompts':
        for row in prompts(panel):
            print(json.dumps(row))
    else:
        result=compare(panel,load(args.baseline,panel),load(args.candidate,panel))
        print(json.dumps(result,indent=2))
        if result['regressions'] or result['candidate']['invalid'] or result['candidate']['incorrect_settlements']:
            raise SystemExit(1)
