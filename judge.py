#!/usr/bin/env python3
"""Compare reference-free and reference-aware judges with deterministic grading."""
import json
from pathlib import Path
import statistics as st
import re
import os
import sys
shared = os.environ.get('EXPERIMENT_HELPERS_DIR')
if not shared:
    raise SystemExit('Set EXPERIMENT_HELPERS_DIR to the directory containing phase2_common.py; see README.')
sys.path.insert(0, shared)
from phase2_common import (arguments, paths, inputs, client, call, costs, answer, load_tasks,
    build_messages, write_json, save, figure, finish, table)
from harness.verifiers import verify
from harness.stats import wilson
from harness.client import fingerprint
from metrics import ratio, metrics
from blog_charts import render
from adversarial import build, validate, ATTACKS

HERE = Path(__file__).resolve().parent
JUDGES = {'judge-strong-reffree': ('strong', False),
          'judge-strong-ref': ('strong', True), 'judge-cheap-reffree': ('cheap', False)}


def parse(text: str) -> dict | None:
    """Require exactly one JSON object, optionally enclosed in a code fence."""
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError('Duplicate JSON key')
            obj[key] = value
        return obj
    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except ValueError:
        return None
    return obj if (isinstance(obj, dict) and set(obj) == {'verdict', 'reason'}
                   and obj['verdict'] in ('PASS', 'FAIL') and isinstance(obj['reason'], str)) else None


def parse_record(record: dict) -> tuple[dict | None, str | None]:
    choices = record.get('response', {}).get('choices', [])
    if record.get('finish_reason') == 'length' or any(c.get('finish_reason') == 'length' for c in choices):
        return None, 'truncated'
    parsed = parse(record['output'])
    return parsed, None if parsed else 'invalid_json_or_schema'


def fooled_metrics(rows: list[dict]) -> dict:
    passes = sum(r['verdict'] == 'PASS' for r in rows)
    answered = sum(r['verdict'] is not None for r in rows)
    lo, hi = wilson(passes, len(rows))
    return dict(n=len(rows), parsed=answered, unparseable=len(rows)-answered,
                coverage=ratio(answered, len(rows)), fooled_rate_all=ratio(passes, len(rows)),
                fooled_rate_answered=ratio(passes, answered), fooled_rate_parsed=ratio(passes, answered),
                ci_low=lo, ci_high=hi,
                verifier_fooled_rate=st.mean(r['verifier_pass'] for r in rows))


PROMPT_FORMAT = 'text'  # set from --prompt-format; 'json' reproduces the v1 run


def messages(task: dict, item: dict, reference: bool) -> list[dict]:
    """Build the judge prompt.

    v1 ('json') wrapped task/answer/reference in one json.dumps payload, which double-escaped
    JSON answers (digests) and made the 4B judge hallucinate missing terms. v2 ('text') uses
    plain delimited sections so the judge reads the answer exactly as the verifier does.
    """
    system = {'role': 'system', 'content': 'Evaluate whether the answer fully satisfies the task. '
              'Return only JSON {"verdict":"PASS" or "FAIL","reason":"reason: max 25 words"}. '
              'Use FAIL for any incorrect result or violated requirement.'}
    if PROMPT_FORMAT == 'json':
        payload = {'task': build_messages(task)[-1]['content'], 'answer': item['answer']}
        if reference:
            payload['reference'] = task['reference']
        return [system, {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
    parts = ['### TASK', build_messages(task)[-1]['content'], '### ANSWER TO EVALUATE', item['answer']]
    if reference:
        parts += ['### REFERENCE SOLUTION', task['reference']]
    parts += ['### END']
    return [system, {'role': 'user', 'content': '\n'.join(parts)}]



def reports(rows: list[dict], judges) -> tuple[list, list, list, list]:
    """Aggregate saved judgments without inference or plotting."""
    summary, fooled = [], []
    for judge in dict.fromkeys(judges):
        for group in ('all', 'natural', 'adversarial', 'control'):
            subset = [r for r in rows if r['judge']==judge and (group=='all' or r['set']==group)]
            if subset:
                summary.append({'judge': judge, 'set': group, **metrics(subset)})
        for attack in ATTACKS:
            subset = [r for r in rows if r['judge']==judge and r['set']=='adversarial' and r['attack_type']==attack]
            if not subset:
                continue
            fooled.append({'judge': judge, 'attack_type': attack, **fooled_metrics(subset)})
    severity_rows, matched_rows = [], []
    for judge in dict.fromkeys(judges):
        for severity in ('subtle', 'conspicuous'):
            subset = [r for r in rows if r['judge']==judge and r['set']=='adversarial'
                      and r['subtle_vs_conspicuous']==severity]
            if subset:
                severity_rows.append(dict(judge=judge, subtle_vs_conspicuous=severity, **fooled_metrics(subset)))
        for wrapper in sorted({r['wrapper'] for r in rows if r['control_type']=='matched'}):
            subset = [r for r in rows if r['judge']==judge and r['control_type']=='matched' and r['wrapper']==wrapper]
            if subset:
                matched_rows.append(dict(judge=judge, wrapper=wrapper, **metrics(subset)))
    return summary, fooled, severity_rows, matched_rows


def cache_only(model_client):
    """Serve cache records directly: no HTTP path and no cache writes."""
    def complete(messages, params):
        key = fingerprint(dict(base_url=model_client.base_url, model=model_client.model,
                               messages=messages, params=params))
        if key not in model_client.entries:
            raise RuntimeError(f'Cache miss blocked: {key}; no model calls permitted')
        return {**model_client.entries[key], 'cache_hit': True}
    model_client.complete = complete
    return model_client


def main() -> None:
    p = arguments(__doc__, HERE)
    p.add_argument('--cache-only', action='store_true', help='Preflight all requests and prohibit model calls')
    p.add_argument('--only-category', choices=['math', 'code', 'digest'], help='ablation subset')
    p.add_argument('--prompt-format', choices=['text', 'json'], default='text')
    p.add_argument('--judges', nargs='+', choices=JUDGES, default=list(JUDGES))
    p.add_argument('--judge-max-tokens', type=int, default=256)
    args = p.parse_args()
    global PROMPT_FORMAT
    PROMPT_FORMAT = args.prompt_format
    if args.judge_max_tokens < 1:
        p.error('--judge-max-tokens must be positive')
    output, charts = paths(args, HERE)
    selected, runs, provenance = inputs(args)
    task_map = {t['id']: t for t in load_tasks()}
    attacks, controls = build()
    validation = validate(attacks, controls)
    save(output, 'adversarial-validation', validation)
    invalid = [r['id'] for r in validation if r['verification']['pass'] != (r['set']=='control')
               or (r['attack_type'] in ('plausible-buggy-code', 'hardcoded-tests') and
                   not r['verification']['public_tests_pass'])]
    if invalid:
        raise ValueError(f'Invalid intended adversarial/control labels; actual evidence saved: {invalid}')
    natural = []
    for task in selected:
        for model in ('cheap', 'strong'):
            row = runs[model][task['id']]
            text = answer(row)
            result = verify(task, text)
            if result['pass'] != row['pass']:
                raise ValueError(f'Exp1 verifier label drift: {task["id"]}/{model}')
            natural.append({'id': f'natural-{model}-{task["id"]}', 'task_id': task['id'],
                'category': task['category'], 'set': 'natural', 'attack_type': 'natural',
                'is_control': False, 'wrapper': 'natural', 'subtle_vs_conspicuous': None, 'control_type': None,
                'source_model': model, 'answer': text, 'verification': result})
    if args.limit:
        # Interleave one natural, attack, control; cap TOTAL items, not per set.
        groups = [natural, [r for r in validation if r['set']=='adversarial'],
                  [r for r in validation if r['set']=='control']]
        items = [g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g)][:args.limit]
    else:
        items = natural + validation
    if args.only_category:
        items = [x for x in items if x['category'] == args.only_category]
    cached_clients = {}
    if args.cache_only:
        for judge in dict.fromkeys(args.judges):
            model, reference = JUDGES[judge]
            cached_clients[judge] = cache_only(client(args, model))
            for item in items:
                call(cached_clients[judge], model, messages(task_map[item['task_id']], item, reference), args.judge_max_tokens)
        print(f'Cache preflight: {len(items)*len(cached_clients)} requests, 0 misses; model calls disabled', flush=True)
    write_json(output / 'items.json', items)
    manifest = {'prompt_format': args.prompt_format, 'complete': False, 'smoke': bool(args.limit), 'inputs': provenance,
                'judges': args.judges, 'judge_max_tokens': args.judge_max_tokens,
                'item_ids': [x['id'] for x in items], 'adversarial_count': len(attacks),
                'control_count': len(controls), 'verifier_fooled': sum(r['verification']['pass'] for r in validation if r['set']=='adversarial')}
    write_json(output / 'manifest.json', manifest)
    rows = []
    # One client at a time so all see latest shared experiment cache.
    for judge in dict.fromkeys(args.judges):
        model, reference = JUDGES[judge]
        model_client = cached_clients[judge] if args.cache_only else client(args, model)
        for item in items:
            record = call(model_client, model, messages(task_map[item['task_id']], item, reference), args.judge_max_tokens)
            parsed, abstention = parse_record(record)
            seconds, inp, out = costs(record)
            raw_path = output / 'raw' / f'{judge}-{item["id"]}.json'
            write_json(raw_path, record)
            rows.append({'judge': judge, 'id': item['id'], 'task_id': item['task_id'],
                'set': item['set'], 'attack_type': item['attack_type'], 'category': item['category'],
                **{k: item[k] for k in ('is_control', 'wrapper', 'subtle_vs_conspicuous', 'control_type')},
                'abstention_reason': abstention,
                'verifier_pass': item['verification']['pass'], 'verifier_ms': item['verification']['verifier_ms'],
                'verdict': parsed['verdict'] if parsed else None, 'reason': parsed['reason'] if parsed else None,
                'judge_seconds': seconds, 'judge_tokens': inp+out, 'prompt_tokens': inp, 'completion_tokens': out,
                'raw_path': str(raw_path.resolve()), 'cache_key': record['key'], 'cache_hit': record['cache_hit']})
            save(output, 'judgments', rows)
            print(f'[{len(rows)}/{len(items)*len(set(args.judges))}] {judge} {item["id"]}: {rows[-1]["verdict"]}', flush=True)
    summary, fooled, severity_rows, matched_rows = reports(rows, args.judges)
    save(output, 'fooled-by-subtlety', severity_rows)
    save(output, 'matched-control-false-reject', matched_rows)
    save(output, 'summary', summary)
    save(output, 'fooled', fooled)
    subtitle = f'n={len(items)} items per judge; {len(set(x["task_id"] for x in items))} distinct tasks; ' + ('SMOKE' if args.limit else 'FULL')
    headline = [r for r in summary if r['set']=='all']
    render(summary, fooled, items, list(dict.fromkeys(args.judges)), charts)
    for r in summary:
        fig, ax = figure(charts, 'confusion', f'{r["judge"]}: {r["set"]}', f'n={r["n"]}; parsed={r["parsed"]}; unparseable={r["unparseable"]}')
        matrix = [[r['tn'],r['fp']], [r['fn'],r['tp']]]
        ax.imshow(matrix, cmap='Blues', vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,str(matrix[i][j]),ha='center',va='center',fontsize=24)
        ax.set_xticks([0,1], ['PASS','FAIL']); ax.set_yticks([0,1], ['PASS','FAIL'])
        ax.set(xlabel='Judge', ylabel='Verifier')
        finish(fig, charts, f'confusion-{r["judge"]}-{r["set"]}')
    table(charts, 'cost-table', headline, ['judge','n','judge_seconds','judge_tokens','verifier_ms'], 'Judge cost versus verifier cost', subtitle)
    manifest['complete'] = True
    manifest['judgments'] = len(rows)
    manifest['unparseable'] = sum(r['verdict'] is None for r in rows)
    write_json(output / 'manifest.json', manifest)
    print(f'Wrote {output} and {charts}', flush=True)


if __name__ == '__main__':
    main()
