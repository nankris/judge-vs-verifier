#!/usr/bin/env python3
"""Compare saved JSON-v1 and text-v2 judgments on identical item cohorts; no inference."""
import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
from blog_charts import NAMES, COLORS, plt, save
from matplotlib.ticker import PercentFormatter
from metrics import metrics

HERE = Path(__file__).resolve().parent


def load_complete(path):
    manifest_path = path / 'manifest.json'
    if not manifest_path.exists():
        return None
    manifest = json.loads(manifest_path.read_text())
    if not manifest.get('complete'):
        return None
    rows = json.loads((path / 'judgments.json').read_text())
    expected = {(j, i) for j in manifest['judges'] for i in manifest['item_ids']}
    keys = [(r['judge'], r['id']) for r in rows]
    if len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError(f'{path}: complete manifest does not match judgment rows')
    return rows


def paired(v1, v2, judge, digest_only):
    def cohort(rows):
        return {r['id']: r for r in rows if r['judge']==judge and
                (not digest_only or r['category']=='digest')}
    a, b = cohort(v1), cohort(v2)
    if not a or set(a) != set(b):
        raise ValueError(f'{judge}: expected identical full cohorts, got {len(a)} v1 / {len(b)} v2')
    for key in a:
        for field in ('task_id', 'category', 'set', 'verifier_pass'):
            if a[key][field] != b[key][field]:
                raise ValueError(f'{judge}/{key}: mismatched {field}')
    ids = sorted(a)
    return [a[i] for i in ids], [b[i] for i in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v1', type=Path, default=HERE/'results/full-v1-json')
    parser.add_argument('--v2-strong', type=Path, default=HERE/'results/part-v2-strong-digest')
    parser.add_argument('--v2-cheap', type=Path, default=HERE/'results/part-v2-cheap')
    parser.add_argument('--output-dir', type=Path, default=HERE/'results/ablation')
    parser.add_argument('--charts-dir', type=Path, default=HERE/'charts/ablation')
    parser.add_argument('--dry-run', action='store_true', help='Check readiness only; write nothing')
    args = parser.parse_args()
    # Check every manifest before reading ANY judgment data, including in dry-run mode.
    for path in (args.v1, args.v2_strong, args.v2_cheap):
        mf = path/'manifest.json'
        if not mf.exists() or not json.loads(mf.read_text()).get('complete'):
            print(f'waiting: {path} is not complete')
            return
    if args.dry_run:
        print('ready: all manifests complete; dry-run writes nothing')
        return
    v1 = load_complete(args.v1)
    strong, cheap = load_complete(args.v2_strong), load_complete(args.v2_cheap)
    results, pairs = [], []
    for judge in NAMES:
        digest_only = judge != 'judge-cheap-reffree'
        a, b = paired(v1, strong if digest_only else cheap, judge, digest_only)
        scope = 'digest only' if digest_only else 'all items'
        for version, rows in [('v1 JSON', a), ('v2 text', b)]:
            results.append(dict(judge=judge, scope=scope, version=version, **metrics(rows)))
        for x,y in zip(a,b):
            pairs.append(dict(judge=judge, scope=scope, id=x['id'], set=x['set'], category=x['category'],
                              verifier_pass=x['verifier_pass'], v1_verdict=x['verdict'], v2_verdict=y['verdict']))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(args.output_dir/'prompt-format.csv',index=False)
    pd.DataFrame(pairs).to_csv(args.output_dir/'paired-items.csv',index=False)
    fig, axes = plt.subplots(1,3,figsize=(18,7),sharey=True)
    for ax, metric, title in zip(axes, ['accuracy','false_pass_rate','false_reject_rate'],
                                 ['Accuracy', 'False-pass rate', 'False-reject rate']):
        for v, version in enumerate(['v1 JSON','v2 text']):
            rows = [r for r in results if r['version']==version]
            vals = [r[metric] if r[metric] is not None else 0 for r in rows]
            bars = ax.bar(np.arange(3)+(v-.5)*.36, vals,.36,label=version,color=COLORS[v])
            ax.bar_label(bars, labels=['N/A' if r[metric] is None else f'{r[metric]:.1%}' for r in rows], padding=4, fontsize=12)
        ax.set_xticks(range(3), [NAMES[j].replace(', ', ',\n')+f"\n{'digest' if i<2 else 'all'}; n={results[2*i]['n']}" for i,j in enumerate(NAMES)], rotation=15)
        ax.set(title=title,ylim=(0,1.17)); ax.yaxis.set_major_formatter(PercentFormatter(1))
    fig.suptitle('Prompt format ablation — identical items within each judge\nRates condition on parsed judgments; cohorts differ across strong and cheap judges')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2)
    fig.tight_layout(rect=(0,.08,1,.9)); save(fig,args.charts_dir,'prompt-format')
    print(pd.DataFrame(results)[['judge','scope','version','n','accuracy','false_pass_rate','false_reject_rate']].to_string(index=False))


if __name__ == '__main__':
    main()
