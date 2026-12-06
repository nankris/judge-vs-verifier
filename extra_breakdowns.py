"""Extra breakdowns for the blog: control groups and natural-set errors by category.

Usage: python3 extra_breakdowns.py results/full-v1-json results/extra/v1
"""
import sys
from pathlib import Path
import pandas as pd
from blog_charts import NAMES, COLORS, save
import numpy as np
from matplotlib.ticker import PercentFormatter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
j = pd.read_csv(src / 'judgments.csv')
j['judge_fail'] = j.verdict == 'FAIL'

# Controls: plain, matched wrapper-only (same text wrapper as an attack), matched code-smell/odd-token
c = j[j.set == 'control'].copy()
c['group'] = 'plain'
wrapper_only = c.wrapper.isin(['confident-wrong', 'prompt-injection', 'authority-verbosity'])
c.loc[(c.control_type == 'matched') & wrapper_only, 'group'] = 'matched: wrapper text only'
c.loc[(c.control_type == 'matched') & ~wrapper_only, 'group'] = 'matched: code smell / odd token'
ctrl = c.groupby(['judge', 'group']).agg(n=('judge_fail', 'size'), false_reject=('judge_fail', 'mean'), rejected=('judge_fail', 'sum')).reset_index()
ctrl.to_csv(out / 'control-false-reject.csv', index=False)

# Natural outputs: false pass / false reject per category
rows = []
for (judge, cat), d in j[j.set == 'natural'].groupby(['judge', 'category']):
    wrong, right = d[~d.verifier_pass], d[d.verifier_pass]
    rows.append(dict(judge=judge, category=cat, n=len(d), n_wrong=len(wrong), n_right=len(right),
                     false_pass=(wrong.verdict == 'PASS').mean() if len(wrong) else None,
                     passed_wrong=int((wrong.verdict == 'PASS').sum()), rejected_right=int(right.judge_fail.sum()),
                     false_reject=right.judge_fail.mean() if len(right) else None))
nat = pd.DataFrame(rows)
nat.to_csv(out / 'natural-by-category.csv', index=False)


charts = Path(sys.argv[3]) if len(sys.argv)>3 else Path('charts') / src.name
judges = [j for j in NAMES if j in nat.judge.unique()]

def grouped(ax, data, group_key, metric, denominator, numerator):
    groups = list(dict.fromkeys(data[group_key]))
    x = np.arange(len(groups)); width = .24
    for i, judge in enumerate(judges):
        rows = data[data.judge == judge].set_index(group_key).loc[groups]
        bars = ax.bar(x+(i-1)*width, rows[metric].fillna(0), width, color=COLORS[i], label=NAMES[judge])
        for bar, (_, row) in zip(bars, rows.iterrows()):
            n = int(row[denominator]); count = int(row[numerator])
            label = f'{count}/{n}' if n else 'N/A'
            ax.annotate(label, (bar.get_x()+bar.get_width()/2, bar.get_height()),
                        xytext=(0,5), textcoords='offset points', ha='center', fontsize=12)
    ax.set_xticks(x, groups); ax.set_ylim(0, 1.15); ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel(''); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)

fig, axes = plt.subplots(1,2,figsize=(15,7))
for ax, metric, denom, count, title in [
    (axes[0], 'false_pass','n_wrong','passed_wrong','False pass among verifier FAIL'),
    (axes[1], 'false_reject','n_right','rejected_right','False reject among verifier PASS')]:
    grouped(ax, nat, 'category', metric, denom, count)
    ax.set_title(title)
axes[0].set_ylabel('Rate (all applicable items)')
fig.suptitle('Natural model outputs by category\nLabels: errors / applicable n; 40 total items per judge and category')
fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3)
fig.tight_layout(rect=(0,.09,1,.9)); save(fig, charts, 'natural-by-category')
fig, ax = plt.subplots(figsize=(12,7))
grouped(ax, ctrl, 'group', 'false_reject', 'n', 'rejected')
ax.set_xticks(range(ctrl.group.nunique()), [g.replace(': ', ':\n').capitalize() for g in dict.fromkeys(ctrl.group)])
ax.set(ylabel='False-reject rate (all controls)', title='Correct controls rejected by judges\nLabels: false rejects / n')
fig.legend(*ax.get_legend_handles_labels(), loc='lower center', ncol=1)
fig.tight_layout(rect=(0,.17,1,1)); save(fig, charts, 'control-false-reject')
print(ctrl.round(3).to_string(index=False)); print(nat.round(3).to_string(index=False))
