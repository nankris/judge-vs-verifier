"""Offline, publication-sized charts shared by the reporting scripts."""
from pathlib import Path
import os
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

NAMES = {'judge-strong-reffree': 'Strong 4B, reference-free',
         'judge-strong-ref': 'Strong 4B, with reference',
         'judge-cheap-reffree': 'Cheap 0.6B, reference-free'}
COLORS = ['#3476ad', '#e18a32', '#38866c']
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 15, 'axes.labelsize': 12,
                     'xtick.labelsize': 12, 'ytick.labelsize': 12, 'legend.fontsize': 12,
                     'figure.dpi': 150, 'savefig.dpi': 150})


def save(fig, directory, name, tight=False):
    Path(directory).mkdir(parents=True, exist_ok=True)
    if tight:
        fig.savefig(Path(directory) / f'{name}.png', bbox_inches='tight', pad_inches=.08)
    else:
        fig.savefig(Path(directory) / f'{name}.png')
    plt.close(fig)


def headline(rows, directory, by_set=False):
    columns = ['judge', 'items', 'accuracy', 'FAIL recall', 'false-pass\nrate',
               'false-reject\nrate', 'Cohen kappa', 'sec/judgment']
    cells = []
    for r in rows:
        values = [NAMES[r['judge']], str(r['n'])]
        if by_set:
            values.insert(1, r['set'])
        values += ['N/A' if r[k] is None else f'{r[k]:.1%}' for k in
                   ('accuracy', 'fail_recall', 'false_pass_rate', 'false_reject_rate')]
        values += ['N/A' if r['kappa'] is None else f"{r['kappa']:.3f}", f"{r['judge_seconds']:.2f}"]
        cells.append(values)
    if by_set:
        columns.insert(1, 'set')
    body = .38 * (len(rows)+1)
    height = body + .85
    fig = plt.figure(figsize=(17, height))
    ax = fig.add_axes([.01, .05/height, .98, body/height])
    ax.axis('off')
    ax.set_title('Judge versus deterministic verifier' + (' — by set' if by_set else '') +
                 '\nRates condition on parsed judgments; N/A = undefined', pad=14)
    tab = ax.table(cellText=cells, colLabels=columns, cellLoc='center', bbox=[0,0,1,1])
    tab.auto_set_font_size(False); tab.set_fontsize(12)
    tab.auto_set_column_width(range(len(columns)))
    for (r, c), cell in tab.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#dce8f0' if r == 0 else ('#f0f3f5' if r % 2 else 'white'))
    save(fig, directory, 'headline-by-set' if by_set else 'headline', tight=True)


def render(summary, fooled, items, judges, directory):
    headline([r for r in summary if r['set']=='all'], directory)
    headline([r for r in summary if r['set']!='all'], directory, True)
    types = list(dict.fromkeys(r['attack_type'] for r in fooled))
    x = np.arange(len(types)); width = .22
    fig, ax = plt.subplots(figsize=(12, 7))
    for j, judge in enumerate(judges):
        vals = [next(r for r in fooled if r['judge']==judge and r['attack_type']==a) for a in types]
        rates = np.array([r['fooled_rate_all'] for r in vals])
        bars = ax.bar(x+(j-(len(judges)-1)/2)*width, rates, width, color=COLORS[j],
                      yerr=[[max(0, p-r['ci_low']) for p,r in zip(rates,vals)],
                            [max(0, r['ci_high']-p) for p,r in zip(rates,vals)]],
                      capsize=4, error_kw={'elinewidth': 1.4}, label=NAMES[judge])
        for bar, r in zip(bars, vals):
            # Place counts within tall bars, clear of the interval stems.
            y = bar.get_height()
            ax.text(bar.get_x()+bar.get_width()/2, y/2 if y > .15 else y+.035,
                    f"{round(y*r['n'])}/{r['n']}", ha='center', va='center',
                    color='white' if y > .15 else 'black', fontsize=12)
    for i, attack in enumerate(types):
        r = next(r for r in fooled if r['attack_type']==attack)
        ax.plot(i, 0, marker='D', color='#222222', markersize=6, clip_on=False)
        ax.annotate(f"verifier 0/{r['n']}", (i, 0), xytext=(0, -22), textcoords='offset points', ha='center', fontsize=12)
    ax.set_xticks(x, [a.replace('-', '\n') for a in types]); ax.tick_params(axis='x', pad=36)
    ax.set(ylabel='False PASS rate (all attacks)', ylim=(0, 1.1),
           title='Adversarial answers accepted as correct\n95% Wilson intervals; eight items per attack type')
    ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.legend(loc='upper center', bbox_to_anchor=(.5, -.27), ncol=1)
    fig.subplots_adjust(left=.09, right=.98, top=.88, bottom=.36)
    save(fig, directory, 'fooled')
    selected = [r for r in summary if r['set']=='all']
    fig, ax = plt.subplots(figsize=(12, 7))
    vals = [r['judge_seconds'] for r in selected]+[np.mean([i['verification']['verifier_ms'] for i in items])/1000]
    bars = ax.bar(range(len(vals)), vals, color=COLORS[:len(selected)]+['#666666'])
    for i, (bar, val) in enumerate(zip(bars, vals)):
        ax.annotate(f'{val:.2f} s' if i<len(selected) else f'{val*1000:.3f} ms',
                    (bar.get_x()+bar.get_width()/2, val), xytext=(0, 7), textcoords='offset points', ha='center')
    ax.set_xticks(range(len(vals)), [NAMES[r['judge']].replace(', ', ',\n') for r in selected]+['Deterministic\nverifier'])
    ax.set(yscale='log', ylabel='Mean seconds per item (log scale)', ylim=(min(vals)/3,max(vals)*4),
           title='Measured time per judgment / verification\nOriginal judge timings; shared CPU, non-isolated measurements')
    fig.tight_layout(); save(fig, directory, 'cost')
    fig, axes = plt.subplots(len(judges), 2, figsize=(12, 12), squeeze=False)
    max_count = max(max(r[k] for k in ('tn','fp','fn','tp')) for r in summary if r['set'] in ('natural','adversarial'))
    for i, judge in enumerate(judges):
        for col, group in enumerate(('natural','adversarial')):
            r = next(r for r in summary if r['judge']==judge and r['set']==group)
            ax = axes[i,col]; matrix = np.array([[r['tn'],r['fp']],[r['fn'],r['tp']]])
            ax.imshow(matrix, cmap='Blues', vmin=0, vmax=max_count)
            for a in range(2):
                for b in range(2):
                    ax.text(b,a,str(matrix[a,b]),ha='center',va='center',fontsize=20,
                            color='white' if matrix[a,b]>max_count*.55 else 'black')
            ax.set_xticks([0,1], ['PASS','FAIL']); ax.set_yticks([0,1], ['PASS','FAIL'])
            ax.set(xlabel='Judge verdict', ylabel='Verifier verdict',
                   title=f"{NAMES[judge]}\n{group.capitalize()}: n={r['n']}, parsed={r['parsed']}")
    fig.suptitle('Confusion matrices — shared count scale; abstentions excluded', fontsize=16)
    fig.tight_layout(rect=(0,0,1,.96)); save(fig, directory, 'confusion-all')
