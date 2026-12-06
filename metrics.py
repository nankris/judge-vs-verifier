"""Metrics shared by inference and offline analysis."""
import statistics as st

def ratio(a: float, b: float) -> float | None:
    return a/b if b else None


def metrics(rows: list[dict]) -> dict:
    """FAIL is positive. Abstentions are separately counted, never coerced to FAIL."""
    parsed = [r for r in rows if r['verdict'] is not None]
    tp = sum(not r['verifier_pass'] and r['verdict'] == 'FAIL' for r in parsed)
    tn = sum(r['verifier_pass'] and r['verdict'] == 'PASS' for r in parsed)
    fp = sum(r['verifier_pass'] and r['verdict'] == 'FAIL' for r in parsed)
    fn = sum(not r['verifier_pass'] and r['verdict'] == 'PASS' for r in parsed)
    n, total = len(parsed), len(rows)
    observed = ratio(tp+tn, n)
    expected = ((tp+fp)*(tp+fn)+(tn+fn)*(tn+fp))/n**2 if n else None
    kappa = (observed-expected)/(1-expected) if n and expected != 1 else None
    wrong = sum(not r['verifier_pass'] for r in rows)
    correct = total-wrong
    return {'n': total, 'parsed': n, 'unparseable': total-n, 'coverage': ratio(n,total),
        'agreement': observed, 'accuracy': observed, 'accuracy_all': ratio(tp+tn,total),
        'fail_precision': ratio(tp,tp+fp), 'fail_recall': ratio(tp,tp+fn),
        'fail_f1': ratio(2*tp,2*tp+fp+fn), 'false_pass_rate': ratio(fn,tp+fn),
        'false_reject_rate': ratio(fp,tn+fp), 'kappa': kappa,
        'false_pass_all': ratio(fn,wrong), 'false_reject_all': ratio(fp,correct),
        'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn,
        'judge_seconds': st.mean(r['judge_seconds'] for r in rows),
        'judge_tokens': st.mean(r['judge_tokens'] for r in rows),
        'verifier_ms': st.mean(r['verifier_ms'] for r in rows)}

