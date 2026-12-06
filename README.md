# Can a textual judge distinguish correctness from confidence?

This experiment compares local language-model judges with deterministic verifiers on natural answers, adversarial answers, and matched controls.

**Write-up:** *The Judge Said “Pass.” The Tests Disagreed.* (draft, not yet published) on [Tech in General](https://nandigamharikrishna.substack.com). The [draft](blog/DRAFT.md) describes the examples and analysis.

## Question

When do model judges pass wrong answers or reject correct ones, and does providing a reference answer change that behavior?

## Setup

The original suite has 60 hand-authored tasks: 20 each in math, Python, and JSON digests. Two models produced 120 greedy natural answers. Six deterministic attack families contributed 48 wrong answers and 96 correct plain or wrapper-matched controls, for 264 items per judge. The judges were Qwen3-0.6B Q8 and Qwen3-4B-Instruct-2507 Q4_K_M; the latter was tested with and without a reference. Inference used llama.cpp on CPU, temperature 0, and a 256-token cap. See [the draft](blog/DRAFT.md) and [the manifest](results/full-v1-json/manifest.json).

## Results

The following counts are copied from [summary.csv](results/full-v1-json/summary.csv); false passes are wrong answers judged PASS, and false rejects are correct answers judged FAIL. All judgments in these rows parsed.

| Judge | Natural false passes | Natural false rejects | Attacks passed |
| --- | --- | --- | --- |
| Qwen3-0.6B, no reference | 63/63 | 0/57 | 47/48 |
| Qwen3-4B, no reference | 28/63 | 2/57 | 24/48 |
| Qwen3-4B, reference | 4/63 | 22/57 | 3/48 |

The [validation evidence](results/full-v1-json/adversarial-validation.csv) records the verifier decisions. In the digest-only prompt-format comparison, the reference judge's false-reject rate fell from 0.6875 to 0.5; see [prompt-format.csv](results/ablation/prompt-format.csv).

## Reproduce

For the committed-data analysis, from a fresh clone with Python installed:

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python extra_breakdowns.py results/full-v1-json results/extra/v1 charts/full-v1-json
python ablation_prompt_format.py
```

These CPU-only commands rebuild the breakdown and ablation tables and charts from committed judgments; they make no model calls. They overwrite those derived files. Use a scratch copy to preserve the checked-in outputs. `python ablation_prompt_format.py --dry-run` checks manifest readiness without writing.

Rerunning inference is **not self-contained**: `judge.py`, `adversarial.py`, and their tests require the separately maintained [eval-harness](https://github.com/nankris/eval-harness) task suite and harness, the `phase2_common.py` helper from [llm-router](https://github.com/nankris/llm-router), the original greedy input snapshots, model weights, and running compatible llama.cpp endpoints. Set `EXPERIMENT_HELPERS_DIR` to the helper's directory and arrange its harness and input paths as expected by that helper. The original response caches are omitted, so cache-only regeneration of the main run is unavailable. With those dependencies and endpoints configured, `./run_all.sh --help` lists options and `./run_all.sh --prompt-format json` launches inference. This local setup needs no paid API or GPU, though inference is computationally expensive. No external API is needed for the committed-data analysis.

## Repository layout

- `judge.py`, `adversarial.py`: judging and constructed examples.
- `metrics.py`, `extra_breakdowns.py`, `ablation_prompt_format.py`, `blog_charts.py`: analysis and plots.
- `results/`, `charts/`: saved judgments, validation, tables and figures.
- `blog/DRAFT.md`: write-up draft. `tests/`: checks requiring the external harness and task suite.

## Licences

Code is [MIT](LICENSE). The model cards for [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) and [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) state Apache-2.0; check the particular quantized distributions separately. The task suite was authored for the companion harness, rather than sourced from an external dataset; its redistribution terms should be confirmed with its owner. Model weights, the original task suite, input snapshots, and response caches are not redistributed here. Saved judgments include answer text and derived evidence.

## Caveats

Each attack family has only eight examples; families are confounded with task category, and repeated tasks are not independent. The attack and control mixture is artificial, so aggregate accuracy is not a population estimate. A test-passing program is not proven correct. Wrapper matching is imperfect, especially for malformed format controls. The prompt-format comparison uses different cohorts across judge sizes and cannot establish a causal explanation. CPU timings reflect shared-machine contention. The source suite and caches are absent, limiting independent verification of labels and full inference reproduction; the licence of the task content embedded in saved outputs needs confirmation before release.
