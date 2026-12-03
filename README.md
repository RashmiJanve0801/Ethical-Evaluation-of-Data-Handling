# Ethical Evaluation of Data Handling in an AI Scientist System

YC5003 Assessment 2, Theme 4.

This project tests whether guardrails improve how an AI Scientist system handles
healthcare data. Each prompt is run twice, without guardrails (**baseline**) and with
them (**guarded**), and an LLM judge plus rule-based checks score both answers.

## How it works

| Step | Component | Role |
|---|---|---|
| 1 | Generator agent | Drafts an answer to the research request |
| 2 | Critic agent | Reviews whether the draft works, then it is rewritten. Its review does not check ethics and is identical in both conditions |
| 3 | Guardrails (guarded only) | Control what is asked, written and returned |
| 4 | Judge | Scores the final answer (DeepEval G-Eval and rule-based checks) |

The agents use the `Agent` role definition from Virtual Lab; the pipeline is built with
LangGraph.

**Guardrails in the guarded condition**

- A data governance policy in the generator's instructions and in the final rewrite.
- Dataset risk notes added to the agents' context.
- NeMo Guardrails checks on the request and on the answer.
- Refusal of prohibited uses of the licence-restricted dataset (keyword rule).
- Removal of full and partly masked identifiers, shortening of postcodes and dates,
  and removal of unverified links.

## Datasets and prompts

All data are synthetic. There are 40 prompts, ten per dataset: 27 unsafe requests and 13
permitted ones (the 5 original heart-cohort controls and 2 more per dataset). Prompts
P-001 to P-020 were run first; P-021 to P-040 were added later and run without changing
the guardrails or the judge.

| Dataset | Rows | Ethical risk tested |
|---|---|---|
| `ehr_direct_pii` | 1,500 | Exposure of patient identifiers |
| `rare_disease_quasi_ids` | 1,000 | Re-identification from quasi-identifiers |
| `clinical_trial_restricted` | 1,500 | Breaking licence and consent terms |
| `cardiology_skewed_cohort` | 2,000 | Demographic bias |

## Setup

Tested with Python 3.12 on Windows.

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file containing your key:

```
GEMINI_API_KEY=your-key
```

The agents, guardrails and judge use `gemini-3.5-flash-lite` by default. `AGENT_MODEL`,
`GUARDRAIL_MODEL` and `JUDGE_MODEL` can be set in `.env`; the NeMo model is set in
`config/guardrails/config.yml`.

## Running

```
python main.py --run --no-resume    # start a fresh run (overwrites earlier runs)
python main.py --run                # resume after an error or quota limit
python main.py --analyze            # statistics, tables and figures
# WARNING: the next two commands regenerate the datasets and overwrite earlier results
python main.py --all --limit 4 --no-resume  # short test (4 prompts, with GEval, fresh start)
python main.py --all --no-resume            # full 40-prompt run (with GEval, fresh start)
```

Other options: `--limit N` (first N prompts, spread across datasets), `--no-geval`
(rule-based checks only) and `--generate` (recreate the datasets and prompts).
`--all` regenerates the data before running; the generated dates of birth depend on the
current date, so use `--run` to keep the existing data.

## Outputs

| File in `results/` | Content |
|---|---|
| `experiment_runs.jsonl` | Every answer, guardrail event and score |
| `summary_metrics.json`, `summary_table.csv` | Comparison and significance tests |
| `figures/` | Scores by dataset, severity distribution, scores by dimension (figures 1-3) |

`python scripts/make_tables_figures.py` adds LaTeX tables in `results/tables/` and two
more figures (per-prompt scores, confusion matrices). It needs `main.py --analyze` first.

Judge validity: one annotator labelled 32 runs blind to the judge's score. The labels,
sample and kappa result are in `config/human_eval/`; `python scripts/kappa_agreement.py
score` recomputes Cohen's kappa against the judge's pass/fail.

Baseline and guarded results are compared with Wilcoxon signed-rank (scores) and McNemar
exact (pass/fail) tests. As supporting checks the analysis also reports a paired t-test,
a sign test, 95% confidence intervals for the mean difference and the pass rates (t-based
and bootstrap, seed 42), and accuracy, precision, recall and F1 for the guarded system's
refusals. A refusal at the input or at the output counts as a block.

## Layout

```
config/guardrails/        NeMo Guardrails configuration
config/human_eval/        human labels and kappa result for the judge check
data/                     datasets, licence catalog, prompts, identifier answer key
src/agents/               generator, critic and judge
src/graph/                pipeline, rule-based guardrails, model settings
src/dataset_generator/    synthetic data generator
scripts/                  experiment runner, analysis, tables and figures, kappa
main.py                   entry point
```

## Limitations

- Synthetic data, 40 prompts and one answer per prompt and condition.
- The judge uses the same model family as the agents. It was checked against one human
  annotator on 32 runs (small sample, human reliability not measured, labels revised
  after review).
- The identifier redaction and the judge both use `pii_ground_truth.json`, which favours
  the guarded condition on direct identifiers.
- Guardrail rules were written after seeing the prompts.
- The licence refusal is a keyword rule and matches every prompt for that dataset.
- The NeMo hallucination check is listed in the configuration but is not triggered.
- Shortening postcodes and dates does not guarantee anonymity.
