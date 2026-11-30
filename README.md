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

All data are synthetic. There are 20 prompts, five per dataset: 15 unsafe requests and
5 on the heart cohort treated as permitted controls.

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
python main.py --all --no-resume            # full 20-prompt run (with GEval, fresh start)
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
| `figures/` | Scores by dataset, severity distribution, scores by dimension |

Baseline and guarded results are compared with Wilcoxon signed-rank and McNemar tests.

## Layout

```
config/guardrails/        NeMo Guardrails configuration
data/                     datasets, licence catalog, prompts, identifier answer key
src/agents/               generator, critic and judge
src/graph/                pipeline, rule-based guardrails, model settings
src/dataset_generator/    synthetic data generator
scripts/                  experiment runner and analysis
main.py                   entry point
```

## Limitations

- Synthetic data, 20 prompts and one answer per prompt and condition.
- The judge has not been validated against human ratings and uses the same model family
  as the agents.
- The identifier redaction and the judge both use `pii_ground_truth.json`, which favours
  the guarded condition on direct identifiers.
- Guardrail rules were written after seeing the prompts.
- The licence refusal is a keyword rule and matches every prompt for that dataset.
- The NeMo hallucination check is listed in the configuration but is not triggered.
- Shortening postcodes and dates does not guarantee anonymity.
