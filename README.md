# AI Automation Days 46-50

Daily engineering programs by **Mashhood Ali**. One real, tested program per day, industrial patterns, no toy examples.

## Programs

| Day | Program | What it does |
|---|---|---|
| 46 | [Deterministic AI-Output Evaluator](day-46-output-evaluator/) | Format, grounding and safety gates before any model judge: invalid JSON, missing keys and hallucinated numbers are caught with a scored report. |

## Day 46 design notes

Format, grounding and safety gates before any model judge: invalid JSON, missing keys and hallucinated numbers are caught with a scored report.

**Verified run:**

```text
good: PASS score=1.00 failures=none
bad:  FAIL score=0.71 failures=['missing_or_empty:confidence', "ungrounded_numbers:['999']"]
output-evaluator: demo assertions passed

----------------------------------------------------------------------
Ran 5 tests in 0.001s

OK
```

![Day 46 actual test output](docs/screenshots/day-46-output.svg)

Run it:

```bash
cd day-46-output-evaluator
python3 evaluator.py && python3 -m unittest -v
```

## Day 47: Retrieval Evaluation Harness

[`day-47-retrieval-eval/`](day-47-retrieval-eval/) - measure RAG retrieval on
its own before tuning prompts: deterministic TF-IDF cosine index, Recall@k,
Precision@k and MRR against a golden set, with a quality gate that fails CI
when a chunking or indexing change hurts retrieval. No network, no model
downloads, same input gives the same numbers.

![Day 47 actual output](docs/screenshots/day-47-output.svg)

```bash
cd day-47-retrieval-eval
python3 -m unittest test_retrieval_eval
python3 retrieval_eval.py corpus.json golden.json
```
