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
