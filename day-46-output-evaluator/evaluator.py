# Author: Mashhood Ali
"""Deterministic AI-output evaluator: the checks that must pass before a
human or model judge ever sees the output. Format, grounding and safety
gates with a scored report, so regressions are numbers, not opinions."""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field

@dataclass
class Report:
    passed: bool
    score: float
    failures: list[str] = field(default_factory=list)
    def summary(self) -> str:
        verdict = "PASS" if self.passed else "FAIL"
        return f"{verdict} score={self.score:.2f} failures={self.failures or 'none'}"

class OutputEvaluator:
    def __init__(self, required_keys: list[str], max_chars: int = 4000,
                 banned: tuple[str, ...] = ("as an ai", "lorem ipsum")):
        self.required_keys, self.max_chars, self.banned = required_keys, max_chars, banned

    def evaluate(self, raw: str, sources: list[str] | None = None) -> Report:
        failures, checks, passed_checks = [], 0, 0
        def check(ok: bool, label: str):
            nonlocal checks, passed_checks
            checks += 1
            if ok: passed_checks += 1
            else: failures.append(label)
        check(bool(raw and raw.strip()), "empty_output")
        check(len(raw) <= self.max_chars, "too_long")
        check(not any(b in raw.lower() for b in self.banned), "banned_phrase")
        data = None
        try:
            data = json.loads(raw)
            check(isinstance(data, dict), "not_a_json_object")
        except json.JSONDecodeError:
            check(False, "invalid_json")
        if isinstance(data, dict):
            for key in self.required_keys:
                check(key in data and data[key] not in (None, "", []),
                      f"missing_or_empty:{key}")
            # Grounding: every number in the answer must appear in a source.
            if sources is not None:
                source_numbers = set(re.findall(r"\d+(?:\.\d+)?", " ".join(sources)))
                answer_numbers = set(re.findall(r"\d+(?:\.\d+)?", json.dumps(data)))
                check(answer_numbers <= source_numbers,
                      f"ungrounded_numbers:{sorted(answer_numbers - source_numbers)}")
        score = passed_checks / checks if checks else 0.0
        return Report(passed=not failures, score=score, failures=failures)

if __name__ == "__main__":
    ev = OutputEvaluator(["answer", "confidence"])
    good = ev.evaluate('{"answer": "Revenue was 42 units", "confidence": 0.9}',
                       sources=["Q3 revenue was 42 units, confidence 0.9"])
    bad = ev.evaluate('{"answer": "Revenue was 999 units"}',
                      sources=["Q3 revenue was 42 units"])
    print("good:", good.summary())
    print("bad: ", bad.summary())
    assert good.passed and not bad.passed
    assert any(f.startswith("ungrounded") for f in bad.failures)
    print("output-evaluator: demo assertions passed")
