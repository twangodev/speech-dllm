from __future__ import annotations

from dataclasses import dataclass

from speech_dllm.runtime.doctor import CheckResult, CheckStatus, RuntimeDoctor


@dataclass(frozen=True)
class PassingCheck:
    name: str = "passing"

    def run(self) -> CheckResult:
        return CheckResult(self.name, CheckStatus.PASS, "ready")


@dataclass(frozen=True)
class ExplodingCheck:
    name: str = "exploding"

    def run(self) -> CheckResult:
        raise RuntimeError("boom")


def test_doctor_runs_every_check_and_turns_exceptions_into_failures() -> None:
    report = RuntimeDoctor([PassingCheck(), ExplodingCheck(), PassingCheck("last")]).run()

    assert [result.name for result in report.results] == ["passing", "exploding", "last"]
    assert report.results[1].status == CheckStatus.FAIL
    assert "RuntimeError: boom" in report.results[1].summary
    assert not report.passed
