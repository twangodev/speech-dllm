"""Validated access to durable speech-evaluation run records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from speech_dllm.evaluation.speech_comparison import SpeechEvaluationRecord


@dataclass(frozen=True, slots=True)
class SpeechEvaluationRun:
    directory: Path
    records: tuple[SpeechEvaluationRecord, ...]

    @classmethod
    def load(cls, directory: str | Path) -> SpeechEvaluationRun:
        resolved_directory = Path(directory).expanduser().resolve()
        records_directory = resolved_directory / "records"
        if not records_directory.is_dir():
            raise FileNotFoundError(f"evaluation records directory is missing: {records_directory}")
        records = tuple(
            SpeechEvaluationRecord.read(path) for path in sorted(records_directory.glob("*.json"))
        )
        if not records:
            raise ValueError(f"evaluation run contains no records: {resolved_directory}")
        keys = tuple((record.case_id, record.seed) for record in records)
        if len(set(keys)) != len(keys):
            raise ValueError("evaluation run contains duplicate case-and-seed records")
        manifest_digests = {record.manifest_digest for record in records}
        if len(manifest_digests) != 1:
            raise ValueError("evaluation run records do not share one manifest digest")
        scoring_profile_digests = {record.scoring_profile_digest for record in records}
        if len(scoring_profile_digests) != 1:
            raise ValueError("evaluation run records do not share one scoring profile")
        return cls(directory=resolved_directory, records=records)

    @property
    def manifest_digest(self) -> str:
        return self.records[0].manifest_digest

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(sorted({record.seed for record in self.records}))

    @property
    def scoring_profile_digest(self) -> str | None:
        return self.records[0].scoring_profile_digest

    def records_for_seed(self, seed: int | None = None) -> tuple[SpeechEvaluationRecord, ...]:
        selected_seed = self._resolve_seed(seed)
        return tuple(
            sorted(
                (record for record in self.records if record.seed == selected_seed),
                key=lambda record: record.case_id,
            )
        )

    def _resolve_seed(self, seed: int | None) -> int:
        if seed is not None:
            if seed not in self.seeds:
                raise ValueError(
                    f"evaluation run has no seed {seed}; available seeds: {self.seeds}"
                )
            return seed
        if len(self.seeds) != 1:
            raise ValueError(
                f"evaluation run contains multiple seeds {self.seeds}; select one explicitly"
            )
        return self.seeds[0]
