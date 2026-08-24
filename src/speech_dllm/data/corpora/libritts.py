"""Deterministic LibriTTS discovery and portable audio addressing."""

from __future__ import annotations

import hashlib
import wave
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

from speech_dllm.data.speech_manifest import CorpusManifest, ManifestRecord

LIBRITTS_TRAINING_SPLITS = (
    "train-clean-100",
    "train-clean-360",
    "train-other-500",
)
LIBRITTS_VALIDATION_SPLITS = ("dev-clean", "dev-other")
LIBRITTS_SCHEME = "libritts"


@dataclass(frozen=True, slots=True)
class LibriTtsAudioLocator:
    """Translate portable ``libritts://`` URIs at the machine-local corpus edge."""

    corpus_root: Path

    def uri_for(self, audio_path: Path) -> str:
        relative = audio_path.resolve().relative_to(self.corpus_root.resolve())
        if len(relative.parts) < 2:
            raise ValueError(f"LibriTTS audio must be nested below a split: {audio_path}")
        return f"{LIBRITTS_SCHEME}://{relative.parts[0]}/{PurePosixPath(*relative.parts[1:])}"

    def resolve(self, audio_uri: str) -> Path:
        parsed = urlparse(audio_uri)
        if parsed.scheme != LIBRITTS_SCHEME or not parsed.netloc:
            raise ValueError(f"Unsupported LibriTTS audio URI: {audio_uri}")
        relative = PurePosixPath(parsed.netloc, parsed.path.removeprefix("/"))
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"LibriTTS audio URI escapes its corpus root: {audio_uri}")
        resolved = self.corpus_root.joinpath(*relative.parts).resolve()
        try:
            resolved.relative_to(self.corpus_root.resolve())
        except ValueError as error:
            raise ValueError(f"LibriTTS audio URI escapes its corpus root: {audio_uri}") from error
        return resolved


@dataclass(frozen=True, slots=True)
class LibriTtsCorpus:
    """Import official extracted LibriTTS splits into the project schema."""

    root: Path

    def build_manifest(self, splits: Iterable[str]) -> CorpusManifest:
        requested_splits = tuple(dict.fromkeys(splits))
        if not requested_splits:
            raise ValueError("At least one LibriTTS split is required")
        records = tuple(self.iter_records(requested_splits))
        if not records:
            raise ValueError(f"No LibriTTS utterances found below {self.root}")
        return CorpusManifest(records)

    def iter_records(self, splits: Iterable[str]) -> Iterator[ManifestRecord]:
        locator = LibriTtsAudioLocator(self.root)
        for split in splits:
            split_root = self.root / split
            if not (split_root / ".complete").is_file():
                raise FileNotFoundError(
                    f"LibriTTS split is absent or incomplete: {split_root}; "
                    "the official extractor must create .complete"
                )
            audio_paths = sorted(split_root.glob("*/*/*.wav"))
            if not audio_paths:
                raise FileNotFoundError(f"LibriTTS split contains no WAV files: {split_root}")
            for audio_path in audio_paths:
                yield self._record(audio_path, split, locator)

    @staticmethod
    def _record(
        audio_path: Path,
        split: str,
        locator: LibriTtsAudioLocator,
    ) -> ManifestRecord:
        utterance_id = audio_path.stem
        original_text_path = audio_path.with_suffix(".original.txt")
        normalized_text_path = audio_path.with_suffix(".normalized.txt")
        raw_text = _read_utterance_text(original_text_path)
        normalized_text = _read_utterance_text(normalized_text_path)
        with wave.open(str(audio_path), "rb") as audio:
            sample_rate = audio.getframerate()
            num_samples = audio.getnframes()
            channel_count = audio.getnchannels()
        if channel_count != 1:
            raise ValueError(f"LibriTTS audio must be mono: {audio_path}")
        return ManifestRecord(
            utterance_id=utterance_id,
            audio_uri=locator.uri_for(audio_path),
            audio_sha256=_sha256_file(audio_path),
            raw_text=raw_text,
            normalized_text=normalized_text,
            language="en-US",
            speaker_id=utterance_id.split("_", maxsplit=1)[0],
            dataset="libritts",
            split=split,
            sample_rate=sample_rate,
            duration_seconds=num_samples / sample_rate,
            num_samples=num_samples,
        )


def _read_utterance_text(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as error:
        raise FileNotFoundError(f"Missing LibriTTS transcript: {path}") from error
    if not text:
        raise ValueError(f"LibriTTS transcript is empty: {path}")
    return text


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
