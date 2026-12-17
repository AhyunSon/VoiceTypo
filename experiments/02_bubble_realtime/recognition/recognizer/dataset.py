"""Loads voice_collector-style data/spk_N/session.json + wav recordings into Token records."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import config


@dataclass(frozen=True)
class Token:
    speaker_id: str
    gender: str  # "M" or "F"
    device_label: str
    pitch: str  # "N" | "H" | "L"
    vowel: str  # "a" "e" "eo" "eu" "i" "o" "u" "sil"
    wav_path: Path
    qc_passed: bool = True   # session.json "qcPassed"; false = collector flagged it and force-accepted

    @property
    def is_calibration(self) -> bool:
        return self.pitch == config.CALIBRATION_PITCH and self.vowel == config.CALIBRATION_VOWEL

    @property
    def is_silence(self) -> bool:
        return self.vowel == config.SILENCE_LABEL

    @property
    def label(self) -> str:
        return config.SILENCE_LABEL if self.is_silence else self.vowel


def load_speaker(session_path: Path) -> list[Token]:
    data_dir = session_path.parent
    meta = json.loads(session_path.read_text(encoding="utf-8"))
    gender = meta["gender"]
    device_label = meta["audio"]["deviceLabel"]  # deviceType is unreliable; never use it for mic grouping.
    speaker_id = meta["speakerId"]

    tokens = []
    for rec in meta["recordings"]:
        wav_path = data_dir / rec["filename"]
        if not wav_path.exists():
            continue
        tokens.append(
            Token(
                speaker_id=speaker_id,
                gender=gender,
                device_label=device_label,
                pitch=rec["pitch"],
                vowel=rec["vowel"],
                wav_path=wav_path,
                qc_passed=bool(rec.get("qcPassed", True)),
            )
        )
    return tokens


def load_dataset(data_dir: str | Path) -> list[Token]:
    """All tokens across every speaker dir under data_dir that has a session.json.

    Speaker dirs without a session.json (abandoned/discarded collection sessions) are skipped.
    """
    data_dir = Path(data_dir)
    tokens: list[Token] = []
    for session_path in sorted(data_dir.glob("spk_*/session.json")):
        tokens.extend(load_speaker(session_path))
    return tokens


def group_by_speaker(tokens: list[Token]) -> dict[str, list[Token]]:
    groups: dict[str, list[Token]] = {}
    for t in tokens:
        groups.setdefault(t.speaker_id, []).append(t)
    return groups


def vowel_set_labels(vowel_set: str) -> list[str]:
    if vowel_set == "v7":
        return config.VOWELS_V7 + [config.SILENCE_LABEL]
    if vowel_set == "v5":
        return config.VOWELS_V5 + [config.SILENCE_LABEL]
    raise ValueError(f"unknown vowel_set: {vowel_set!r}")


def filter_for_vowel_set(tokens: list[Token], vowel_set: str) -> list[Token]:
    labels = set(vowel_set_labels(vowel_set))
    return [t for t in tokens if t.label in labels]


def calibration_token(speaker_tokens: list[Token]) -> Token | None:
    for t in speaker_tokens:
        if t.is_calibration:
            return t
    return None


def non_calibration_tokens(speaker_tokens: list[Token]) -> list[Token]:
    """Eval/train tokens excluding the one-shot 'normal-pitch a' calibration recording."""
    return [t for t in speaker_tokens if not t.is_calibration]


def is_ufo_device(device_label: str) -> bool:
    """True if `device_label` (session.json's audio.deviceLabel) names the INFRASONIC UFO GX
    mic. Substring match on the uppercased label -- deviceLabel appears in two different
    spellings (with Korean text around it), which is why substring matching on "UFO" is the
    right test. Never use deviceType for this: it is known-unreliable/scrambled on this dataset.
    """
    return "UFO" in device_label.upper()
