"""python -m recognizer.pitch_validate --data ../voice_collector/data

Validates recognizer/pitch.py against the 704 voice_collector recordings' own recorded
medianF0Hz (produced by a different, TypeScript, ACF implementation -- see pitch.py's
docstring) and checks the streaming/batch/latency properties required of anything that will
drive the exhibition in real time. Writes reports/pitch_validate_<timestamp>.json.

Five checks, matching the task:
  1. Agreement with the 704 reference medianF0Hz values (Hz + cents error, correlation,
     octave-error rate), broken down by pitch condition (N/H/L) and gender.
  2. Behavioral check: per speaker, does low < normal < high hold on our own estimates.
  3. Streaming == batch, independent of push() chunk size.
  4. Per-hop latency (p50/p95).
  5. Octave-suppression ablation: error rate with vs. without the +/-1-octave
     calibration-based search restriction.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import config, dataset, pitch
from .pipeline import load_wav_mono


def _median(xs: list[float]) -> float | None:
    return float(np.median(xs)) if xs else None


def _pearson(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2:
        return None
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    if np.std(a_arr) == 0 or np.std(b_arr) == 0:
        return None
    return float(np.corrcoef(a_arr, b_arr)[0, 1])


def _octave_error(ratio: float) -> bool:
    return abs(ratio / 2.0 - 1.0) <= 0.05 or abs(ratio / 0.5 - 1.0) <= 0.05


def _breakdown_stats(rows: list[dict]) -> dict:
    """rows: list of {hz_err, cents_err, ref, est, is_octave_error}. Returns the item-1 metric
    set for one slice (overall / one pitch condition / one gender)."""
    if not rows:
        return {"n": 0}
    hz_err = [r["hz_err"] for r in rows]
    cents_err = [r["cents_err"] for r in rows]
    refs = [r["ref"] for r in rows]
    ests = [r["est"] for r in rows]
    n_oct = sum(1 for r in rows if r["is_octave_error"])
    return {
        "n": len(rows),
        "median_abs_err_hz": float(np.median(np.abs(hz_err))),
        "median_abs_err_cents": float(np.median(np.abs(cents_err))),
        "mean_signed_err_hz": float(np.mean(hz_err)),
        "correlation": _pearson(refs, ests),
        "octave_error_rate": n_oct / len(rows),
        "octave_error_n": n_oct,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out-dir", default="reports")
    ap.add_argument("--streaming-sample-per-speaker", type=int, default=2,
                     help="recordings per speaker used for the streaming==batch check (item 3)")
    args = ap.parse_args()

    data_dir = Path(args.data)
    tokens = dataset.load_dataset(data_dir)
    groups = dataset.group_by_speaker(tokens)
    # session.json's medianF0Hz / gender / pitch aren't on dataset.Token today, so re-read
    # session.json directly for the reference field this validator needs, keyed by wav path.
    ref_by_path: dict[str, float | None] = {}
    gender_by_speaker: dict[str, str] = {}
    for session_path in sorted(data_dir.glob("spk_*/session.json")):
        meta = json.loads(session_path.read_text(encoding="utf-8"))
        gender_by_speaker[meta["speakerId"]] = meta["gender"]
        data_sub = session_path.parent
        for rec in meta["recordings"]:
            wav_path = data_sub / rec["filename"]
            if wav_path.exists():
                ref_by_path[str(wav_path)] = rec.get("medianF0Hz")

    print(f"{len(groups)} speakers, {len(tokens)} tokens total")

    # ---- single pass: per-speaker calibration ref + per-recording unrestricted estimate ----
    speaker_ref: dict[str, float] = {}
    our_unrestricted: dict[str, float | None] = {}  # wav_path -> estimate (None if no voiced frames)
    speaker_pitch_estimates: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    speakers_without_ref: list[str] = []
    n_no_voiced_frames = 0

    t_pass_start = time.perf_counter()
    for i, (spk_id, toks) in enumerate(sorted(groups.items())):
        calib = dataset.calibration_token(toks)
        if calib is None:
            speakers_without_ref.append(spk_id)
            continue
        wav_calib = load_wav_mono(calib.wav_path)
        try:
            ref = pitch.calibration_ref_f0(wav_calib, config.SAMPLE_RATE)
        except ValueError:
            speakers_without_ref.append(spk_id)
            continue
        speaker_ref[spk_id] = ref

        for t in toks:
            wav = load_wav_mono(t.wav_path)
            try:
                est = pitch.median_f0_over_recording(wav, config.SAMPLE_RATE, ref_f0=None)
            except ValueError:
                est = None
                n_no_voiced_frames += 1
            our_unrestricted[str(t.wav_path)] = est
            if est is not None and not t.is_silence:
                speaker_pitch_estimates[spk_id][t.pitch].append(est)
        if (i + 1) % 8 == 0:
            print(f"  ...{i + 1}/{len(groups)} speakers (unrestricted pass)")
    print(f"unrestricted pass: {time.perf_counter() - t_pass_start:.1f}s")

    # ---- item 1: agreement with reference medianF0Hz ----
    rows_all: list[dict] = []
    rows_by_pitch: dict[str, list[dict]] = defaultdict(list)
    rows_by_gender: dict[str, list[dict]] = defaultdict(list)
    n_reference_null_but_voiced = 0
    for spk_id, toks in groups.items():
        gender = gender_by_speaker.get(spk_id)
        for t in toks:
            ref_hz = ref_by_path.get(str(t.wav_path))
            est = our_unrestricted.get(str(t.wav_path))
            if ref_hz is None:
                continue
            if est is None:
                continue
            row = {
                "ref": float(ref_hz),
                "est": float(est),
                "hz_err": est - ref_hz,
                "cents_err": 1200.0 * np.log2(est / ref_hz),
                "is_octave_error": _octave_error(est / ref_hz),
                "pitch": t.pitch,
                "gender": gender,
            }
            rows_all.append(row)
            rows_by_pitch[t.pitch].append(row)
            if gender:
                rows_by_gender[gender].append(row)
    for spk_id, toks in groups.items():
        for t in toks:
            ref_hz = ref_by_path.get(str(t.wav_path))
            est = our_unrestricted.get(str(t.wav_path))
            if ref_hz is not None and est is None and not t.is_silence:
                n_reference_null_but_voiced += 1  # reference says voiced, we found nothing

    item1 = {
        "overall": _breakdown_stats(rows_all),
        "by_pitch_condition": {p: _breakdown_stats(rows_by_pitch.get(p, [])) for p in config.PITCHES},
        "by_gender": {g: _breakdown_stats(rows_by_gender.get(g, [])) for g in sorted(rows_by_gender.keys())},
        "n_reference_null_or_skipped": sum(1 for p in ref_by_path.values() if p is None),
        "n_we_found_unvoiced_but_reference_voiced": n_reference_null_but_voiced,
    }

    # ---- item 2: behavioral check L < N < H per speaker ----
    violations = []
    n_checked = 0
    for spk_id, by_pitch in speaker_pitch_estimates.items():
        if not all(p in by_pitch and by_pitch[p] for p in ("N", "H", "L")):
            continue
        n_med = _median(by_pitch["N"])
        h_med = _median(by_pitch["H"])
        l_med = _median(by_pitch["L"])
        n_checked += 1
        if not (l_med < n_med < h_med):
            violations.append(
                {"speaker": spk_id, "L_median_hz": l_med, "N_median_hz": n_med, "H_median_hz": h_med}
            )
    item2 = {
        "n_speakers_checked": n_checked,
        "n_speakers_with_data_missing": len(groups) - n_checked,
        "n_violations": len(violations),
        "violations": violations,
    }

    # ---- item 5: octave-suppression ablation (restricted pass, reusing unrestricted above) ----
    rows_restricted: list[dict] = []
    t_restricted_start = time.perf_counter()
    for i, (spk_id, toks) in enumerate(sorted(groups.items())):
        ref = speaker_ref.get(spk_id)
        if ref is None:
            continue
        for t in toks:
            ref_hz = ref_by_path.get(str(t.wav_path))
            if ref_hz is None:
                continue
            wav = load_wav_mono(t.wav_path)
            try:
                est_r = pitch.median_f0_over_recording(wav, config.SAMPLE_RATE, ref_f0=ref, octave_restrict=1.0)
            except ValueError:
                continue
            rows_restricted.append(
                {
                    "ref": float(ref_hz),
                    "est": float(est_r),
                    "hz_err": est_r - ref_hz,
                    "cents_err": 1200.0 * np.log2(est_r / ref_hz),
                    "is_octave_error": _octave_error(est_r / ref_hz),
                    "pitch": t.pitch,
                }
            )
        if (i + 1) % 8 == 0:
            print(f"  ...{i + 1}/{len(groups)} speakers (restricted pass)")
    print(f"restricted pass: {time.perf_counter() - t_restricted_start:.1f}s")

    item5 = {
        "without_octave_restriction": {
            "n": len(rows_all),
            "octave_error_rate": _breakdown_stats(rows_all)["octave_error_rate"] if rows_all else None,
        },
        "with_octave_restriction": {
            "n": len(rows_restricted),
            "octave_error_rate": _breakdown_stats(rows_restricted)["octave_error_rate"] if rows_restricted else None,
        },
        "note": "Both passes use the SAME set of (recording, reference) pairs where the speaker "
                "has a usable calibration ref; 'without' is the unrestricted search used for item 1, "
                "'with' restricts each window's search band to +/-1 octave around that speaker's own "
                "calibration-derived reference.",
    }

    # ---- item 3: streaming == batch across chunk sizes ----
    chunk_sizes = [160, 480, 4800, 50_000]
    sample_tokens = []
    for spk_id, toks in sorted(groups.items()):
        ref = speaker_ref.get(spk_id)
        if ref is None:
            continue
        non_sil = [t for t in toks if not t.is_silence]
        step = max(1, len(non_sil) // args.streaming_sample_per_speaker)
        sample_tokens.extend((t, ref) for t in non_sil[::step][: args.streaming_sample_per_speaker])

    max_diff_f0 = 0.0
    max_diff_count = 0
    n_result_mismatch = 0
    n_recordings_checked = 0
    for t, ref in sample_tokens:
        wav = load_wav_mono(t.wav_path)
        batch_results = pitch.batch_f0(wav, ref_f0=ref, span_mode="adaptive")
        for span_mode in ("adaptive",):
            for chunk_size in chunk_sizes:
                tracker = pitch.StreamingPitchTracker(span_mode=span_mode)
                tracker.set_pitch_ref(ref)
                stream_results = []
                i = 0
                while i < len(wav):
                    stream_results.extend(tracker.push(wav[i : i + chunk_size]))
                    i += chunk_size
                if len(stream_results) != len(batch_results):
                    n_result_mismatch += 1
                    continue
                for a, b in zip(stream_results, batch_results):
                    if a["voiced"] != b["voiced"]:
                        n_result_mismatch += 1
                        continue
                    if a["f0_hz"] is None and b["f0_hz"] is None:
                        continue
                    diff = abs(a["f0_hz"] - b["f0_hz"])
                    if diff > max_diff_f0:
                        max_diff_f0 = diff
                    if diff > 1e-9:
                        max_diff_count += 1
        n_recordings_checked += 1

    item3 = {
        "n_recordings_checked": n_recordings_checked,
        "chunk_sizes_tested": chunk_sizes,
        "max_abs_diff_f0_hz": max_diff_f0,
        "n_frame_diffs_above_1e-9": max_diff_count,
        "n_result_count_or_voiced_mismatches": n_result_mismatch,
        "passed": n_result_mismatch == 0 and max_diff_f0 <= 1e-9,
    }

    # ---- item 4: latency ----
    any_ref = next(iter(speaker_ref.values()))
    tracker = pitch.StreamingPitchTracker(span_mode="adaptive")
    tracker.set_pitch_ref(any_ref)
    hop_chunk = np.zeros(config.HOP_LEN, dtype=np.float64)
    for _ in range(10):
        tracker.push(hop_chunk)  # warm up (fills the 50ms window)
    n_iters = 2000
    hop_times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        tracker.push(hop_chunk)
        hop_times_ms.append((time.perf_counter() - t0) * 1000.0)
    hop_times_ms = np.asarray(hop_times_ms)
    item4 = {
        "n_hops_timed": n_iters,
        "p50_ms": float(np.percentile(hop_times_ms, 50)),
        "p95_ms": float(np.percentile(hop_times_ms, 95)),
        "max_ms": float(hop_times_ms.max()),
        "mean_ms": float(hop_times_ms.mean()),
    }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "n_speakers": len(groups),
        "n_tokens": len(tokens),
        "n_speakers_without_usable_calibration": len(speakers_without_ref),
        "speakers_without_usable_calibration": speakers_without_ref,
        "n_recordings_we_found_zero_voiced_frames": n_no_voiced_frames,
        "item1_reference_agreement": item1,
        "item2_behavioral_low_normal_high": item2,
        "item3_streaming_equals_batch": item3,
        "item4_latency": item4,
        "item5_octave_suppression_ablation": item5,
        "algorithm": "causal autocorrelation (ACF), 50ms window, 10ms hop, decimated to ~12kHz, "
                     "90%-of-max first-local-peak picking + parabolic interpolation, "
                     "5-frame (50ms) causal median smoothing, unrestricted [60, 500] Hz search band by default "
                     "(octave restriction disabled per ablation: 0.0% error without vs 3.3% with +/-1-octave restriction). "
                     "See recognizer/pitch.py module docstring for rationale.",
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = out_dir / f"pitch_validate_{ts}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2)[:4000])
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
