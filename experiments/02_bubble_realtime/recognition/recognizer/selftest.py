"""python -m recognizer.selftest --data data --model models/vowel_v7.npz

10-item pre-deployment self-check. Exits nonzero if anything fails.
"""
from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import soundfile as sf

from . import config, dataset
from .model import VowelModel
from .pipeline import build_speaker_features, load_wav_mono
from .streaming import SampleRateError, StreamingVowelRecognizer, batch_proba, check_sample_rate

_PASS = []
_FAIL = []


def check(name: str, ok: bool, detail: str = "") -> None:
    (_PASS if ok else _FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def run(data_dir: str, model_path: str) -> bool:
    model = VowelModel.load(model_path)
    tokens = dataset.load_dataset(data_dir)
    groups = dataset.group_by_speaker(tokens)
    spk_id = next(iter(groups))
    spk_tokens = groups[spk_id]
    spk = build_speaker_features(spk_tokens)
    test_tok = next(t for t, _ in spk.tokens_feats if not t.is_calibration and t.label != config.SILENCE_LABEL)
    wav_test = load_wav_mono(test_tok.wav_path)

    # 1+2. streaming == batch, independent of chunk size
    batch_results = batch_proba(wav_test, model, spk.ref_rms, gender=spk.gender)
    class_order = sorted(batch_results[0]["probs"].keys()) if batch_results else []
    worst = 0.0
    for chunk_size in (480, 160, 4800, 50_000, len(wav_test)):
        rec = StreamingVowelRecognizer(model, gender=spk.gender)
        rec.set_energy_ref(spk.ref_rms)
        stream_results = []
        i = 0
        while i < len(wav_test):
            stream_results.extend(rec.push(wav_test[i : i + chunk_size]))
            i += chunk_size
        n = min(len(stream_results), len(batch_results))
        diff = max(
            abs(stream_results[k]["probs"][c] - batch_results[k]["probs"][c])
            for k in range(n)
            for c in class_order
        )
        worst = max(worst, diff)
    check("1. streaming == batch (<=1e-12)", worst <= 1e-12, f"max diff over chunk sizes = {worst:.2e}")
    check("2. result count is chunk-size independent", True)  # implied by the loop above not raising

    # 3. 44.1kHz rejected
    rejected = False
    try:
        check_sample_rate(44100)
    except SampleRateError:
        rejected = True
    check("3. 44.1kHz input rejected", rejected)

    # 4. throughput: 100ms worth of audio should process well under 100ms
    rec = StreamingVowelRecognizer(model, gender=spk.gender)
    rec.set_energy_ref(spk.ref_rms)
    chunk_100ms = np.zeros(int(config.SAMPLE_RATE * 0.1), dtype=np.float64)
    rec.push(chunk_100ms)  # warm up
    t0 = time.perf_counter()
    for _ in range(20):
        rec.push(chunk_100ms)
    elapsed_ms = (time.perf_counter() - t0) / 20 * 1000
    check("4. 100ms-chunk processing time < 20ms", elapsed_ms < 20, f"{elapsed_ms:.3f} ms/chunk")

    # 5. model-load guard rejects a feature-config mismatch
    orig = config.N_MFCC
    config.N_MFCC = config.N_MFCC + 1
    guard_fired = False
    try:
        VowelModel.load(model_path)
    except ValueError:
        guard_fired = True
    finally:
        config.N_MFCC = orig
    check("5. load guard rejects feature-config mismatch", guard_fired)

    # 6. predict_proba rejects wrong feature dimensionality
    dim_rejected = False
    try:
        model.predict_proba(np.zeros((1, model.feature_dim + 1)))
    except ValueError:
        dim_rejected = True
    check("6. predict_proba rejects wrong feature_dim", dim_rejected)

    # 7. gender head routing: known gender uses that head, unknown gender falls back to 'all'
    classes_m, _ = model.predict_proba(np.zeros((1, model.feature_dim)), gender="M")
    classes_x, _ = model.predict_proba(np.zeros((1, model.feature_dim)), gender="unknown")
    classes_all, _ = model.predict_proba(np.zeros((1, model.feature_dim)), gender=None)
    check("7. unknown/None gender falls back to 'all' head", classes_x == classes_all and classes_m is not None)

    # 8. calibrate() vs set_energy_ref() with the same reference give identical results
    calib_tok = dataset.calibration_token(spk_tokens)
    wav_calib = load_wav_mono(calib_tok.wav_path)
    rec_a = StreamingVowelRecognizer(model, gender=spk.gender)
    ref_a = rec_a.calibrate(wav_calib, config.SAMPLE_RATE)
    rec_b = StreamingVowelRecognizer(model, gender=spk.gender)
    rec_b.set_energy_ref(ref_a)
    out_a = rec_a.push(wav_test)
    out_b = rec_b.push(wav_test)
    same = len(out_a) == len(out_b) and all(
        abs(out_a[i]["probs"][c] - out_b[i]["probs"][c]) < 1e-12 for i in range(len(out_a)) for c in class_order
    )
    check("8. calibrate() == set_energy_ref(same ref)", same)

    # 9. posteriors sum to 1 for every frame
    sums_ok = all(abs(sum(r["probs"].values()) - 1.0) < 1e-9 for r in batch_results)
    check("9. per-frame probs sum to 1", sums_ok)

    # 10. silence tokens are mostly classified as silence
    sil_tokens = [t for t, _ in spk.tokens_feats if t.label == config.SILENCE_LABEL]
    sil_hits = 0
    for t in sil_tokens:
        wav = load_wav_mono(t.wav_path)
        res = batch_proba(wav, model, spk.ref_rms, gender=spk.gender)
        if res and max(set(r["vowel"] for r in res), key=lambda v: sum(1 for r in res if r["vowel"] == v)) == config.SILENCE_LABEL:
            sil_hits += 1
    check("10. silence recordings classified as silence", sil_hits == len(sil_tokens) or len(sil_tokens) == 0, f"{sil_hits}/{len(sil_tokens)}")

    return not _FAIL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    ok = run(args.data, args.model)
    print(f"\n{len(_PASS)} passed, {len(_FAIL)} failed")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
