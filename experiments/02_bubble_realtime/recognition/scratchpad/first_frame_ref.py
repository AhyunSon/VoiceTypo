"""첫 발성으로 잡은 개인 기준이 얼마나 빗나가는가.

UI 는 첫 유성 프레임의 f0 를 그 화자의 기준(pitchAvg)으로 삼는다
(SoriJit.jsx: `if(!(this.pitchAvg > 0)) this.pitchAvg = pitch;`).
발성 시작 순간은 성대 진동이 막 붙는 구간이라 f0 가 가장 불안정한 지점인데,
그 한 프레임이 세션 전체의 색·회전 기준이 된다.

여기서 재는 것: 보통(N) 조건 녹음에서
  (a) 첫 유성 프레임  vs  그 녹음의 유성 구간 중앙값
  (b) 앞 1.2초(워밍업 구간) 유성 프레임의 중앙값  vs  같은 중앙값
오차는 반음으로 보고한다. 매핑 폭이 ±3 반음(PITCH_SPAN)이므로 그 대비로 읽는다.

⚠️ 한계: 이 녹음들은 "일부러 길게 낸 지속 모음"이라 전시장의 즉흥 발성과 다르다.
   관람객은 더 짧고 불안정하게 시작할 가능성이 높으므로 아래 수치는 낙관적 하한으로 봐야 한다.
"""
import json
import sys
import io
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from recognizer import pitch as P  # noqa: E402
from recognizer import features  # noqa: E402

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DATA = Path(r"C:\Users\eunyy\2026_BTS_SST\voice_collector\data")
WARMUP_MS = 1200.0                      # SoriJit.PITCH_REF_MS
HOP_MS = P.PITCH_HOP_LEN / 48000 * 1000  # 피치 경로의 hop (ms)
WARMUP_FRAMES = int(round(WARMUP_MS / HOP_MS))
RMS_GATE = 0.0046   # UI 발성 문턱(thresh 0.05, sens 1.2)에 해당하는 원시 rms
SPAN = 3.0                               # SoriJit.PITCH_SPAN (±3 반음 = 색 전 범위)


def read_wav(p: Path):
    with wave.open(str(p), "rb") as w:
        n, sw, ch = w.getnframes(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(n)
    if sw != 2:
        return None
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x


def st(a, b):
    """a 가 b 보다 몇 반음 위인가"""
    return 12.0 * np.log2(a / b)


def main():
    print(f"hop {HOP_MS:.1f}ms · 워밍업 {WARMUP_MS:.0f}ms = {WARMUP_FRAMES}프레임 · 매핑 폭 ±{SPAN} 반음\n")

    rows = []
    skipped = 0
    for sess in sorted(DATA.glob("spk_*/session.json")):
        d = json.loads(sess.read_text(encoding="utf-8"))
        for rec in d.get("recordings", []):
            if rec.get("pitch") != "N" or rec.get("vowel") == "sil":
                continue
            wav = read_wav(sess.parent / rec["filename"])
            if wav is None:
                skipped += 1
                continue
            # UI 와 같은 조건으로 거른다: 세기가 발성 문턱을 넘은 프레임만 기준 후보가 된다.
            # SoriJit: level = min(1, rawRms*9*sens), sens 1.2, thresh 0.05 → rawRms > 0.0046
            res = P.batch_f0(wav, ref_f0=None)
            fr = features.frame_signal(wav, frame_len=P.PITCH_FRAME_LEN, hop_len=P.PITCH_HOP_LEN)
            rms = np.sqrt((fr.astype(np.float64) ** 2).mean(axis=1))
            n = min(len(res), len(rms))
            f0 = [res[i]["f0_hz"] for i in range(n)
                  if res[i]["voiced"] and res[i]["f0_hz"] and rms[i] > RMS_GATE]
            if len(f0) < WARMUP_FRAMES + 5:
                skipped += 1
                continue
            f0 = np.asarray(f0, dtype=float)
            true_ref = float(np.median(f0))              # 그 발성의 진짜 중심
            first = float(f0[0])                          # 현재 방식: 첫 유성 프레임
            warm = float(np.median(f0[:WARMUP_FRAMES]))   # 제안 방식: 앞 1.2초 중앙값
            rows.append({
                "spk": d["speakerId"], "gender": d.get("gender"), "vowel": rec["vowel"],
                "e_first": st(first, true_ref), "e_warm": st(warm, true_ref),
            })

    if not rows:
        print("!! 분석할 녹음이 없습니다")
        return
    print(f"녹음 {len(rows)}개 분석 (건너뜀 {skipped}개)\n")

    ef = np.array([r["e_first"] for r in rows])
    ew = np.array([r["e_warm"] for r in rows])

    print("=" * 66)
    print("기준 오차 (반음) — 그 발성의 유성 구간 중앙값을 '참값'으로 둠")
    print("=" * 66)
    print(f"{'방식':24s} {'중앙':>8s} {'평균|오차|':>10s} {'p90|오차|':>10s} {'최대|오차|':>10s}")
    for lab, e in (("첫 유성 프레임 (현재)", ef), (f"앞 {WARMUP_MS:.0f}ms 중앙값 (제안)", ew)):
        a = np.abs(e)
        print(f"{lab:24s} {np.median(e):+8.2f} {a.mean():10.2f} "
              f"{np.percentile(a,90):10.2f} {a.max():10.2f}")

    print("\n" + "=" * 66)
    print(f"매핑 폭(±{SPAN} 반음) 대비 — 오차가 이 폭을 넘으면 색이 반대쪽 끝으로 간다")
    print("=" * 66)
    for lab, e in (("첫 유성 프레임", ef), ("앞 1.2초 중앙값", ew)):
        a = np.abs(e)
        print(f"{lab:16s}  |오차|>1 반음 {100*(a>1).mean():5.1f}%  "
              f">2 반음 {100*(a>2).mean():5.1f}%  "
              f">{SPAN:.0f} 반음 {100*(a>SPAN).mean():5.1f}%")

    print("\n" + "=" * 66)
    print("개선폭")
    print("=" * 66)
    print(f"  평균 절대오차  {np.abs(ef).mean():.2f} → {np.abs(ew).mean():.2f} 반음 "
          f"({(1-np.abs(ew).mean()/np.abs(ef).mean())*100:+.0f}%)")
    print(f"  ±3 반음 초과   {100*(np.abs(ef)>SPAN).mean():.1f}% → {100*(np.abs(ew)>SPAN).mean():.1f}%")

    print("\n(한계) 일부러 길게 낸 지속 모음 기준이므로 전시장의 즉흥 발성보다 낙관적일 수 있음")


if __name__ == "__main__":
    main()
