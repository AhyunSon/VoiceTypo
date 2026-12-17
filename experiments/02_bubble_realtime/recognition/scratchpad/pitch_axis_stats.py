"""성별이 음높이 매핑의 옳은 축인가 — 비교 통계를 같은 종류로 맞춰 다시 잰다.

기존 기록의 "여성 내부 산포 18.3반음 > 성별 간 격차 12.1반음"은
  - 18.3 = 여성 12명의 최소~최대 '범위'
  - 12.1 = 남녀 '중앙값 사이 거리'
로, 서로 다른 종류의 통계를 비교한 것이다. 범위는 표본 수가 늘면 커지기만 하므로
(여 12명 vs 남 20명) 비교가 불공평하다.

여기서는 양쪽에 같은 통계를 쓴다:
  - 분산분해(eta^2): 화자 간 음높이 분산 중 성별이 설명하는 비율
  - 성별 내 표준편차 vs 성별 간 평균 차이 (= Cohen's d)
  - 분포 겹침 (표본 수에 강건)
  - 개인 피치 폭: Hz 와 반음에서 각각 성별 비교
"""
import json
import sys
import io
from pathlib import Path

import numpy as np
from scipy import stats

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DATA = Path(r"C:\Users\eunyy\2026_BTS_SST\voice_collector\data")
REF_HZ = 100.0
MIN_REC = 4  # 한 조건에서 유효 녹음이 이보다 적으면 그 조건은 버린다


def st(f):
    """Hz -> 반음 (기준 100Hz; 모든 '차이' 계산에서 기준은 상쇄된다)"""
    return 12.0 * np.log2(np.asarray(f, dtype=float) / REF_HZ)


def load():
    rows, skipped = [], []
    for sess in sorted(DATA.glob("spk_*/session.json")):
        d = json.loads(sess.read_text(encoding="utf-8"))
        g = d.get("gender")
        recs = d.get("recordings") or []
        cond = {}
        for p in ("N", "H", "L"):
            vals = [
                r["medianF0Hz"]
                for r in recs
                if r.get("pitch") == p
                and r.get("vowel") != "sil"
                and r.get("medianF0Hz")
            ]
            if len(vals) >= MIN_REC:
                cond[p] = float(np.median(vals))
            else:
                skipped.append((d.get("speakerId"), p, len(vals)))
        rows.append({"spk": d.get("speakerId"), "gender": g, **cond})
    return rows, skipped


def main():
    rows, skipped = load()
    print(f"화자 {len(rows)}명 로드")
    if skipped:
        print(f"조건 미달로 버린 (화자, 조건, 유효녹음수): {skipped}")
    else:
        print("조건 미달로 버린 화자·조건 없음")

    F = [r for r in rows if r["gender"] == "F" and "N" in r]
    M = [r for r in rows if r["gender"] == "M" and "N" in r]
    if len(F) < 3 or len(M) < 3:
        print(f"!! 표본 부족 (F={len(F)}, M={len(M)})")
        return

    nF = np.array([r["N"] for r in F])
    nM = np.array([r["N"] for r in M])
    sF, sM = st(nF), st(nM)

    # ---------------------------------------------------------------- (1)
    print("\n" + "=" * 70)
    print("(1) 보통(N) 음높이 기술통계 — 화자 1명당 7모음의 중앙값")
    print("=" * 70)
    print(f"{'':6s} {'n':>3s} {'최소Hz':>8s} {'최대Hz':>8s} {'중앙Hz':>8s} "
          f"{'평균st':>9s} {'SD st':>8s} {'IQR st':>8s} {'범위st':>8s}")
    for lab, hz, s in (("여성", nF, sF), ("남성", nM, sM)):
        iqr = np.percentile(s, 75) - np.percentile(s, 25)
        print(f"{lab:6s} {len(hz):3d} {hz.min():8.1f} {hz.max():8.1f} "
              f"{np.median(hz):8.1f} {s.mean():9.3f} {s.std(ddof=1):8.3f} "
              f"{iqr:8.3f} {s.max()-s.min():8.3f}")
    print("  ('범위st' 가 기존 기록의 18.3 / 9.6 에 해당 — 표본 수에 민감하므로 보조 지표)")

    # ---------------------------------------------------------------- (2)
    print("\n" + "=" * 70)
    print("(2) 분산분해 — 화자 간 음높이 분산 중 성별이 설명하는 비율")
    print("=" * 70)
    allv = np.concatenate([sF, sM])
    gm = allv.mean()
    ss_b = len(sF) * (sF.mean() - gm) ** 2 + len(sM) * (sM.mean() - gm) ** 2
    ss_w = ((sF - sF.mean()) ** 2).sum() + ((sM - sM.mean()) ** 2).sum()
    ss_t = ss_b + ss_w
    eta2 = ss_b / ss_t
    Fst, p_an = stats.f_oneway(sF, sM)
    Wst, p_lev = stats.levene(sF, sM)
    print(f"  성별 간 제곱합 SS_between = {ss_b:9.3f}")
    print(f"  성별 내 제곱합 SS_within  = {ss_w:9.3f}")
    print(f"  전체          SS_total    = {ss_t:9.3f}")
    print(f"  eta^2 = SS_between/SS_total = {eta2:.4f}  ({eta2*100:.1f}%)")
    print(f"  일원분산분석 F = {Fst:.3f}, p = {p_an:.5f}")
    print(f"  Levene 등분산 검정 W = {Wst:.3f}, p = {p_lev:.5f}")
    print(f"  → 성별이 화자 간 음높이 분산의 {eta2*100:.1f}% 를 설명하고, "
          f"나머지 {100-eta2*100:.1f}% 는 성별 안에서 생긴다.")

    # ---------------------------------------------------------------- (3)
    print("\n" + "=" * 70)
    print("(3) 같은 통계로 맞춘 비교 — 성별 내 SD vs 성별 간 평균 차이 (반음)")
    print("=" * 70)
    sd_pool = np.sqrt(ss_w / (len(sF) + len(sM) - 2))
    diff = abs(sF.mean() - sM.mean())
    print(f"  성별 내 SD (여)      = {sF.std(ddof=1):7.3f} 반음")
    print(f"  성별 내 SD (남)      = {sM.std(ddof=1):7.3f} 반음")
    print(f"  합동 성별 내 SD      = {sd_pool:7.3f} 반음")
    print(f"  성별 간 평균 차이    = {diff:7.3f} 반음")
    print(f"  Cohen's d            = {diff/sd_pool:7.3f}")
    print("  (이 두 줄이 같은 종류의 통계다. 기존의 '범위 vs 중앙값 거리' 비교를 대체)")

    # ---------------------------------------------------------------- (4)
    print("\n" + "=" * 70)
    print("(4) 분포 겹침 — 표본 수에 강건")
    print("=" * 70)
    lo, hi = max(nF.min(), nM.min()), min(nF.max(), nM.max())
    if lo < hi:
        inF = int(((nF >= lo) & (nF <= hi)).sum())
        inM = int(((nM >= lo) & (nM <= hi)).sum())
        print(f"  겹치는 구간: {lo:.1f} ~ {hi:.1f} Hz")
        print(f"  그 안의 여성 {inF}/{len(nF)}명 ({inF/len(nF)*100:.0f}%), "
              f"남성 {inM}/{len(nM)}명 ({inM/len(nM)*100:.0f}%)")
    else:
        print("  겹치는 구간 없음")
    medM, medF = np.median(nM), np.median(nF)
    fb = int((nF < medM).sum())
    ma = int((nM > medF).sum())
    print(f"  남성 중앙값({medM:.1f}Hz)보다 낮은 여성: {fb}/{len(nF)}명")
    print(f"  여성 중앙값({medF:.1f}Hz)보다 높은 남성: {ma}/{len(nM)}명")

    # ---------------------------------------------------------------- (5)
    print("\n" + "=" * 70)
    print("(5) 개인 피치 폭 (높게 − 낮게) — Hz 와 반음에서 각각")
    print("=" * 70)
    def spans(group):
        hz, sem = [], []
        for r in group:
            if "H" in r and "L" in r:
                hz.append(r["H"] - r["L"])
                sem.append(st(r["H"]) - st(r["L"]))
        return np.array(hz), np.array(sem)

    hzF, semF = spans(F)
    hzM, semM = spans(M)
    print(f"{'':6s} {'n':>3s} {'Hz 평균':>9s} {'Hz SD':>8s} {'반음 평균':>10s} {'반음 SD':>9s}")
    for lab, h, s in (("여성", hzF, semF), ("남성", hzM, semM)):
        print(f"{lab:6s} {len(h):3d} {h.mean():9.1f} {h.std(ddof=1):8.1f} "
              f"{s.mean():10.3f} {s.std(ddof=1):9.3f}")

    if len(semF) >= 3 and len(semM) >= 3:
        t, pt = stats.ttest_ind(semF, semM, equal_var=False)
        u, pu = stats.mannwhitneyu(semF, semM, alternative="two-sided")
        th, pth = stats.ttest_ind(hzF, hzM, equal_var=False)
        d = semF.mean() - semM.mean()
        se = np.sqrt(semF.var(ddof=1)/len(semF) + semM.var(ddof=1)/len(semM))
        dfw = (semF.var(ddof=1)/len(semF) + semM.var(ddof=1)/len(semM))**2 / (
            (semF.var(ddof=1)/len(semF))**2/(len(semF)-1)
            + (semM.var(ddof=1)/len(semM))**2/(len(semM)-1))
        crit = stats.t.ppf(0.975, dfw)
        print(f"\n  [Hz]   Welch t = {th:6.3f}, p = {pth:.5f}")
        print(f"  [반음] Welch t = {t:6.3f}, p = {pt:.5f}")
        print(f"  [반음] Mann-Whitney U = {u:.1f}, p = {pu:.5f}")
        print(f"  [반음] 평균 차이(여−남) = {d:+.3f}, 95% CI "
              f"[{d-crit*se:+.3f}, {d+crit*se:+.3f}]")
        print(f"\n  주장 점검: Hz 차이는 크고(p={pth:.4f}) 반음 차이는 작다(p={pt:.4f}) "
              f"→ {'성립' if pth < 0.05 <= pt else '재검토 필요'}")

    # ---------------------------------------------------------------- (6)
    print("\n" + "=" * 70)
    print("(6) 논문에 쓸 수 있는 형태")
    print("=" * 70)
    print(f"  · 보통 음높이: 여성 {nF.min():.0f}~{nF.max():.0f} Hz (n={len(nF)}), "
          f"남성 {nM.min():.0f}~{nM.max():.0f} Hz (n={len(nM)})")
    if lo < hi:
        print(f"  · 두 분포는 {lo:.0f}~{hi:.0f} Hz 구간에서 겹친다")
    print(f"  · 남성 중앙값보다 낮은 여성 {fb}명, 여성 중앙값보다 높은 남성 {ma}명")
    print(f"  · 성별은 화자 간 음높이 분산의 {eta2*100:.1f}% 만 설명한다 "
          f"(일원분산분석 F={Fst:.2f}, p={p_an:.4f})")
    print(f"  · 성별 간 평균 차이 {diff:.1f} 반음 vs 성별 내 SD {sd_pool:.1f} 반음 "
          f"(Cohen's d = {diff/sd_pool:.2f})")
    if len(semF) >= 3 and len(semM) >= 3:
        print(f"  · 개인 피치 폭: Hz 로는 여 {hzF.mean():.0f} / 남 {hzM.mean():.0f} "
              f"(p={pth:.3f}), 반음으로는 여 {semF.mean():.1f} / 남 {semM.mean():.1f} "
              f"(p={pt:.3f})")


if __name__ == "__main__":
    main()
