# vowel_repo — 2026소리짓 모음 인식기

RE:MARK(Levin & Lieberman, NPAR 2004)를 참조한 실시간 한국어 7모음(아·이·우·에·오·으·어) 인식
시스템이다. 버블 비주얼라이제이션 설치작품 "2026소리짓"(2026년 12월 전시)의 입력으로 쓰인다.
인식 경로는 동결된 `kresnik/wav2vec2-large-xlsr-korean`의 12번째 레이어 특징 위에 3시드 MLP
앙상블을 올린 구조이고, 화자 분리(LOSO) 기준 발화 정확도는 **0.8735**다.

## Requirements

- **Python 3.13** (기준 환경은 3.13.15. 다른 3.13.x에서도 동작할 가능성이 높지만 확인된 버전은 아니다.)
- **인식 모델에는 NVIDIA GPU가 반드시 필요하다.** 실측 수치(10ms hop 기준, 전부 CUDA graph
  최적화 적용):
  - RTX 5080: p95 **2.50ms** / 10ms hop → 여유 **4.0배**
  - Ryzen 9800X3D (CPU): p95 **50.2ms** / 10ms hop → 예산의 **5배 초과로 실패**

  즉 **NVIDIA GPU가 없는 노트북으로는 이 모델을 실시간으로 돌릴 수 없다.** CPU는 벤치마크·오프라인
  실험 용도로만 쓸 수 있다.

## Setup

Windows 기준, 순서대로 그대로 실행하면 된다.

```bash
git clone <this-repo-url> vowel_repo
```

```bash
cd vowel_repo
```

```bash
python -m venv .venv
```

```bash
.\.venv\Scripts\Activate.ps1
```

PowerShell 실행 정책 때문에 위 명령이 막히면("이 시스템에서 스크립트를 실행할 수 없습니다" 등),
아래로 현재 세션에서만 정책을 완화한다(영구 변경 아님):

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

GPU가 있는 머신:

```bash
pip install -r requirements-cuda.txt
```

GPU가 없는 머신(벤치마크/오프라인 실험만):

```bash
pip install -r requirements-cpu.txt
```

> `requirements-cuda.txt`/`requirements-cpu.txt`는 과제 사양에 적힌 `--index-url`이 아니라
> **`--extra-index-url`**로 PyTorch 휠 인덱스를 추가한다. `--index-url`을 쓰면 해당 인덱스가
> 기본 PyPI 인덱스를 **대체**해버려서 numpy==2.5.3 같은 버전을 그 인덱스에서 못 찾아
> 설치가 실패한다(실측 확인: `download.pytorch.org/whl/cu128`엔 numpy 2.5.2까지만 있음).
> `--extra-index-url`은 기본 PyPI를 유지한 채 PyTorch 전용 패키지만 추가로 찾는다. 아래
> "Verify before reporting"에서 두 파일 모두 깨끗하게 resolve됨을 실측으로 확인했다.

처음 실행할 때 `kresnik/wav2vec2-large-xlsr-korean` 체크포인트(약 1.2GB)를 HuggingFace에서
자동으로 내려받아 캐시한다. **첫 실행은 인터넷 연결이 필요하고 느리다.** 이후 실행은 캐시를 쓴다.

## Verify the install

두 명령으로 확인한다.

**1) 자가진단 10항목** — 동결 MFCC 베이스라인 모델(`models/vowel_v7.npz`)과 로컬 데이터셋으로
스트리밍/배치 경로 일치, 샘플레이트 가드, 처리 속도 등을 점검한다.

```bash
python -m recognizer.selftest --data <dataset-dir> --model models/vowel_v7.npz
```

`<dataset-dir>`은 화자별 wav가 들어있는 디렉터리(예: `../voice_collector/data`)다. **이 데이터는
연구용 PC 밖으로 배포되지 않는다** — 아래 "Model files" 참조. 데이터셋이 없는 머신에서는 이 항목을
건너뛰고 2)만으로 추론 경로를 확인하면 된다.

정상 출력(이 PC에서 실측):

```
[PASS] 1. streaming == batch (<=1e-12) -- max diff over chunk sizes = 5.55e-15
[PASS] 2. result count is chunk-size independent
[PASS] 3. 44.1kHz input rejected
[PASS] 4. 100ms-chunk processing time < 20ms -- 0.440 ms/chunk
[PASS] 5. load guard rejects feature-config mismatch
[PASS] 6. predict_proba rejects wrong feature_dim
[PASS] 7. unknown/None gender falls back to 'all' head
[PASS] 8. calibrate() == set_energy_ref(same ref)
[PASS] 9. per-frame probs sum to 1
[PASS] 10. silence recordings classified as silence -- 1/1

10 passed, 0 failed
```

`10 passed, 0 failed`가 아니면 설치가 잘못된 것이다.

**2) 배포 모델(사전학습 경로) 추론 일치 검증**

```bash
python -m recognizer.export_model fit --verify --out models/vowel_pretrained_v1_portable.npz --data .
```

`--data`는 `fit` 서브커맨드 공통 인자라 argparse가 강제로 요구하지만, `--verify`를 주면 코드가
`--data`를 읽기 전에 바로 반환하므로 **값은 실제로 쓰이지 않는다** — 존재하는 임의의 경로(위처럼
`.`)를 넣으면 된다. 최소 형태는 `--verify --out <path>` + 아무 `--data` 값이다.

정상 출력(이 PC에서 실측):

```
[export_model] verifying models\vowel_pretrained_v1_portable.npz ...
[export_model] ref_probs: max abs diff (recomputed vs stored) = 0.000e+00
[export_model] ref_smoothed_vowel: 0 mismatches out of 200 frames
[export_model] VERIFY OK: models\vowel_pretrained_v1_portable.npz reproduces bit-for-bit on this machine (3 seeds, 200 reference frames, 1 tokens).
```

`VERIFY OK`가 뜨면 **이 머신의 numpy 순추론 경로가 모델을 학습한 머신과 비트 단위로 일치**한다는
뜻이다. 즉 "특징(wav2vec2 임베딩) → 확률" 단계는 머신이 달라도 안전하다는 것을 증명한다 — 단
마이크→리샘플→윈도잉→정규화→wav2vec2 인코더까지의 앞단은 이 검증 범위 밖이므로(합성 입력만
씀), 인코더 경로까지 확인하려면 연구용 PC에서 실제 wav/캐시로 별도 검증해야 한다(배포 불가 데이터
의존이라 다른 머신에서는 재현 불가).

## Hardware check

실제 전시 PC(또는 다른 머신)에서 실시간성이 되는지 직접 재는 명령이다. **서버 hop은 반드시
10ms**이므로(아래 "Known constraints" 참조) `--hop-ms 10`을 명시한다.

GPU 머신:

```bash
python -m recognizer.bench_latency --device cuda --layers-truncated --optimize cudagraph --hop-ms 10
```

CPU 머신:

```bash
python -m recognizer.bench_latency --device cpu --layers-truncated --hop-ms 10
```

출력 끝의 `=== VERDICT ===` 블록을 본다:

```
p95 total (direct) / budget        = 0.25  -> FITS (headroom factor = budget/p95 = 4.00x)  (comfortably fits)
```

- `-> FITS` / `-> DOES NOT FIT`가 판정이다.
- `headroom factor = budget/p95`가 1.0보다 작으면 예산 초과(실시간 불가), 1.5배 미만이면
  "여유가 얇다"는 경고가 같이 찍힌다.
- 측정은 CPU 부하에 민감하다(커널 실행 오버헤드 제약) — 다른 작업을 끄고 측정할 것.

## Model files

- `models/vowel_pretrained_v1_portable.npz` — **배포용(distributable) 모델.** 가중치는 실제
  모델과 동일하고, 동봉된 참조 입출력쌍(cross-machine 검증용)은 참가자 음성이 아니라 합성
  가우시안 입력으로 만든 것이다. 이 파일만 공유해도 된다(예: GitHub Release 자산으로).
- `models/vowel_pretrained_v1.npz`는 **배포하면 안 된다.** 이 파일의 참조 입출력쌍은 실제 참가자
  음성에서 뽑은 wav2vec2 임베딩과 화자/성별을 특정할 수 있는 토큰 id를 담고 있고, 참가자 동의
  범위가 연구용 PC 내 로컬 저장으로 한정돼 있다.
- 같은 이유로 `voice_collector/data/`, `.cache/`, `reports/`도 연구용 PC 밖으로 나가서는 안
  된다(둘 다 이미 `.gitignore`에 들어있지만, 다른 경로로 복사·전송하는 것도 금지).

## Known constraints

- 서버 hop은 반드시 10ms여야 한다 (`STABLE_FRAMES=20`이 200ms 평활이 되는 것은 hop이 10ms일
  때뿐이다 — 20ms hop으로 돌리면 같은 설정이 조용히 400ms 평활이 된다).
- 런타임은 캘리브레이션 `ref_rms`로 학습과 똑같이 나눠야 한다 (생략하면 프레임의 1.2%에서
  argmax가 뒤집힌다).
- `torch.compile`은 쓰면 안 된다 (수치 편차가 학습/추론 불일치를 일으킨다).
