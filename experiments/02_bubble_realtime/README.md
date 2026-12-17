# 02 · 비눗방울 실시간 시각화 (소리짓)

한국어 단모음 7종을 실시간 인식해 비눗방울로 시각화하는 설치의 현재 코드.
2026-10-30 1차 전시와 HCIK 2027 투고에 쓴 구성이다.

## 구성

```
recognition/   인식 서버 (Python, GPU)
ui/            브라우저 UI (React + Vite)
```

마이크는 접속한 쪽(전시장)에 있고 GPU 는 연구실 PC 에 있다.
브라우저가 원시 PCM 을 WebSocket 으로 보내고, 서버가 10 ms 마다
모음·피치·세기를 돌려준다.

```
브라우저(마이크) ──wss──▶ Cloudflare 터널 ──▶ 인식 서버 127.0.0.1:8765
                ◀── 모음·피치·rms (10 ms 마다) ──┘
```

## 실행

**인식 서버** (GPU 필요, 창을 닫지 말 것)

```
pip install -r recognition/requirements-cuda.txt
# recognition/.ws_token 에 임의의 접속 토큰을 한 줄로 넣는다
powershell -ExecutionPolicy Bypass -File recognition/run_server.ps1
powershell -ExecutionPolicy Bypass -File recognition/run_tunnel.ps1
```

`run_tunnel.ps1` 이 공유할 주소를 찍는다. **Quick Tunnel 주소는 재시작마다 바뀐다.**

**UI**

```
cd ui && npm install && npm run dev
```

접속 주소 형태:

```
<UI 주소>/?ws=wss://<터널>/&key=<.ws_token 값>
```

### 쿼리 옵션

| | |
| --- | --- |
| `?gate=1` | 모음 확률이 0.90 미만이면 글자 대신 회오리. `?gate=0.95` 처럼 임계 지정 가능 |
| `?thresh=0.035` | 발성 문턱. 입김 문턱은 이 값의 1.8배 |
| `?diag=1` | 입김 판정 네 조건을 콘솔에 찍는다 |

전부 기본 꺼짐이다.

## 모델

- 특징 추출: `kresnik/wav2vec2-large-xlsr-korean` 12층, 가중치 고정, 800 ms 인과 윈도우
- 분류기: MLP 1024–64–8, 3시드 확률 평균 + 200 ms 이동평균
- `models/vowel_pretrained_v1_portable.npz` — 학습된 가중치. 참조 입출력쌍을
  합성으로 교체한 반출본이라 그대로 쓸 수 있다.

## 성능 (32명 화자 단위 교차검증, 672건)

| | 발화 | 발성 핵 프레임 |
| --- | --- | --- |
| MFCC + MLP | 0.7812 | 0.7426 |
| 사전학습 + MLP | 0.8676 | 0.8433 |
| **배포 구성** (3시드 앙상블 + 평활화) | **0.8735** | **0.8348** |

잔여 프레임 오류의 22.2% 가 '오–우' 쌍이다.

## 올리지 않은 것

참가자 음성과 그 파생물은 **동의 범위가 "연구용 PC 로컬 저장"** 이라
저장소에 넣지 않는다.

- 녹음 원본 (`data/`)
- wav2vec2 임베딩 캐시 (`.cache/`)
- 화자별 수치·메타데이터 (`reports/`)
- `vowel_pretrained_v1.npz` (참조쌍이 실제 참가자 임베딩)

## 원본 저장소

- 인식: https://github.com/Voice-Typo/voice-recognition
- UI: https://github.com/Voice-Typo/voice-ui
