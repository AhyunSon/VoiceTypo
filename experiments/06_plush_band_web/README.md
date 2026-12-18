# 06 털실머리 인형 밴드 — 음성 반응 웹 프로토타입

작성자: jaewon
브랜치: jaewon
기간:  2026-12 ~ 진행중

## 무엇 / 왜

움찔이 5마리(털실머리 봉제인형 밴드)를 블렌더로 만들고, 그 인형이 **목소리에 맞춰 움직이는 모습**을 웹에서 미리 보는 프로토타입.
실제 기구를 만들기 전에 소리 → 움직임 매핑을 눈으로 확인하고 다듬기 위한 실험.

- 노랑(1번)·분홍(3번)이 똑같이 움직이고, 나머지 3마리는 정지.
- 마이크 소리를 받아 음높이·모음·길이·크기를 읽고 인형 자세로 바꾼다.
- 모음 인식은 `02_formant`(포먼트 7모음 인식기)를 옮겨 와서 사용.

## 바로 보기 (공개 주소)

| 페이지 | 주소 | 내용 |
| --- | --- | --- |
| 실시간 3D 공연 | https://hurjwon.github.io/voicetypo-live/perform3d.html | 브라우저에서 3D로 실시간 렌더 |
| 이미지판 공연 | https://hurjwon.github.io/voicetypo-live/perform.html | 블렌더로 미리 렌더한 자세 이미지로 재생 |
| 라이브 | https://hurjwon.github.io/voicetypo-live/live.html | 이전 버전(5마리 제스처 클립) |

전체 이미지까지 포함된 웹 원본 저장소: https://github.com/hurjwon/voicetypo-live

## 움직임 매핑

| 소리 | 움직임 |
| --- | --- |
| 음높이 | 앞뒤 굽힘. 서 있는 상태 = 180, 낮을수록 앞으로 숙임(0 = 완전히 접힘), 높을수록 뒤로 젖힘(210 = 뒤로 30°) |
| 모음 | 방향. 8모음을 360° ÷ 8 = 45° 간격 방향에 배정, 그 방향으로 돌아섬 |
| 글라이드 ("아~~이~~") | 한 숨 안에서 모음이 바뀌면 소리를 따라 천천히 돌면서 굽힘도 같이 바뀜 → 곡선 |
| 긴 소리 | 위아래 바운스 |
| 큰 소리 | 좌우로 살짝 떨림 |
| 시작 / 종료 | 뒤돌아 있음 → 정면 → 인사 → 공연 / 정면 → 인사 → 뒤돌기 |

## 폴더

```
06_plush_band_web/
├── site/            웹 페이지 (GitHub Pages에 올린 것과 같은 코드)
│   ├── perform3d.html, rt3d.js      실시간 3D 공연 (three.js)
│   ├── perform.html, perform_app.js 이미지판 공연 + 음성 인식·움직임 로직
│   ├── live.html, index.html, app_live.js  이전 라이브 버전
│   ├── rt/          3D용 인형 데이터 (노랑·분홍 몸, 털실 경로)
│   ├── assets3d/    3D 배경판
│   ├── anim/*/rest.*  정지한 3마리 이미지
│   └── assets/, poses/, poses_tmp/  작은 이미지·설정
└── src/             perform_app.js 를 만드는 원본
    ├── perform_core.js   움직임·공연 로직 원본
    ├── live_part2.js     02_formant 인식기 포팅 원본
    └── build_perform.py  위 둘을 합쳐 site/perform_app.js 생성
```

## 실행

```
cd site
python -m http.server 8765
```
브라우저에서 `http://127.0.0.1:8765/perform3d.html` → 마이크 허용 → 소리 내기.

- 저장소 용량 규칙 때문에 **이미지판(perform.html)·라이브(live.html)용 자세 이미지(약 100 MB, grid/ grid_s/ anim/)는 넣지 않았음.** 두 페이지는 위 공개 주소에서 보면 됨.
- `src/` 를 고친 뒤에는 `python build_perform.py` 로 `perform_app.js` 를 다시 만들어 `site/` 에 복사.
- 외부 인식 서버를 쓸 때는 주소 뒤에 `?ws=서버주소&key=열쇠` 를 붙임. 열쇠는 코드에 넣지 않음.

## 블렌더 원본

블렌더 파일(5마리 각자 + 밴드 전체, 합계 약 950 MB)은 GitHub 용량 제한(파일당 100 MB) 때문에 저장소에 넣지 않고 따로 전달.

## 상태

- 웹 프로토타입: 공개 주소에서 동작 (실시간 3D, 이미지판)
- 피지컬 프로토타입: 움직임 매핑을 피그마로 정리해 엔지니어에게 전달, 기구 설계 진행 예정
- 미확정: 8번째 모음, 모음 순서·방향 배정, 모터 4개 배정
