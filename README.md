# bubbi — 바람 폴라로이드

QR로 접속해 사진을 찍으면, 보이지 않는 바람이 합성된 폴라로이드 사진이 나오는 웹앱.

- 렌즈를 눌러 촬영 → 사진이 바로 출력되고, 까만 화면에서 서서히 현상
- 사진 속 주 대상을 찾아(U²-Net 경량 모델, 브라우저에서 실행) 바람이 윤곽에 달라붙고 휘감도록 합성
- 바람의 결은 캐릭터디자인 수업에서 직접 만든 바람 이미지(`tex/`)를 흐름 경로를 따라 WebGL로 휘어 그림
- 결과는 1080×1320 PNG로 저장

## 실행

정적 파일만으로 동작해요. 로컬에서는 간단한 서버로 열어 주세요.

```bash
python3 -m http.server 8000
# http://localhost:8000
```

## 구성

| 경로 | 내용 |
|---|---|
| `index.html` | 화면 |
| `app.js` | 촬영, 대상 인식, 바람 흐름 계산, 현상 연출, 저장 |
| `tex/` | 바람 텍스처 (피그마 원본에서 추출) |
| `models/u2netp.js` | U²-Net(u2netp) 모델 데이터 (base64) |
| `ort/` | onnxruntime-web 1.17.3 (WASM) |

## 출처

- U²-Net: Qin et al., Apache-2.0 — https://github.com/xuebinqin/U-2-Net (모델 파일은 rembg 배포본 사용)
- onnxruntime-web: Microsoft, MIT — https://github.com/microsoft/onnxruntime
