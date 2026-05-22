# Meeting Summarizer

오디오/비디오 회의 파일을 구조화된 회의록으로 변환합니다. 음성 인식, 화자 분리, LLM 요약을 자동으로 수행합니다.

![Meeting Summarizer](demo.png)

## 구성

| 모듈 | 설명 |
|------|------|
| `backend/` | Python — ML 파이프라인 + FastAPI 서버 + CLI |
| `frontend/` | React + TypeScript — 웹 UI |

자세한 설계는 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)와 [docs/UML.md](docs/UML.md)를 참고하세요.

## 파이프라인

1. **전처리** — FFmpeg으로 입력 오디오/비디오를 16kHz 모노 WAV로 변환
2. **음성 인식** — [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (large-v3-turbo) 기반 음성-텍스트 변환
3. **화자 분리** (선택) — [SpeechBrain](https://github.com/speechbrain/speechbrain) ECAPA-TDNN 임베딩 + 응집 클러스터링 기반 화자 식별
4. **정렬** — 음성 인식 결과와 화자 정보를 시간 겹침 기준으로 매칭
5. **요약** (선택) — [HuggingFace Transformers](https://huggingface.co/docs/transformers) (Qwen2.5-3B-Instruct) 기반 구조화된 요약 생성

## 요구 사항

- Python 3.10+
- Node.js 18.18+ (웹 UI 사용 시)
- CUDA 호환 GPU
- FFmpeg

## 설치

### 백엔드

```bash
cd backend

# 1. PyTorch 설치 (CUDA 12.x)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. 의존성 설치
pip install -r requirements.txt
```

게이트된 LLM 모델을 사용하는 경우 `backend/.env`에 HuggingFace 토큰을 설정합니다 (`.env.example` 참고).

### 프론트엔드

```bash
cd frontend
npm install
```

## 사용법

### 웹 UI

터미널 두 개로 백엔드와 프론트엔드를 각각 실행합니다.

```bash
# 터미널 1 — 백엔드 API 서버
cd backend
uvicorn api.main:app --reload --port 8000

# 터미널 2 — 프론트엔드 개발 서버
cd frontend
npm run dev
```

브라우저에서 `http://localhost:5173`에 접속합니다. (Vite 개발 서버가 `/api` 요청을 백엔드로 프록시합니다.)

주요 기능:
- 파일 업로드 및 옵션 선택 (언어 · 화자 분리 ON/OFF · LLM 요약 ON/OFF)
- 실시간 진행 상황 표시
- 화자별 색상 구분된 녹취록
- 회의 요약 및 화자별 발언 시간 통계
- TXT / DOCX / SRT / JSON 포맷으로 결과 다운로드

### CLI

단발성 배치 처리에는 CLI를 사용합니다. `backend/` 디렉터리에서 실행합니다.

```bash
cd backend

# 기본 사용 (화자 분리 없이)
python main.py -i meeting.mp3 --no-diarization

# 화자 분리 포함
python main.py -i meeting.mp3

# 언어 및 화자 수 지정
python main.py -i meeting.mp3 -l ko -n 3

# 출력 디렉토리 및 포맷 지정
python main.py -i meeting.mp4 -o results -f txt docx srt json

# LLM 요약 생략
python main.py -i meeting.wav --no-summary

# 화자 분리 + 요약 모두 생략 (녹취록만 생성)
python main.py -i meeting.wav --no-diarization --no-summary
```

#### CLI 옵션

| 옵션                 | 축약  | 설명                                          |
|----------------------|-------|-----------------------------------------------|
| `--input`            | `-i`  | 입력 오디오/비디오 파일 경로 (필수)            |
| `--language`         | `-l`  | 언어 코드: `ko`, `en` (기본값: config 설정값)  |
| `--num-speakers`     | `-n`  | 화자 수 (기본값: 2)                            |
| `--output`           | `-o`  | 출력 디렉토리 (기본값: `output`)               |
| `--format`           | `-f`  | 내보내기 포맷 (기본값: `txt docx srt json`)    |
| `--no-diarization`   |       | 화자 분리 건너뛰기                             |
| `--no-summary`       |       | LLM 요약 생략                                 |
| `--config`           | `-c`  | config.yaml 파일 경로                         |

## 지원 포맷

**입력**: mp3, wav, flac, ogg, mp4, webm, m4a, avi

**출력**: TXT, DOCX, SRT (자막), JSON

## 설정

`backend/config/config.yaml` 파일을 수정하여 동작을 변경할 수 있습니다:

```yaml
# 음성 인식 설정
asr:
  model_size: "large-v3-turbo"
  device: "cuda"
  compute_type: "int8"        # int8: VRAM 절약, float16: 품질 우선
  language: "ko"

# 화자 분리 설정 (선택 기능)
diarization:
  model: "speechbrain/spkrec-ecapa-voxceleb"
  num_speakers: null           # null: 기본 2명, 알면 설정
  window_duration: 1.5         # 슬라이딩 윈도우 크기 (초)
  step_duration: 0.75          # 슬라이딩 윈도우 스텝 (초)

# LLM 요약 설정
llm:
  model: "Qwen/Qwen2.5-3B-Instruct"
  temperature: 0.3
  max_context: 16384

# UI 설정
ui:
  max_upload_size_mb: 500      # 최대 업로드 크기
```

## API 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| `GET` | `/api/health` | 헬스 체크 |
| `POST` | `/api/jobs` | 파일 업로드 + 작업 생성 |
| `GET` | `/api/jobs` | 전체 작업 목록 |
| `GET` | `/api/jobs/{id}` | 작업 상태/진행률 조회 |
| `GET` | `/api/jobs/{id}/result` | 완료 작업의 녹취록/요약/통계 |
| `GET` | `/api/jobs/{id}/download/{fmt}` | 결과 파일 다운로드 |
| `DELETE` | `/api/jobs/{id}` | 작업 및 출력 파일 삭제 |

## 프로젝트 구조

```
meeting-summarizer/
├── backend/
│   ├── main.py             # CLI 진입점
│   ├── app.py              # (레거시) Streamlit UI
│   ├── config/
│   │   └── config.yaml     # 설정 파일
│   ├── api/                # FastAPI 웹 API
│   │   ├── main.py         # API 라우트
│   │   ├── jobs.py         # 작업 큐 + 워커
│   │   └── pipeline.py     # 파이프라인 래퍼
│   ├── src/                # ML 파이프라인
│   │   ├── preprocessor.py # 오디오 전처리 (FFmpeg)
│   │   ├── transcriber.py  # 음성 인식 (faster-whisper)
│   │   ├── diarizer.py     # 화자 분리 (SpeechBrain)
│   │   ├── aligner.py      # 녹취록-화자 정렬
│   │   ├── summarizer.py   # LLM 요약 (HF Transformers)
│   │   ├── exporter.py     # 다중 포맷 내보내기
│   │   └── utils.py        # 설정 로딩, 포맷팅 유틸리티
│   ├── prompts/            # 요약 프롬프트 템플릿 (ko / en)
│   └── tests/              # pytest 테스트
├── frontend/
│   └── src/
│       ├── App.tsx         # 상태 관리 + 작업 폴링
│       ├── api.ts          # 백엔드 REST 클라이언트
│       ├── types.ts        # 공유 타입
│       └── components/     # UI 컴포넌트
└── docs/                   # 아키텍처 / UML 문서
```

## 테스트

```bash
cd backend
pytest
```
