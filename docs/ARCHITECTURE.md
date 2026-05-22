# 아키텍처 (Architecture)

회의 오디오/비디오 파일을 구조화된 회의록으로 변환하는 시스템입니다.
음성 인식(ASR), 화자 분리(Diarization), LLM 요약을 5단계 파이프라인으로 수행합니다.

## 1. 전체 구성

프로젝트는 두 개의 독립 모듈로 구성됩니다.

```
meeting-summarizer/
├── backend/      Python — ML 파이프라인 + FastAPI 서버 + CLI
└── frontend/     React + TypeScript — 단일 페이지 웹 UI
```

```
┌─────────────┐   HTTP/JSON   ┌──────────────────────────────────────┐
│  Frontend   │ ◀───────────▶ │              Backend                 │
│ (React/Vite)│   /api/*      │  ┌────────────┐   ┌────────────────┐ │
└─────────────┘               │  │ FastAPI    │   │ ML Pipeline    │ │
                              │  │ (api/)     │──▶│ (src/)         │ │
                              │  └────────────┘   └────────────────┘ │
                              │         │                │           │
                              │   JobStore (queue)   CUDA GPU 모델    │
                              └──────────────────────────────────────┘
```

진입점은 두 가지입니다.

| 진입점 | 파일 | 용도 |
|--------|------|------|
| CLI | `backend/main.py` | 단발성 배치 처리, 파이프라인을 직접 호출 |
| Web API | `backend/api/main.py` | 비동기 작업 큐 기반 서비스, 프론트엔드가 사용 |
| (레거시) Streamlit UI | `backend/app.py` | 초기 프로토타입 UI — React 프론트엔드로 대체됨 |

## 2. 처리 파이프라인 (5단계)

모든 진입점은 동일한 `src/*` 모듈을 거치는 5단계 파이프라인을 공유합니다.

```
입력 파일
   │
   ▼
[1] Preprocess    AudioPreprocessor   FFmpeg → 16kHz 모노 WAV 변환
   │
   ▼
[2] Transcribe    Transcriber         faster-whisper(large-v3-turbo) ASR
   │                                  → segment(start/end/text/words) 리스트
   ▼
[3] Diarize       Diarizer            SpeechBrain ECAPA-TDNN 임베딩
   │ (선택)                            + Agglomerative Clustering
   │                                  → segment(start/end/speaker) 리스트
   ▼
[4] Align         Aligner             ASR segment ↔ 화자 segment를
   │                                  시간 겹침 최대 기준으로 매칭
   ▼
[5] Summarize     Summarizer          Qwen2.5-3B-Instruct(4-bit)
   │ (선택)                            구조화된 회의록 생성 (Map-Reduce)
   ▼
   Export         Exporter            TXT / DOCX / SRT / JSON 출력
```

### 단계별 세부

| 단계 | 모듈 | 입력 → 출력 | 핵심 라이브러리 |
|------|------|-------------|-----------------|
| 1. 전처리 | `preprocessor.py` | 미디어 파일 → 16kHz 모노 WAV | FFmpeg (subprocess) |
| 2. 음성 인식 | `transcriber.py` | WAV → ASR segment 리스트 | faster-whisper |
| 3. 화자 분리 | `diarizer.py` | WAV → 화자 segment 리스트 | SpeechBrain, scikit-learn |
| 4. 정렬 | `aligner.py` | ASR + 화자 segment → 정렬 segment | (순수 Python) |
| 5. 요약 | `summarizer.py` | 녹취록 텍스트 → 요약 텍스트 | HF Transformers, bitsandbytes |
| 출력 | `exporter.py` | 정렬 segment + 요약 → 파일 | python-docx, json |

- **3·5단계는 선택**입니다. 화자 분리를 끄면 모든 발화가 `SPEAKER_00`으로 처리되고, 요약을 끄면 녹취록만 생성됩니다.
- **4단계 정렬**: 각 ASR segment에 대해 시간상 가장 많이 겹치는 화자를 선택하고(`_find_best_speaker`), 같은 화자의 연속 segment를 병합합니다(`_merge_consecutive`).
- **5단계 요약**: 녹취록이 `max_context × 2`를 초과하면 Map-Reduce 전략으로 분할 요약 후 통합합니다. 프롬프트는 `prompts/summarize_{ko,en}.txt` 템플릿을 사용합니다.

## 3. Web API 계층 (`backend/api/`)

웹 서비스는 단일 사용자 MVP로, 메모리 기반 작업 큐를 사용합니다.

```
api/main.py        FastAPI 라우트 — 업로드/조회/다운로드/삭제
api/jobs.py        JobStore — 인메모리 작업 레지스트리 + 단일 워커 스레드
api/pipeline.py    run_pipeline() — src/* 파이프라인 래퍼
```

### 작업 수명 주기

```
POST /api/jobs ──▶ Job 생성(QUEUED) ──▶ queue.Queue
                                            │
                          단일 워커 스레드가 순차 처리
                                            │
                          PROCESSING ──▶ run_pipeline()
                                            │
                          ┌─────────────────┴─────────────────┐
                          ▼                                   ▼
                     COMPLETED                             FAILED
              (aligned/summary/exports)              (error 메시지 저장)

클라이언트는 GET /api/jobs/{id} 를 1.5초 간격으로 폴링
```

### 핵심 설계 결정

- **단일 워커 직렬 처리** (`jobs.py`): ASR·화자분리·LLM 모델이 모두 8GB GPU 하나를 사용하므로, 두 작업이 동시에 실행되면 OOM이 발생합니다. 워커 스레드를 하나만 두어 직렬 처리를 보장합니다.
- **인메모리 작업 저장** (`JobStore`): 작업은 프로세스 메모리의 dict에 저장되며 재시작 시 소실됩니다. 단일 사용자 MVP 범위에서 허용된 트레이드오프입니다.
- **작업별 출력 격리** (`pipeline.py`): 출력은 `output/{job_id}/`로 분리되어 동시/반복 작업이 서로 덮어쓰지 않습니다.
- **GPU 메모리 정리**: 각 모델 단계는 `finally` 블록에서 VRAM을 해제(`release()` / `unload_model()`)하여, 파이프라인 중간 예외가 다음 작업으로 메모리를 누수시키지 않게 합니다.
- **임시 파일 정리**: 업로드 원본과 FFmpeg 변환 WAV는 `finally`에서 삭제됩니다.
- **스트리밍 업로드**: 업로드 파일은 1MiB 청크로 디스크에 기록되며 누적 크기를 검사(`MAX_UPLOAD_BYTES`)하여 대용량 파일을 메모리에 통째로 버퍼링하지 않습니다.

### API 엔드포인트

| 메서드 | 경로 | 설명 |
|--------|------|------|
| `GET` | `/api/health` | 헬스 체크 |
| `POST` | `/api/jobs` | 파일 업로드 + 작업 생성 (201) |
| `GET` | `/api/jobs` | 전체 작업 목록 (최신순) |
| `GET` | `/api/jobs/{id}` | 작업 상태/진행률 조회 |
| `GET` | `/api/jobs/{id}/result` | 완료 작업의 녹취록/요약/통계 |
| `GET` | `/api/jobs/{id}/download/{fmt}` | 결과 파일 다운로드 (txt/docx/srt/json) |
| `DELETE` | `/api/jobs/{id}` | 작업 및 출력 파일 삭제 (204) |

## 4. 프론트엔드 계층 (`frontend/`)

React 19 + TypeScript + Vite + Tailwind CSS 기반 단일 페이지 앱입니다.

```
src/
├── App.tsx              상태 관리 + 작업 폴링 루프
├── api.ts               백엔드 REST 클라이언트
├── types.ts             공유 타입 (JobState, JobResult, Segment ...)
└── components/
    ├── UploadForm.tsx   파일 업로드 + 옵션(언어/화자분리/요약) 폼
    ├── JobProgress.tsx  단계별 진행률 표시
    ├── ResultTabs.tsx   녹취록/요약/통계 탭
    └── SpeakerStats.tsx 화자별 발언 시간 차트 (recharts)
```

- `App.tsx`가 단일 작업 상태를 보유하고, 작업이 `queued`/`processing`인 동안 1.5초마다 `getJob()`을 폴링합니다.
- 완료되면 `getResult()`로 결과를 가져와 `ResultTabs`에 렌더링합니다.
- 개발 시 Vite dev server(`localhost:5173`)가 `/api` 요청을 백엔드(`localhost:8000`)로 프록시합니다. 백엔드도 CORS로 해당 오리진을 허용합니다.

## 5. 설정

런타임 동작은 `backend/config/config.yaml`로 제어합니다.

| 섹션 | 주요 항목 |
|------|-----------|
| `asr` | 모델 크기, device, compute_type, 언어, beam_size, VAD |
| `diarization` | SpeechBrain 모델, 화자 수, 윈도우/스텝 크기 |
| `llm` | 모델, temperature, max_context, 청크 분할 길이 |
| `preprocessing` | 샘플레이트, 채널 수, 지원 포맷 |
| `export` | 출력 포맷, 출력 디렉터리 |
| `ui` | 제목, 최대 업로드 크기(MB) |

HuggingFace 토큰 등 비밀값은 `backend/.env`(`HUGGINGFACE_TOKEN`)로 분리됩니다.

## 6. 기술 스택

| 영역 | 기술 |
|------|------|
| 언어 | Python 3.10+, TypeScript |
| ML / 추론 | PyTorch (CUDA), faster-whisper, SpeechBrain, HF Transformers, bitsandbytes |
| 백엔드 | FastAPI, Uvicorn, aiofiles |
| 프론트엔드 | React 19, Vite 6, Tailwind CSS 4, recharts |
| 외부 도구 | FFmpeg / ffprobe |
| 테스트 | pytest (`backend/tests/`) |

## 7. 데이터 모델

파이프라인 단계 간 전달되는 핵심 자료구조입니다.

| 자료구조 | 형태 | 생성 단계 |
|----------|------|-----------|
| ASR segment | `{start, end, text, words[]}` | Transcribe |
| 화자 segment | `{start, end, speaker}` | Diarize |
| 정렬 segment | `{start, end, speaker, text}` | Align |
| 화자 통계 | `{speaker, duration, turns}` | API (`_speaker_stats`) |
| 출력 파일 | `{fmt: path}` dict | Export |

## 8. 알려진 제약

- 단일 사용자·단일 GPU 가정 — 동시 사용자 확장 시 작업 큐와 모델 로딩 전략 재설계 필요.
- 작업 상태는 휘발성(인메모리) — 서버 재시작 시 진행 중·완료 작업 모두 소실.
- `README.md`의 프로젝트 구조/실행법은 `backend/`·`frontend/` 분리 이전 기준으로 일부 구식입니다(예: `streamlit run app.py`).
