# UML 다이어그램

Meeting Summarizer의 구조와 동작을 UML로 정리합니다.
다이어그램은 Mermaid 문법으로 작성되어 있어 GitHub 등에서 바로 렌더링됩니다.

## 1. 컴포넌트 다이어그램

시스템의 주요 모듈과 의존 관계입니다.

```mermaid
flowchart TB
    subgraph Frontend["Frontend (React + Vite)"]
        App[App.tsx]
        ApiClient[api.ts]
        Components[UploadForm / JobProgress<br/>ResultTabs / SpeakerStats]
        App --> Components
        App --> ApiClient
    end

    subgraph Backend["Backend (Python)"]
        subgraph ApiLayer["API 계층 (api/)"]
            FastAPI[main.py — FastAPI 라우트]
            JobStore[jobs.py — JobStore + Worker]
            PipelineWrap[pipeline.py — run_pipeline]
        end
        subgraph CoreLayer["파이프라인 계층 (src/)"]
            Pre[AudioPreprocessor]
            Trans[Transcriber]
            Diar[Diarizer]
            Align[Aligner]
            Summ[Summarizer]
            Exp[Exporter]
            Utils[utils]
        end
        CLI[main.py — CLI]
    end

    ApiClient -- "HTTP /api/*" --> FastAPI
    FastAPI --> JobStore
    JobStore --> PipelineWrap
    PipelineWrap --> CoreLayer
    CLI --> CoreLayer

    Trans -. faster-whisper .-> GPU[(CUDA GPU)]
    Diar -. SpeechBrain .-> GPU
    Summ -. Transformers .-> GPU
    Pre -. subprocess .-> FFmpeg[(FFmpeg)]
```

## 2. 클래스 다이어그램 — 파이프라인 계층 (`src/`)

```mermaid
classDiagram
    class AudioPreprocessor {
        +SUPPORTED_FORMATS: set
        +sample_rate: int
        +channels: int
        +process(input_path) str
        +get_audio_info(audio_path) dict
    }

    class Transcriber {
        +model: WhisperModel
        +language: str
        +beam_size: int
        +transcribe(audio_path, language) list~dict~
        +release()
    }

    class Diarizer {
        +encoder: EncoderClassifier
        +num_speakers: int
        +window_duration: float
        +step_duration: float
        +diarize(audio_path, num_speakers) list~dict~
        -_extract_embeddings(waveform, sr) tuple
        -_merge_adjacent_segments(segments) list
        -_merge_short_segments(segments) list
        +release()
    }

    class Aligner {
        +align(transcription, diarization) list~dict~
        +format_transcript(aligned, speaker_names) str
        -_find_best_speaker(start, end, diar) str
        -_merge_consecutive(aligned) list
    }

    class Summarizer {
        +model: str
        +temperature: float
        +max_context: int
        +summarize(transcript, language) str
        -_summarize_long(transcript, language) str
        -_load_model()
        -_call_transformers(prompt) str
        +unload_model()
    }

    class Exporter {
        +output_dir: Path
        +export_txt(transcript, summary, filename) str
        +export_docx(transcript, summary, filename) str
        +export_srt(aligned, names, filename) str
        +export_json(aligned, summary, names, filename) str
        +export_all(...) dict~str,str~
    }

    AudioPreprocessor ..> Transcriber : 16kHz WAV 제공
    Transcriber ..> Aligner : ASR segment
    Diarizer ..> Aligner : 화자 segment
    Aligner ..> Summarizer : 녹취록 텍스트
    Aligner ..> Exporter : 정렬 segment
    Summarizer ..> Exporter : 요약 텍스트
```

## 3. 클래스 다이어그램 — API 계층 (`api/`)

```mermaid
classDiagram
    class JobStatus {
        <<enumeration>>
        QUEUED
        PROCESSING
        COMPLETED
        FAILED
    }

    class Job {
        +id: str
        +filename: str
        +audio_path: str
        +language: str
        +num_speakers: int
        +enable_diarization: bool
        +enable_summary: bool
        +status: JobStatus
        +progress: float
        +step: str
        +error: str
        +aligned: list
        +summary: str
        +exports: dict
        +public_status() dict
        +public_result() dict
    }

    class JobStore {
        -_jobs: dict~str,Job~
        -_lock: Lock
        -_queue: Queue
        -_worker: Thread
        +submit(job)
        +get(job_id) Job
        +list() list~Job~
        +delete(job_id) bool
        -_worker_loop()
        -_process(job)
    }

    class FastAPIApp {
        +create_job(file, options) dict
        +list_jobs() list
        +get_job(job_id) dict
        +get_result(job_id) dict
        +download(job_id, fmt) FileResponse
        +delete_job(job_id) Response
    }

    JobStore "1" o-- "*" Job : 보관
    Job --> JobStatus : status
    FastAPIApp --> JobStore : 사용
    JobStore ..> run_pipeline : 워커가 호출
```

## 4. 시퀀스 다이어그램 — 웹 작업 처리 흐름

```mermaid
sequenceDiagram
    actor User as 사용자
    participant FE as Frontend (App.tsx)
    participant API as FastAPI (api/main.py)
    participant Store as JobStore
    participant Worker as Worker Thread
    participant Pipe as run_pipeline

    User->>FE: 파일 업로드 + 옵션 선택
    FE->>API: POST /api/jobs (multipart)
    API->>API: 포맷 검증 / 청크 스트리밍 저장
    API->>Store: submit(Job, status=QUEUED)
    Store-->>API: job_id
    API-->>FE: 201 {id, status}

    Worker->>Store: queue.get() → Job
    Worker->>Pipe: run_pipeline(...)
    Note over Pipe: 5단계 처리<br/>progress_cb로 진행률 갱신

    loop 1.5초 간격 폴링
        FE->>API: GET /api/jobs/{id}
        API->>Store: get(id)
        Store-->>API: status / progress / step
        API-->>FE: 작업 상태
    end

    Pipe-->>Worker: {aligned, summary, exports}
    Worker->>Store: status=COMPLETED

    FE->>API: GET /api/jobs/{id}/result
    API-->>FE: {transcript, summary, stats, formats}
    FE-->>User: 녹취록 / 요약 / 통계 표시

    opt 결과 다운로드
        User->>FE: 포맷 선택
        FE->>API: GET /api/jobs/{id}/download/{fmt}
        API-->>FE: 파일 (FileResponse)
    end
```

## 5. 시퀀스 다이어그램 — 5단계 파이프라인 내부

```mermaid
sequenceDiagram
    participant Pipe as run_pipeline
    participant Pre as AudioPreprocessor
    participant Trans as Transcriber
    participant Diar as Diarizer
    participant Align as Aligner
    participant Summ as Summarizer
    participant Exp as Exporter

    Pipe->>Pre: process(audio_path)
    Pre-->>Pipe: 16kHz 모노 WAV

    Pipe->>Trans: transcribe(wav, language)
    Trans-->>Pipe: ASR segment 리스트
    Pipe->>Trans: release() — VRAM 해제

    alt 화자 분리 활성화
        Pipe->>Diar: diarize(wav, num_speakers)
        Diar-->>Pipe: 화자 segment 리스트
        Pipe->>Diar: release() — VRAM 해제
    else 비활성화
        Pipe->>Pipe: 모든 발화를 SPEAKER_00 처리
    end

    Pipe->>Align: align(asr, diarization)
    Align-->>Pipe: 정렬 segment
    Pipe->>Align: format_transcript()
    Align-->>Pipe: 녹취록 텍스트

    opt 요약 활성화
        Pipe->>Summ: summarize(transcript, language)
        Note over Summ: 길이 초과 시 Map-Reduce 분할
        Summ-->>Pipe: 구조화된 요약
        Pipe->>Summ: unload_model() — VRAM 해제
    end

    Pipe->>Exp: export_all(transcript, aligned, summary)
    Exp-->>Pipe: {fmt: path} dict
    Note over Pipe: finally — 임시 파일 정리
```

## 6. 상태 다이어그램 — 작업 수명 주기

```mermaid
stateDiagram-v2
    [*] --> QUEUED : POST /api/jobs
    QUEUED --> PROCESSING : 워커가 큐에서 가져감
    PROCESSING --> COMPLETED : 파이프라인 성공
    PROCESSING --> FAILED : 예외 발생
    COMPLETED --> [*] : DELETE /api/jobs/{id}
    FAILED --> [*] : DELETE /api/jobs/{id}
    QUEUED --> [*] : 실행 전 삭제

    note right of PROCESSING
        progress_cb가 단계별 진행률 갱신
        preprocess → transcribe → diarize
        → align → summarize → export
    end note
```

## 7. 활동 다이어그램 — 옵션에 따른 처리 분기

```mermaid
flowchart TD
    Start([파일 입력]) --> Validate{지원 포맷?}
    Validate -- 아니오 --> Reject[400 오류 반환]
    Validate -- 예 --> Preprocess[전처리: 16kHz WAV 변환]
    Preprocess --> Transcribe[음성 인식 ASR]
    Transcribe --> DiarCheck{화자 분리 활성화?}
    DiarCheck -- 예 --> Diarize[SpeechBrain 화자 분리]
    DiarCheck -- 아니오 --> SingleSpeaker[단일 화자 SPEAKER_00 할당]
    Diarize --> Alignment
    SingleSpeaker --> Alignment[정렬: ASR ↔ 화자 매칭]
    Alignment --> SummCheck{요약 활성화?}
    SummCheck -- 예 --> LenCheck{녹취록 길이<br/>max_context×2 초과?}
    LenCheck -- 예 --> MapReduce[Map-Reduce 분할 요약]
    LenCheck -- 아니오 --> DirectSumm[단일 프롬프트 요약]
    SummCheck -- 아니오 --> Export
    MapReduce --> Export
    DirectSumm --> Export[내보내기: TXT/DOCX/SRT/JSON]
    Export --> End([완료])
    Reject --> End
```
