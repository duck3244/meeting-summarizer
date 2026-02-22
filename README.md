# Meeting Summarizer

오디오/비디오 회의 파일을 구조화된 회의록으로 변환합니다. 음성 인식, 화자 식별, 요약을 자동으로 수행합니다.

## 파이프라인

1. **전처리** - FFmpeg으로 입력 오디오/비디오를 16kHz 모노 WAV로 변환
2. **음성 인식** - [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (large-v3-turbo) 기반 음성-텍스트 변환
3. **화자 분리** (선택) - [SpeechBrain](https://github.com/speechbrain/speechbrain) ECAPA-TDNN 임베딩 + 응집 클러스터링 기반 화자 식별
4. **정렬** - 음성 인식 결과와 화자 정보를 매칭
5. **요약** - [HuggingFace Transformers](https://huggingface.co/docs/transformers) (Qwen2.5-3B-Instruct) 기반 구조화된 요약 생성

## 요구 사항

- Python 3.10+
- CUDA 호환 GPU
- FFmpeg

## 설치

```bash
# 1. PyTorch 설치 (CUDA 12.x)
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# 2. 의존성 설치
pip install -r requirements.txt
```

## 사용법

### CLI

```bash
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

# 커스텀 설정 파일 사용
python main.py -i meeting.mp3 -c my_config.yaml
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

### 웹 UI

```bash
streamlit run app.py
```

| Transcript | Summary | Statistics |
|:---:|:---:|:---:|
| ![Transcript](docs/images/transcript.png) | ![Summary](docs/images/summary.png) | ![Statistics](docs/images/analytics.png) |

주요 기능:
- 드래그 앤 드롭 파일 업로드
- 언어 선택
- 화자 분리 ON/OFF 토글 (기본: OFF)
- 실시간 진행 상황 표시
- 화자별 색상 구분된 녹취록
- 화자 이름 편집
- 발언 시간 통계 차트
- 다양한 포맷으로 결과 다운로드

## 지원 포맷

**입력**: mp3, wav, flac, ogg, mp4, webm, m4a, avi

**출력**: TXT, DOCX, SRT (자막), JSON

## 설정

`config/config.yaml` 파일을 수정하여 설정을 변경할 수 있습니다:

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
```

## 프로젝트 구조

```
meeting-summarizer/
├── main.py                # CLI 진입점
├── app.py                 # Streamlit 웹 UI
├── config/
│   └── config.yaml        # 설정 파일
├── src/
│   ├── preprocessor.py    # 오디오 전처리 (FFmpeg)
│   ├── transcriber.py     # 음성 인식 (faster-whisper)
│   ├── diarizer.py        # 화자 분리 (SpeechBrain)
│   ├── aligner.py         # 녹취록-화자 정렬
│   ├── summarizer.py      # LLM 요약 (HuggingFace Transformers)
│   ├── exporter.py        # 다중 포맷 내보내기
│   └── utils.py           # 설정 로딩, 포맷팅 유틸리티
├── prompts/
│   ├── summarize_kr.txt   # 한국어 요약 프롬프트 템플릿
│   └── summarize_en.txt   # 영어 요약 프롬프트 템플릿
└── tests/
    ├── conftest.py
    ├── test_utils.py
    ├── test_preprocessor.py
    ├── test_transcriber.py
    ├── test_diarizer.py
    ├── test_aligner.py
    ├── test_exporter.py
    ├── test_summarizer.py
    └── test_integration.py
```
---