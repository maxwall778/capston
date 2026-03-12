# Whisper STT Server

FastAPI + Whisper 기반 STT 서버입니다.

업로드한 오디오 파일을 받아서:
- 텍스트 전사
- 구간별 segment 정보
- Librosa 기반 오디오 분석

결과를 JSON으로 반환합니다.

## Quick Start

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn stt:app --host 127.0.0.1 --port 8000
```

확인:

```powershell
curl http://127.0.0.1:8000/health
curl -X POST "http://127.0.0.1:8000/stt?language=ko&task=transcribe" -F "audio=@파일명"
```

추가 준비:
- `ffmpeg` 설치 필요
- GPU를 쓰려면 PyTorch CUDA 환경을 별도로 맞춰야 합니다.

## 1. 설치

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 2. 환경 변수

주요 설정은 `.env`에서 읽습니다.

주요 항목:
- `WHISPER_MODEL`: `tiny`, `base`, `small`, `medium`, `large`
- `WHISPER_LANGUAGE`: 예) `ko`, `en`
- `WHISPER_DEVICE`: 예) `cpu`, `cuda`
- `WHISPER_BEAM_SIZE`
- `WHISPER_BEST_OF`
- `WHISPER_TEMPERATURE`
- `WHISPER_ENABLE_LOUDNORM`
- `LIBROSA_TOP_DB`
- `LIBROSA_HOP_LENGTH`
- `LIBROSA_MIN_SILENCE_SEC`

PowerShell 예시:

```powershell
$env:WHISPER_MODEL="base"
$env:WHISPER_LANGUAGE="ko"
```

## 3. 서버 실행

```powershell
uvicorn stt:app --host 127.0.0.1 --port 8000
```

상태 확인:

```powershell
curl http://127.0.0.1:8000/health
```

## 4. STT 요청

### `POST /stt`

쿼리 파라미터:
- `language`: 예) `ko`
- `task`: `transcribe` 또는 `translate`
- `prompt`: 선택
- `beam_size`: 선택
- `best_of`: 선택
- `temperature`: 선택
- `condition_on_previous_text`: 선택
- `compression_ratio_threshold`: 선택
- `logprob_threshold`: 선택
- `no_speech_threshold`: 선택
- `verbose`: 상세 응답 포함 여부, 기본값 `false`

업로드 필드:
- `audio`: 오디오 파일

기본 요청:

터미널에서
curl -X POST "http://127.0.0.1:8000/stt?language=ko&task=transcribe" -F "audio=@파일명"

상세 분석까지 보려면:

터미널에서
curl -X POST "http://127.0.0.1:8000/stt?language=ko&task=transcribe&verbose=true" -F "audio=@파일명"

## 5. 응답 구조

기본 응답 예시:

```json
{
  "text": "안녕하세요. 테스트 음성입니다.",
  "language": "ko",
  "model": "base",
  "task": "transcribe",
  "duration": 4.21
}
```

`verbose=true` 응답 예시:

```json
{
  "text": "안녕하세요. 테스트 음성입니다.",
  "language": "ko",
  "model": "base",
  "task": "transcribe",
  "duration": 4.21,
  "details": {
    "segments": [
      {
        "id": 0,
        "start": 0.0,
        "end": 4.21,
        "text": "안녕하세요. 테스트 음성입니다."
      }
    ],
    "audio_features": {
      "duration": 4.21,
      "speech_rate": 85.5,
      "silence_ratio": 0.12,
      "speech_duration": 3.7,
      "silence_duration": 0.51,
      "silence_intervals": [
        {
          "start": 0.0,
          "end": 0.3
        }
      ]
    }
  }
}
```

## 6. 연동 체크포인트

다른 서비스나 GPT와 연결하기 전에 아래를 먼저 확인하는 편이 좋습니다.

- 기본 응답에서는 `text`, `language`, `duration`만 써도 충분한지
- 상세 응답이 필요하면 `verbose=true`로 `details.segments`, `details.audio_features`를 읽는지
- 외부 연동 코드가 `details`가 없을 수도 있다는 점을 처리하는지
- 배포 환경에 `ffmpeg`가 설치되어 있는지
