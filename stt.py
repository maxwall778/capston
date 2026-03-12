import os
import subprocess
import tempfile
from functools import lru_cache
from typing import Any

import librosa
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# 프로젝트 루트의 .env 파일을 자동으로 읽습니다.
# 이제 고정값을 코드가 아니라 .env 파일에 둘 수 있습니다.
load_dotenv()

try:
    import whisper
except ImportError as exc:  # pragma: no cover - runtime dependency
    whisper = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


APP_TITLE = "Whisper STT Server"

# Whisper 동작 방식에 영향을 주는 기본 설정값들입니다.
# 실제 값은 .env에서 읽고, .env가 비어 있으면 오른쪽 기본값을 사용합니다.
DEFAULT_MODEL = os.getenv("WHISPER_MODEL", "base")
DEFAULT_LANGUAGE = os.getenv("WHISPER_LANGUAGE") or None
DEFAULT_DEVICE = os.getenv("WHISPER_DEVICE") or None
DEFAULT_INITIAL_PROMPT = os.getenv("WHISPER_INITIAL_PROMPT") or None
DEFAULT_BEAM_SIZE = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
DEFAULT_BEST_OF = int(os.getenv("WHISPER_BEST_OF", "5"))
DEFAULT_TEMPERATURE = float(os.getenv("WHISPER_TEMPERATURE", "0"))
DEFAULT_CONDITION_ON_PREVIOUS_TEXT = (
    os.getenv("WHISPER_CONDITION_ON_PREVIOUS_TEXT", "true").lower() == "true"
)
DEFAULT_COMPRESSION_RATIO_THRESHOLD = float(
    os.getenv("WHISPER_COMPRESSION_RATIO_THRESHOLD", "2.4")
)
DEFAULT_LOGPROB_THRESHOLD = float(os.getenv("WHISPER_LOGPROB_THRESHOLD", "-1.0"))
DEFAULT_NO_SPEECH_THRESHOLD = float(os.getenv("WHISPER_NO_SPEECH_THRESHOLD", "0.6"))
ENABLE_LOUDNORM = os.getenv("WHISPER_ENABLE_LOUDNORM", "false").lower() == "true"

# Librosa 분석에 쓰는 기본 설정값입니다.
# 침묵을 얼마나 민감하게 잡을지 여기 값이 영향을 줍니다.
DEFAULT_ANALYSIS_TOP_DB = float(os.getenv("LIBROSA_TOP_DB", "30"))
DEFAULT_ANALYSIS_HOP_LENGTH = int(os.getenv("LIBROSA_HOP_LENGTH", "512"))
DEFAULT_MIN_SILENCE_SEC = float(os.getenv("LIBROSA_MIN_SILENCE_SEC", "0.2"))

# FastAPI 서버 객체입니다.
# 아래에서 정의하는 /, /health, /stt 라우트가 모두 이 app에 연결됩니다.
app = FastAPI(title=APP_TITLE, version="1.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SegmentResponse(BaseModel):
    # Whisper가 문장을 구간 단위로 잘라서 준 결과 형식입니다.
    id: int | None = None
    start: float
    end: float
    text: str


class AudioIntervalResponse(BaseModel):
    # Librosa가 찾은 침묵 구간의 시작/끝 시간입니다.
    start: float
    end: float


class AudioFeaturesResponse(BaseModel):
    # STT 텍스트와 별개로, 음성 자체를 분석해서 만든 부가 정보입니다.
    duration: float
    speech_rate: float
    silence_ratio: float
    speech_duration: float
    silence_duration: float
    silence_intervals: list[AudioIntervalResponse]


class TranscriptionDetailsResponse(BaseModel):
    segments: list[SegmentResponse]
    audio_features: AudioFeaturesResponse


class TranscriptionResponse(BaseModel):
    # 최종 응답 구조입니다.
    # 앱은 이 JSON 하나로 텍스트 결과와 음성 분석 결과를 같이 받을 수 있습니다.
    text: str
    language: str | None = None
    model: str
    task: str
    duration: float
    details: TranscriptionDetailsResponse | None = None


@lru_cache(maxsize=1)
def get_model() -> Any:
    # Whisper 모델은 무겁기 때문에 매 요청마다 다시 로드하지 않고 재사용합니다.
    if whisper is None:
        raise RuntimeError(
            "whisper package is not installed. Install dependencies before starting the server."
        ) from IMPORT_ERROR

    return whisper.load_model(DEFAULT_MODEL, device=DEFAULT_DEVICE)


@app.get("/")
def root() -> dict[str, str]:
    # 서버가 켜졌는지 확인하는 가장 단순한 엔드포인트입니다.
    return {"message": "Whisper STT server is running.", "model": DEFAULT_MODEL}


@app.get("/health")
def health() -> dict[str, str]:
    # 배포 환경에서 서버 생존 여부 확인할 때 보통 사용하는 엔드포인트입니다.
    return {"status": "ok"}


def preprocess_audio(source_path: str, suffix: str) -> str:
    # 업로드된 오디오를 Whisper가 읽기 쉬운 wav 형식으로 변환합니다.
    # 여기서 mono, 16kHz, pcm_s16le로 맞춰줍니다.
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as processed_file:
        processed_path = processed_file.name

    command = [
        "ffmpeg",
        "-y",
        "-i",
        source_path,
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
    ]

    # 조용한 녹음이라면 loudnorm으로 볼륨을 조금 더 일정하게 맞출 수 있습니다.
    if ENABLE_LOUDNORM:
        command.extend(["-af", "loudnorm"])
    command.append(processed_path)

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if completed.returncode != 0:
        if os.path.exists(processed_path):
            os.remove(processed_path)
        raise RuntimeError(completed.stderr.strip() or "ffmpeg preprocessing failed.")

    return processed_path


def build_transcribe_options(
    language: str | None,
    task: str,
    prompt: str | None,
    beam_size: int,
    best_of: int,
    temperature: float,
    condition_on_previous_text: bool,
    compression_ratio_threshold: float,
    logprob_threshold: float,
    no_speech_threshold: float,
) -> dict[str, Any]:
    # Whisper.transcribe()에 넘길 옵션들을 한 곳에서 조립합니다.
    # 여기 값이 실제 인식 방식에 직접 영향을 줍니다.
    options: dict[str, Any] = {
        "task": task,
        "fp16": False,
        "verbose": False,
        "temperature": temperature,
        "beam_size": beam_size,
        "best_of": best_of,
        "condition_on_previous_text": condition_on_previous_text,
        "compression_ratio_threshold": compression_ratio_threshold,
        "logprob_threshold": logprob_threshold,
        "no_speech_threshold": no_speech_threshold,
    }

    if language:
        options["language"] = language

    if prompt:
        options["initial_prompt"] = prompt

    return options


def count_words(text: str) -> int:
    # 발화속도 계산을 위해 공백 기준 어절 수를 셉니다.
    return len([token for token in text.strip().split() if token])


def samples_to_seconds(intervals: Any, sample_rate: int) -> list[tuple[float, float]]:
    # Librosa가 샘플 단위로 준 구간을 사람이 보기 쉬운 초 단위로 바꿉니다.
    converted: list[tuple[float, float]] = []
    for start, end in intervals:
        converted.append((start / sample_rate, end / sample_rate))
    return converted


def invert_intervals(
    non_silent_intervals: list[tuple[float, float]],
    total_duration: float,
    min_silence_sec: float,
) -> list[tuple[float, float]]:
    # "소리가 있는 구간"의 반대편을 계산해서 침묵 구간을 만듭니다.
    silent_intervals: list[tuple[float, float]] = []
    cursor = 0.0

    for start, end in non_silent_intervals:
        if start - cursor >= min_silence_sec:
            silent_intervals.append((cursor, start))
        cursor = end

    if total_duration - cursor >= min_silence_sec:
        silent_intervals.append((cursor, total_duration))

    return silent_intervals


def analyze_audio_features(audio_path: str, transcript_text: str) -> AudioFeaturesResponse:
    # 같은 오디오 파일을 Librosa로 다시 읽어서
    # 발화속도, 침묵 비율, 침묵 구간을 계산하는 부분입니다.
    y, sr = librosa.load(audio_path, sr=None, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sr))

    non_silent_samples = librosa.effects.split(
        y,
        top_db=DEFAULT_ANALYSIS_TOP_DB,
        hop_length=DEFAULT_ANALYSIS_HOP_LENGTH,
    )
    non_silent_intervals = samples_to_seconds(non_silent_samples, sr)
    silence_intervals = invert_intervals(
        non_silent_intervals=non_silent_intervals,
        total_duration=duration,
        min_silence_sec=DEFAULT_MIN_SILENCE_SEC,
    )

    silence_duration = sum(end - start for start, end in silence_intervals)
    speech_duration = max(duration - silence_duration, 0.0)
    silence_ratio = 0.0 if duration <= 0 else silence_duration / duration

    word_count = count_words(transcript_text)
    speech_rate = 0.0 if duration <= 0 else word_count / (duration / 60.0)

    return AudioFeaturesResponse(
        duration=duration,
        speech_rate=speech_rate,
        silence_ratio=silence_ratio,
        speech_duration=speech_duration,
        silence_duration=silence_duration,
        silence_intervals=[
            AudioIntervalResponse(start=start, end=end)
            for start, end in silence_intervals
        ],
    )


def build_segments(
    raw_segments: list[dict[str, Any]], audio_duration: float
) -> list[SegmentResponse]:
    sanitized_segments: list[SegmentResponse] = []
    for segment in raw_segments:
        start = max(0.0, min(float(segment.get("start", 0.0)), audio_duration))
        end = max(start, min(float(segment.get("end", start)), audio_duration))
        sanitized_segments.append(
            SegmentResponse(
                id=segment.get("id"),
                start=start,
                end=end,
                text=str(segment.get("text", "")).strip(),
            )
        )
    return sanitized_segments


@app.post("/stt", response_model=TranscriptionResponse, response_model_exclude_none=True)
async def transcribe_audio(
    audio: UploadFile = File(...),
    language: str | None = Query(default=DEFAULT_LANGUAGE),
    task: str = Query(default="transcribe", pattern="^(transcribe|translate)$"),
    prompt: str | None = Query(default=DEFAULT_INITIAL_PROMPT),
    beam_size: int = Query(default=DEFAULT_BEAM_SIZE, ge=1),
    best_of: int = Query(default=DEFAULT_BEST_OF, ge=1),
    temperature: float = Query(default=DEFAULT_TEMPERATURE, ge=0, le=1),
    condition_on_previous_text: bool = Query(default=DEFAULT_CONDITION_ON_PREVIOUS_TEXT),
    compression_ratio_threshold: float = Query(default=DEFAULT_COMPRESSION_RATIO_THRESHOLD),
    logprob_threshold: float = Query(default=DEFAULT_LOGPROB_THRESHOLD),
    no_speech_threshold: float = Query(default=DEFAULT_NO_SPEECH_THRESHOLD, ge=0, le=1),
    verbose: bool = Query(default=False),
) -> TranscriptionResponse:
    # 이 함수가 실제 핵심 처리 흐름입니다.
    # 1. 파일 업로드 받기
    # 2. 임시 파일 저장
    # 3. ffmpeg 전처리
    # 4. Whisper로 STT
    # 5. Librosa로 음성 분석
    # 6. 결과를 하나의 JSON으로 반환
    if not audio.filename:
        raise HTTPException(status_code=400, detail="Audio file is required.")

    # 원본 확장자를 유지해야 ffmpeg가 입력 형식을 안정적으로 인식합니다.
    suffix = os.path.splitext(audio.filename)[1] or ".tmp"
    normalized_language = language.strip() if language else None
    normalized_prompt = prompt.strip() if prompt else None

    try:
        # 업로드 파일 내용을 메모리로 읽습니다.
        contents = await audio.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        # Whisper와 ffmpeg는 파일 경로 기반 처리가 안정적이므로 임시 파일로 저장합니다.
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(contents)
            temp_path = temp_file.name

        # 전처리된 wav 파일을 만든 뒤 Whisper에 넣습니다.
        processed_path = preprocess_audio(temp_path, ".wav")
        model = get_model()
        result = model.transcribe(
            processed_path,
            **build_transcribe_options(
                language=normalized_language,
                task=task,
                prompt=normalized_prompt,
                beam_size=beam_size,
                best_of=best_of,
                temperature=temperature,
                condition_on_previous_text=condition_on_previous_text,
                compression_ratio_threshold=compression_ratio_threshold,
                logprob_threshold=logprob_threshold,
                no_speech_threshold=no_speech_threshold,
            ),
        )

        # Whisper가 만든 텍스트를 기준으로 Librosa 분석값도 계산합니다.
        transcript_text = result.get("text", "").strip()
        audio_features = analyze_audio_features(processed_path, transcript_text)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}") from exc
    finally:
        # 임시 파일은 성공/실패와 상관없이 항상 정리합니다.
        if "temp_path" in locals() and os.path.exists(temp_path):
            os.remove(temp_path)
        if "processed_path" in locals() and os.path.exists(processed_path):
            os.remove(processed_path)

    # Whisper segment 결과를 응답 모델 형태로 바꿉니다.
    duration = float(result.get("duration") or audio_features.duration)
    segments = build_segments(result.get("segments", []), duration)

    # 최종적으로 STT 결과와 Librosa 분석 결과를 함께 반환합니다.
    return TranscriptionResponse(
        text=transcript_text,
        language=result.get("language"),
        model=DEFAULT_MODEL,
        task=task,
        duration=duration,
        details=(
            TranscriptionDetailsResponse(
                segments=segments,
                audio_features=audio_features,
            )
            if verbose
            else None
        ),
    )
