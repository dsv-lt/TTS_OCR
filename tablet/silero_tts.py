"""Офлайн-инференс Silero TTS v5.6 поверх ONNX Runtime (48 кГц, без PyTorch)."""

from __future__ import annotations

import io
import re
import wave
from array import array
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

try:
    import numpy as np
except ImportError:  # pragma: no cover - только для сред без numpy
    np = None  # type: ignore[assignment]


SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")
DEFAULT_SILERO_SPEAKERS = ["aidar", "baya", "eugene", "kseniya", "xenia"]
_XML_ILLEGAL_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def split_sentences(text: str, max_len: int = 240) -> list[str]:
    """Разбивает длинный текст на предложения и короткие фразы для низкой задержки."""
    raw_parts = [p.strip() for p in SENTENCE_SPLIT_RE.split(text.strip()) if p.strip()]
    chunks: list[str] = []
    for part in raw_parts:
        if len(part) <= max_len:
            chunks.append(part)
            continue
        words = part.split()
        buf: list[str] = []
        buf_len = 0
        for w in words:
            while len(w) > max_len:
                if buf:
                    chunks.append(" ".join(buf))
                    buf = []
                    buf_len = 0
                chunks.append(w[:max_len])
                w = w[max_len:]
            if not w:
                continue
            add_len = len(w) + (1 if buf else 0)
            if buf and buf_len + add_len > max_len:
                chunks.append(" ".join(buf))
                buf = [w]
                buf_len = len(w)
            else:
                buf.append(w)
                buf_len += add_len
        if buf:
            chunks.append(" ".join(buf))
    return chunks


def pcm16_to_wav_bytes(pcm: Any, sample_rate: int) -> bytes:
    """Упаковывает моно PCM16 массив в WAV-байты без внешних зависимостей."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if np is not None and isinstance(pcm, np.ndarray):
            wf.writeframes(pcm.astype(np.int16).tobytes())
        elif isinstance(pcm, array):
            wf.writeframes(pcm.tobytes())
        else:
            wf.writeframes(array("h", pcm).tobytes())
    return buf.getvalue()


class SileroOnnxTTS:
    """Обёртка над silero_onnx.SileroTTS с поддержкой разбивки фраз и скорости через SSML."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        version: str = "v5_6_ru",
        speaker: str = "eugene",
        lower_memory: bool = False,
        sentence_pause_sec: float = 0.06,
        engine: Any | None = None,
    ) -> None:
        self.version = version
        self.lower_memory = lower_memory
        self.sentence_pause_sec = sentence_pause_sec
        self.sample_rate = 48000
        # Silero сам обрабатывает пунктуацию, регистр, числа и явные ударения '+'.
        self.allowed_chars: set[str] | None = None

        if engine is not None:
            self.engine = engine
        else:
            from silero_onnx import SileroTTS  # type: ignore

            self.engine = SileroTTS(
                model_dir=str(model_dir) if model_dir else None,
                version=version,
                lower_memory=lower_memory,
            )

        raw_speakers = getattr(self.engine, "speakers", None)
        self.speakers: list[str] = list(raw_speakers) if raw_speakers else list(DEFAULT_SILERO_SPEAKERS)
        if speaker in self.speakers:
            self.default_speaker = speaker
        elif self.speakers:
            self.default_speaker = self.speakers[0]
        else:
            self.default_speaker = speaker

        self.model_path: Path = Path(model_dir) if model_dir else Path(f"silero:{version}")

    def resolve_speaker(self, speaker: str | None) -> str:
        """Возвращает запрошенного диктора, либо диктора по умолчанию при неизвестном коде."""
        if speaker and speaker in self.speakers:
            return speaker
        return self.default_speaker

    @staticmethod
    def _to_pcm16(audio: Any) -> Any:
        if np is not None:
            arr = np.asarray(audio, dtype=np.float32).squeeze()
            return (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
        return array("h", (int(max(-1.0, min(1.0, float(x))) * 32767.0) for x in audio))

    def synthesize_sentence_pcm16(
        self,
        sentence: str,
        speed: float = 1.0,
        speaker: str | None = None,
    ) -> Any:
        """Синтезирует одно предложение в 48 кГц int16 PCM массив."""
        clean_sentence = _XML_ILLEGAL_CTRL_RE.sub(" ", sentence).strip()
        if not clean_sentence:
            return np.zeros(0, dtype=np.int16) if np is not None else array("h")
        active_speaker = self.resolve_speaker(speaker)
        safe_speed = max(0.4, min(2.5, float(speed)))
        if abs(safe_speed - 1.0) > 0.02:
            pct = int(round(safe_speed * 100))
            ssml_text = f'<speak><prosody rate="{pct}%">{escape(clean_sentence)}</prosody></speak>'
            audio, _ = self.engine.synthesize(ssml_text, speaker=active_speaker, ssml=True)
        else:
            audio, _ = self.engine.synthesize(clean_sentence, speaker=active_speaker, ssml=False)
        return self._to_pcm16(audio)

    def synthesize_pcm16(
        self,
        text: str,
        speed: float = 1.0,
        speaker: str | None = None,
    ) -> Any:
        """Синтезирует произвольный текст по предложениям с паузами."""
        sentences = split_sentences(text, max_len=240)
        if not sentences:
            n_empty = int(0.1 * self.sample_rate)
            return np.zeros(n_empty, dtype=np.int16) if np is not None else array("h", [0] * n_empty)

        n_pause = int(self.sentence_pause_sec * self.sample_rate)
        if np is not None:
            pause = np.zeros(n_pause, dtype=np.int16)
            parts: list[Any] = []
            for idx, sent in enumerate(sentences):
                pcm = self.synthesize_sentence_pcm16(sent, speed=speed, speaker=speaker)
                if len(pcm) == 0:
                    continue
                if idx > 0 and len(pause) > 0 and parts:
                    parts.append(pause)
                parts.append(pcm)
            if not parts:
                return np.zeros(int(0.1 * self.sample_rate), dtype=np.int16)
            return np.concatenate(parts)

        merged = array("h")
        pause_list = [0] * n_pause
        for idx, sent in enumerate(sentences):
            pcm = self.synthesize_sentence_pcm16(sent, speed=speed, speaker=speaker)
            if not pcm:
                continue
            if idx > 0 and n_pause > 0 and len(merged) > 0:
                merged.extend(pause_list)
            merged.extend(pcm)
        if not merged:
            merged.extend([0] * int(0.1 * self.sample_rate))
        return merged

    def synthesize_wav_bytes(
        self,
        text: str,
        speed: float = 1.0,
        speaker: str | None = None,
    ) -> bytes:
        """Возвращает готовый 48 кГц WAV-файл в байтах."""
        pcm = self.synthesize_pcm16(text, speed=speed, speaker=speaker)
        return pcm16_to_wav_bytes(pcm, self.sample_rate)
