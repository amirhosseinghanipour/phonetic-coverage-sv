"""Audio loading, fixed-duration cropping and codec degradation."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000


def load(path: str | Path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load mono float32 audio, requiring the expected sample rate."""
    wav, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if file_sr != sr:
        raise ValueError(f"{path}: sample rate {file_sr}, expected {sr}")
    return wav.mean(axis=1)


def crop(wav: np.ndarray, seconds: float | None, sr: int = SAMPLE_RATE,
         mode: str = "start", seed: int | None = None) -> np.ndarray:
    """Cut a segment of ``seconds`` length.

    ``seconds=None`` returns the full signal. ``mode`` is ``"start"`` (from the
    first sample), ``"center"``, or ``"random"`` (needs ``seed`` so the crop is
    reproducible). Signals shorter than the target are returned unchanged;
    callers decide whether to drop or pad them.
    """
    if seconds is None:
        return wav
    n = int(round(seconds * sr))
    if n <= 0:
        raise ValueError("seconds must be positive")
    if wav.shape[0] <= n:
        return wav
    if mode == "start":
        start = 0
    elif mode == "center":
        start = (wav.shape[0] - n) // 2
    elif mode == "random":
        if seed is None:
            raise ValueError("random crops need a seed")
        start = int(np.random.default_rng(seed).integers(0, wav.shape[0] - n + 1))
    else:
        raise ValueError(f"unknown crop mode {mode!r}")
    return wav[start:start + n]


# Each codec is an encode step (ffmpeg output options and container) followed
# by a decode back to 16 kHz mono PCM. Narrowband codecs resample to 8 kHz on
# the way in, so the decoded signal is band-limited like real telephone audio.
CODECS: dict[str, tuple[list[str], str]] = {
    "opus_6k": (["-c:a", "libopus", "-b:a", "6k", "-ar", "16000"], "ogg"),
    "opus_12k": (["-c:a", "libopus", "-b:a", "12k", "-ar", "16000"], "ogg"),
    "g711_mulaw": (["-c:a", "pcm_mulaw", "-ar", "8000"], "wav"),
    "g711_alaw": (["-c:a", "pcm_alaw", "-ar", "8000"], "wav"),
    "gsm": (["-c:a", "libgsm", "-ar", "8000"], "gsm"),
    "telephone_bp": (["-af", "highpass=f=300,lowpass=f=3400", "-ar", "8000", "-c:a", "pcm_s16le"], "wav"),
}


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def degrade(wav: np.ndarray, codec: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Pass a signal through a codec and back, returning 16 kHz float32."""
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec!r}; choose from {sorted(CODECS)}")
    if not ffmpeg_available():
        raise RuntimeError("ffmpeg not found on PATH")
    opts, ext = CODECS[codec]
    with tempfile.TemporaryDirectory() as tmp:
        src, enc, dec = Path(tmp, "in.wav"), Path(tmp, f"enc.{ext}"), Path(tmp, "out.wav")
        sf.write(src, wav, sr, subtype="PCM_16")
        base = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]
        subprocess.run(base + ["-i", str(src), "-ac", "1", *opts, str(enc)], check=True)
        subprocess.run(base + ["-i", str(enc), "-ac", "1", "-ar", str(sr),
                               "-c:a", "pcm_s16le", str(dec)], check=True)
        out, _ = sf.read(dec, dtype="float32")
    # Codecs add or drop a few samples of delay padding; match input length.
    if out.shape[0] >= wav.shape[0]:
        return out[: wav.shape[0]]
    return np.pad(out, (0, wav.shape[0] - out.shape[0]))
