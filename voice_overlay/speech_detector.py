"""Detect speech in one mono PCM frame without altering the recorded audio."""

import audioop
from collections import deque


_DETECTION_RATE = 16_000


class SpeechDetector:
    def __init__(self, threshold: int, rate: int) -> None:
        import webrtcvad

        self._new_vad = webrtcvad.Vad
        self._minimum = max(12.0, threshold * 0.25)
        self._rate = rate
        self.reset()

    def reset(self) -> None:
        # Aggressive mode limits both non-speech positives and WebRTC's own hangover.
        self._vad = self._new_vad(3)
        self._background: float | None = None
        self._levels: deque[int] = deque(maxlen=7)
        self._previous_rms = 0
        self._impact_frames = 0

    def is_speech(self, frame: bytes) -> bool:
        rms = audioop.rms(frame, 2)
        peak = audioop.max(frame, 2)
        background = self._background or 0.0
        sudden = rms > max(600, background * 2.3, self._previous_rms * 2.2)
        if sudden and (peak > max(4_500, rms * 4.1) or (peak > 16_000 and rms > 3_000)):
            # Keep impulse bursts out of VAD history without removing them from the captured audio.
            self._impact_frames = 3
        self._previous_rms = rms

        sample = frame if self._rate == _DETECTION_RATE else audioop.ratecv(frame, 2, 1, self._rate, _DETECTION_RATE, None)[0]
        if self._impact_frames:
            self._impact_frames -= 1
            self._vad.is_speech(bytes(len(sample)), _DETECTION_RATE)
            return False

        detected = self._vad.is_speech(sample, _DETECTION_RATE)
        self._levels.append(rms)
        lowest = min(self._levels)
        steady = max(self._levels) - lowest <= max(14, lowest * 0.18)
        if self._background is None:
            if len(self._levels) < 2:
                return False
            # Initial steady energy is more likely to be playback ambience than a voice onset.
            self._background = float(lowest if steady else lowest * 0.5)
        elif len(self._levels) == self._levels.maxlen and steady:
            self._background += (lowest - self._background) * 0.3
        audible = rms >= max(self._minimum, self._background * 1.22)
        if not detected or not audible:
            # Follow non-speech quickly while keeping the floor below changing voice energy.
            weight = 0.3 if rms < self._background else 0.12
            self._background += (rms - self._background) * weight
        return detected and audible
