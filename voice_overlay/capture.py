"""Capture Windows playback or microphone audio as WAV clips or live PCM."""

from __future__ import annotations

import audioop
from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from io import BytesIO
from queue import Empty, Full, Queue
from threading import Event
from time import monotonic
from typing import Literal
import wave


_OUTPUT_RATE = 16_000
STREAM_SAMPLE_RATE = 24_000
MAX_WAV_SECONDS = 30.0
_FRAME_MS = 20
_PREROLL_FRAMES = 10
_TRIGGER_FRAMES = 2
_MIN_VOICE_FRAMES = 5
_QUIET_PAUSE_FRAMES = 11
_MAX_PAUSE_FRAMES = 13
_KEEP_SILENCE_FRAMES = 4
_PREVIEW_FRAMES = 1000 // _FRAME_MS


class CaptureError(RuntimeError):
    """A device or audio setup error that can be shown to the user."""

    def __init__(self, message: str, *, recoverable: bool = False) -> None:
        super().__init__(message)
        self.recoverable = recoverable


@dataclass(frozen=True)
class AudioDevice:
    index: int
    name: str
    kind: Literal["loopback", "microphone"]
    is_default: bool = False


def _load_backend():
    try:
        import pyaudiowpatch
    except ImportError as exc:
        raise CaptureError("无法加载 PyAudioWPatch，请安装应用依赖后重试。") from exc
    return pyaudiowpatch


def list_devices() -> list[AudioDevice]:
    """List recording-capable WASAPI endpoints, including playback loopbacks."""
    backend = _load_backend()
    try:
        with backend.PyAudio() as audio:
            host = audio.get_host_api_info_by_type(backend.paWASAPI)
            default_loopback = None
            if host["defaultOutputDevice"] >= 0:
                try:
                    default_loopback = audio.get_default_wasapi_loopback()["index"]
                except (LookupError, OSError, ValueError):
                    pass

            devices = []
            for info in audio.get_device_info_generator_by_host_api(host_api_index=host["index"]):
                if info["maxInputChannels"] < 1:
                    continue
                is_loopback = info["isLoopbackDevice"]
                default = default_loopback if is_loopback else host["defaultInputDevice"]
                devices.append(AudioDevice(
                    index=info["index"],
                    name=info["name"],
                    kind="loopback" if is_loopback else "microphone",
                    is_default=info["index"] == default,
                ))
    except OSError as exc:
        raise CaptureError("无法读取 Windows 音频设备，请检查 Windows Audio 服务。", recoverable=True) from exc

    return sorted(devices, key=lambda device: (
        device.kind != "loopback", not device.is_default, device.name.casefold(),
    ))


def _to_wav(pcm: bytes) -> bytes:
    result = BytesIO()
    with wave.open(result, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(_OUTPUT_RATE)
        wav.writeframes(pcm)
    return result.getvalue()


class _PcmConverter:
    def __init__(self, rate: int, channels: int, output_rate: int = _OUTPUT_RATE):
        self._rate = rate
        self._channels = channels
        self._output_rate = output_rate
        self._frame_bytes = output_rate * _FRAME_MS // 1000 * 2
        self.reset()

    def reset(self) -> None:
        self._pending = bytearray()
        self._rate_state = None

    def frames(self, pcm: bytes) -> list[bytes]:
        if self._channels == 2:
            pcm = audioop.tomono(pcm, 2, 0.5, 0.5)
        elif self._channels > 2:
            samples = array("h", pcm)
            pcm = array("h", (
                sum(samples[offset:offset + self._channels]) // self._channels
                for offset in range(0, len(samples), self._channels)
            )).tobytes()

        if self._rate != self._output_rate:
            pcm, self._rate_state = audioop.ratecv(
                pcm, 2, 1, self._rate, self._output_rate, self._rate_state,
            )
        self._pending.extend(pcm)
        end = len(self._pending) // self._frame_bytes * self._frame_bytes
        frames = [bytes(self._pending[start:start + self._frame_bytes])
                  for start in range(0, end, self._frame_bytes)]
        del self._pending[:end]
        return frames


class _PhraseSegmenter:
    def __init__(
        self,
        threshold: int,
        max_seconds: float,
        on_stream_frame: Callable[[bytes], None] | None = None,
        on_stream_commit: Callable[[], None] | None = None,
        on_preview_chunk: Callable[[bytes], None] | None = None,
        on_preview_discard: Callable[[], None] | None = None,
    ):
        self._threshold = threshold
        self._quiet_level = max(1, threshold // 2)
        self._max_frames = round(max_seconds * 1000 / _FRAME_MS) if on_stream_frame is None else None
        self._on_stream_frame = on_stream_frame
        self._on_stream_commit = on_stream_commit
        self._on_preview_chunk = on_preview_chunk
        self._on_preview_discard = on_preview_discard
        self._preview_sent = False
        self.reset()

    def reset(self) -> None:
        self._preroll: deque[bytes] = deque(maxlen=_PREROLL_FRAMES)
        self._active: list[bytes] | None = None
        self._leading_frames = 0
        self._trigger = 0
        self._voiced = 0
        self._trailing_silence = 0
        self._quiet_frames = 0
        self._stream_started = False

    def _finish(self, *, continuous: bool = False, keep_preroll: bool = False) -> bytes | None:
        wav = None
        if self._on_stream_commit:
            if self._stream_started:
                self._on_stream_commit()
        elif self._active and self._voiced >= _MIN_VOICE_FRAMES:
            end = len(self._active) - max(0, self._trailing_silence - _KEEP_SILENCE_FRAMES)
            wav = _to_wav(b"".join(self._active[:end]))
        preroll = self._preroll if keep_preroll else ()
        self.reset()
        self._preroll.extend(preroll)
        if continuous:
            self._active = []
        return wav

    def finish(self) -> bytes | None:
        return self._finish()

    def final_delivered(self) -> None:
        self._preview_sent = False

    def discard(self) -> None:
        self.reset()
        if self._preview_sent:
            self._preview_sent = False
            if self._on_preview_discard is not None:
                self._on_preview_discard()

    def feed(self, frame: bytes) -> bytes | None:
        rms = audioop.rms(frame, 2)
        voice = rms >= self._threshold
        self._preroll.append(frame)
        if self._active is None:
            self._trigger = self._trigger + 1 if voice else 0
            if self._trigger >= _TRIGGER_FRAMES:
                self._active = list(self._preroll)
                self._leading_frames = len(self._active) - self._trigger
                self._voiced = self._trigger
            return None

        if not self._stream_started:
            self._active.append(frame)
        if voice:
            self._voiced += 1
            self._trailing_silence = 0
        else:
            self._trailing_silence += 1
        self._quiet_frames = self._quiet_frames + 1 if rms < self._quiet_level else 0

        if self._on_stream_frame:
            if self._stream_started:
                self._on_stream_frame(frame)
            elif self._voiced >= _MIN_VOICE_FRAMES:
                self._stream_started = True
                self._on_stream_frame(b"".join(self._active))
                self._active.clear()

        if self._quiet_frames >= _QUIET_PAUSE_FRAMES or self._trailing_silence >= _MAX_PAUSE_FRAMES:
            return self._finish(keep_preroll=True)
        if self._max_frames is not None and len(self._active) >= self._max_frames:
            return self._finish(continuous=voice)
        if (
            self._on_preview_chunk is not None and not self._preview_sent and voice
            and self._voiced >= _MIN_VOICE_FRAMES
            and len(self._active) - self._leading_frames >= _PREVIEW_FRAMES
        ):
            # Stop on a voiced frame so trimming silence from the final WAV keeps this exact prefix.
            self._preview_sent = True
            self._on_preview_chunk(_to_wav(b"".join(self._active)))
        return None


def capture_audio(
    device_index: int,
    on_chunk: Callable[[bytes], None] | None,
    stop_event: Event,
    *,
    threshold: int = 240,
    max_chunk_seconds: float = MAX_WAV_SECONDS,
    expected_name: str | None = None,
    expected_kind: Literal["loopback", "microphone"] | None = None,
    on_stream_frame: Callable[[bytes], None] | None = None,
    on_stream_commit: Callable[[], None] | None = None,
    on_preview_chunk: Callable[[bytes], None] | None = None,
    on_preview_discard: Callable[[], None] | None = None,
    on_ready: Callable[[], None] | None = None,
) -> None:
    """Capture pause-delimited phrases. The WAV safety cap doesn't split live streams."""
    if not 1 <= threshold <= 32_767:
        raise CaptureError("静音阈值必须在 1 到 32767 之间。")
    if not 1 <= max_chunk_seconds <= MAX_WAV_SECONDS:
        raise CaptureError("批量音频安全上限必须在 1 到 30 秒之间。")
    live = on_stream_frame is not None and on_stream_commit is not None
    if (on_stream_frame is None) != (on_stream_commit is None) or live == (on_chunk is not None):
        raise ValueError("Provide a WAV callback or both live stream callbacks.")
    if (live and on_preview_chunk is not None) or (on_preview_discard is not None and on_preview_chunk is None):
        raise ValueError("Preview callbacks require WAV capture and a preview chunk callback.")

    def consume(stream, packets, rate, channels, last_dropped):
        converter = _PcmConverter(rate, channels, STREAM_SAMPLE_RATE if live else _OUTPUT_RATE)
        segmenter = _PhraseSegmenter(
            threshold, max_chunk_seconds, on_stream_frame, on_stream_commit,
            on_preview_chunk, on_preview_discard,
        )
        try:
            _consume_packets(
                stream, packets, converter, segmenter, on_chunk, stop_event, live,
                last_dropped if on_preview_chunk is not None else None,
            )
        finally:
            segmenter.discard()

    _capture_device(device_index, stop_event, expected_name, expected_kind, on_ready, consume)


def capture_pcm(
    device_index: int,
    on_pcm: Callable[[bytes], None],
    stop_event: Event,
    *,
    expected_name: str | None = None,
    expected_kind: Literal["loopback", "microphone"] | None = None,
    on_ready: Callable[[], None] | None = None,
) -> None:
    """Send 20 ms of 16 kHz mono PCM at a time. The receiver segments speech."""
    def consume(stream, packets, rate, channels, _last_dropped):
        _consume_pcm(stream, packets, _PcmConverter(rate, channels), on_pcm, stop_event)

    _capture_device(device_index, stop_event, expected_name, expected_kind, on_ready, consume)


def _capture_device(device_index, stop_event, expected_name, expected_kind, on_ready, consume) -> None:
    if stop_event.is_set():
        return
    backend = _load_backend()

    packets: Queue[tuple[int, bool, bytes]] = Queue(maxsize=24)
    sequence = 0
    dropped_through = 0

    def receive(pcm, _frame_count, _time_info, status):
        nonlocal sequence, dropped_through
        if stop_event.is_set():
            return None, backend.paComplete
        if pcm:
            sequence += 1
            try:
                packets.put_nowait((sequence, bool(status & backend.paInputOverflow), pcm))
            except Full:
                dropped_through = sequence
        return None, backend.paContinue

    try:
        with backend.PyAudio() as audio:
            host = audio.get_host_api_info_by_type(backend.paWASAPI)
            info = audio.get_device_info_by_index(device_index)
            kind = "loopback" if info.get("isLoopbackDevice") else "microphone"
            if (
                info["hostApi"] != host["index"]
                or info["maxInputChannels"] < 1
                or (expected_name is not None and info["name"] != expected_name)
                or (expected_kind is not None and expected_kind != kind)
            ):
                raise CaptureError("选中的音频设备已变化。", recoverable=True)
            rate = round(info["defaultSampleRate"])
            channels = info["maxInputChannels"]
            stream = audio.open(
                format=backend.paInt16,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=round(rate * _FRAME_MS / 1000),
                stream_callback=receive,
                start=False,
            )
            try:
                stream.start_stream()
                if on_ready is not None and not stop_event.is_set():
                    on_ready()
                consume(stream, packets, rate, channels, lambda: dropped_through)
            finally:
                stream.close()
    except OSError as exc:
        if not stop_event.is_set():
            raise CaptureError(
                "无法打开或读取选中的音频设备，请检查设备连接、麦克风权限及独占模式。",
                recoverable=True,
            ) from exc


def _consume_pcm(stream, packets, converter, on_pcm, stop_event) -> None:
    frame_seconds = _FRAME_MS / 1000
    silence_frames = 4
    silence = bytes(_OUTPUT_RATE * _FRAME_MS // 1000 * 2)
    fill_after = monotonic() + frame_seconds * silence_frames
    last_sequence = 0
    while not stop_event.is_set():
        try:
            sequence, overflow, pcm = packets.get(timeout=max(0.0, fill_after - monotonic()))
        except Empty:
            if stop_event.is_set():
                return
            if not stream.is_active():
                raise CaptureError("音频设备停止了。", recoverable=True)
            # A loopback with no playback may withhold callbacks. Preserve the silence for server VAD.
            converter.reset()
            for _ in range(silence_frames):
                if stop_event.is_set():
                    return
                on_pcm(silence)
            silence_frames = 1
            fill_after = monotonic() + frame_seconds
            continue

        if overflow or sequence != last_sequence + 1:
            converter.reset()
        last_sequence = sequence
        silence_frames = 4
        fill_after = monotonic() + frame_seconds * silence_frames
        for frame in converter.frames(pcm):
            if stop_event.is_set():
                return
            on_pcm(frame)


def _consume_packets(stream, packets, converter, segmenter, on_chunk, stop_event, live, last_dropped) -> None:
    def publish(wav: bytes | None) -> None:
        if wav and on_chunk and not stop_event.is_set():
            on_chunk(wav)
            segmenter.final_delivered()

    last_sequence = 0
    last_packet_time = None
    dry_pause = _QUIET_PAUSE_FRAMES * _FRAME_MS / 1000
    while not stop_event.is_set():
        timeout = 0.1 if last_packet_time is None else min(0.1, max(0.0, last_packet_time + dry_pause - monotonic()))
        try:
            sequence, overflow, pcm = packets.get(timeout=timeout)
        except Empty:
            if stop_event.is_set():
                return
            if not stream.is_active():
                raise CaptureError("音频设备停止了。", recoverable=True)
            # Some playback endpoints stop delivering callbacks when there is no output.
            if last_packet_time is not None and monotonic() >= last_packet_time + dry_pause:
                # A silent endpoint may never send a later packet to expose a sequence gap.
                if last_dropped is not None and last_dropped() > last_sequence:
                    segmenter.discard()
                else:
                    publish(segmenter.finish())
                converter.reset()
                last_packet_time = None
            continue

        last_packet_time = monotonic()
        if overflow or sequence != last_sequence + 1:
            converter.reset()
            if live:
                segmenter.finish()
            else:
                segmenter.discard()
        last_sequence = sequence
        for frame in converter.frames(pcm):
            if stop_event.is_set():
                return
            publish(segmenter.feed(frame))
