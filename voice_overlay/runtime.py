from dataclasses import dataclass, field
import queue
import threading
import time

from PySide6.QtCore import QObject, Signal

from .capture import AudioDevice, CaptureError, capture_audio, capture_pcm, list_devices
from .providers import ApiSettings, ProviderError, TranslationResult, VoiceTranslator
from .realtime import RealtimeTranscriber


_PERMANENT_HTTP_ERRORS = {301, 302, 303, 307, 308, 400, 401, 402, 403, 404, 413, 415, 422}


def _keep_latest(target: queue.Queue, item):
    try:
        target.put_nowait(item)
        return None
    except queue.Full:
        try:
            dropped = target.get_nowait()
        except queue.Empty:
            dropped = None
        target.put_nowait(item)
        return dropped


class SessionSignals(QObject):
    status = Signal(int, str)
    device_state = Signal(int, str)
    source = Signal(int, str, str, bool)
    discard_source = Signal(int, str)
    result = Signal(int, str, str, str)
    stopped = Signal(int, str)


@dataclass(frozen=True)
class InterpreterSettings:
    api_key: str = field(repr=False)
    source_language: str
    target_language: str


class TranslationSession:
    MAX_AUDIO_AGE = 18.0
    DRAFT_TIMEOUT = 3.0
    AUDIO_RETRY_INITIAL = 0.5
    AUDIO_RETRY_MAX = 4.0

    def __init__(
        self,
        generation: int,
        device: AudioDevice,
        translator: VoiceTranslator | None,
        threshold: int,
        chunk_seconds: float,
        signals: SessionSignals,
        realtime: ApiSettings | None = None,
        *,
        deepseek_two_pass: bool = False,
        interpretation: InterpreterSettings | None = None,
    ) -> None:
        if interpretation is not None and (translator is not None or realtime is not None or deepseek_two_pass):
            raise ProviderError("豆包同声传译使用独立的语音与翻译服务。")
        if interpretation is None and translator is None:
            raise ProviderError("请配置语音和翻译服务。")
        if deepseek_two_pass and (realtime is not None or translator.asr_format != "deepseek"):
            raise ProviderError("双遍识别需要 DeepSeek 语音识别接口。")
        self.generation = generation
        self.device = device
        self.translator = translator
        self.threshold = threshold
        self.chunk_seconds = chunk_seconds
        self.signals = signals
        self._stopping = threading.Event()
        self._pending: queue.Queue[tuple[float, str, bytes | str]] = queue.Queue(maxsize=4 if realtime else 2)
        self._error = ""
        self._sequence = 0
        self._two_pass = deepseek_two_pass
        self._confirmed: queue.Queue[tuple[float, str, str]] = queue.Queue(maxsize=4)
        self._draft_queue: queue.Queue[tuple[float, str, bytes]] = queue.Queue(maxsize=1)
        self._draft_lock = threading.Lock()
        self._drafts: dict[str, bool] = {}
        self._capture_draft_key: str | None = None
        self._latest_draft_key: str | None = None
        self._connected = threading.Event()
        self._capture_finished = threading.Event()
        self._capture_reconnecting = threading.Event()
        self._capture_warning = ""
        self._realtime = None
        self._interpreter = None
        if realtime is not None:
            self._realtime = RealtimeTranscriber(
                realtime, self._realtime_source, self._realtime_complete, self._stream_status,
                source_language=translator.source_language,
            )
        if interpretation is not None:
            from .volc_interpreter import VolcInterpreter

            self._interpreter = VolcInterpreter(
                interpretation.api_key, interpretation.source_language, interpretation.target_language,
                on_source=self._interpret_source, on_result=self._interpret_result,
                on_status=self._stream_status, on_discard=self._interpret_discard,
            )

    def start(self) -> None:
        if self._interpreter is None:
            threading.Thread(target=self._translate, name="caption-translation", daemon=True).start()
        if self._two_pass:
            threading.Thread(target=self._recognize_drafts, name="caption-draft", daemon=True).start()
            threading.Thread(target=self._recognize_final_audio, name="caption-final-asr", daemon=True).start()
        threading.Thread(target=self._capture, name="caption-capture", daemon=True).start()
        if self._realtime is not None or self._interpreter is not None:
            threading.Thread(target=self._recognize, name="caption-realtime", daemon=True).start()

    def stop(self) -> None:
        self._stopping.set()

    def _new_audio_key(self) -> str:
        self._sequence += 1
        return str(self._sequence)

    def _enqueue_audio(self, wav: bytes) -> None:
        key = self._capture_draft_key or self._new_audio_key()
        self._capture_draft_key = None
        self._enqueue(key, wav)

    def _enqueue_draft(self, wav: bytes) -> None:
        # Capture emits preview and final callbacks in order on the same worker.
        if self._stopping.is_set() or self._capture_draft_key is not None:
            return
        key = self._new_audio_key()
        self._capture_draft_key = key
        with self._draft_lock:
            self._latest_draft_key = key
            self._drafts[key] = False
            _keep_latest(self._draft_queue, (time.monotonic(), key, wav))

    def _discard_capture_draft(self) -> None:
        key = self._capture_draft_key
        if key is not None:
            self._capture_draft_key = None
            self._retire_draft(key, discard=True)

    def _retire_draft(self, key: str, *, discard: bool = False) -> None:
        if not self._two_pass:
            return
        with self._draft_lock:
            shown = self._drafts.pop(key, False)
            if discard and shown and not self._stopping.is_set():
                self.signals.discard_source.emit(self.generation, key)

    def _draft_is_current(self, key: str, deadline: float) -> bool:
        return (
            not self._stopping.is_set() and time.monotonic() < deadline
            and key == self._latest_draft_key and key in self._drafts
        )

    def _draft_cancelled(self, key: str, deadline: float) -> bool:
        with self._draft_lock:
            return not self._draft_is_current(key, deadline)

    def _recognize_drafts(self) -> None:
        rate_limited_until = 0.0
        while not self._stopping.is_set():
            try:
                received, key, wav = self._draft_queue.get(timeout=0.15)
            except queue.Empty:
                continue
            deadline = received + self.DRAFT_TIMEOUT
            now = time.monotonic()
            if now < rate_limited_until or self._draft_cancelled(key, deadline):
                continue
            try:
                source = self.translator.transcribe_audio(
                    wav, timeout=deadline - now, cancelled=lambda: self._draft_cancelled(key, deadline),
                )
            except ProviderError as error:
                if error.status == 429:
                    rate_limited_until = time.monotonic() + 4.0
                continue
            with self._draft_lock:
                if source and self._draft_is_current(key, deadline):
                    self._drafts[key] = True
                    self.signals.source.emit(self.generation, key, source, False)

    def _enqueue(self, key: str, payload: bytes | str) -> None:
        if self._stopping.is_set():
            return
        dropped = _keep_latest(self._pending, (time.monotonic(), key, payload))
        if dropped is not None:
            self._retire_draft(dropped[1], discard=True)

    def _capture(self) -> None:
        try:
            device = self.device
            while device is not None and not self._stopping.is_set():
                if self._realtime is not None or self._interpreter is not None:
                    while not self._connected.wait(0.1):
                        if self._stopping.is_set():
                            return
                try:
                    self._capture_on(device)
                    return
                except CaptureError as error:
                    if not error.recoverable:
                        raise
                    if self._stopping.is_set():
                        return
                    self._audio_capture_lost()
                    device = self._wait_for_device()
        except CaptureError as error:
            if not self._stopping.is_set():
                self._error = str(error)
        except Exception:
            if not self._stopping.is_set():
                self._error = "读取音频时发生错误。请刷新设备后重试。"
        finally:
            self.stop()
            if self._interpreter is not None:
                self._capture_finished.set()
            else:
                self.signals.stopped.emit(self.generation, self._error)

    def _capture_on(self, device: AudioDevice) -> None:
        options = {
            "expected_name": device.name,
            "expected_kind": device.kind,
            "on_ready": self._audio_capture_ready,
        }
        if self._interpreter is not None:
            capture_pcm(device.index, self._interpreter.feed, self._stopping, **options)
            return
        on_chunk = self._enqueue_audio
        if self._realtime is not None:
            on_chunk = None
            options.update(on_stream_frame=self._realtime.feed, on_stream_commit=self._realtime.commit)
        elif self._two_pass:
            options.update(on_preview_chunk=self._enqueue_draft, on_preview_discard=self._discard_capture_draft)
        capture_audio(
            device.index, on_chunk, self._stopping,
            threshold=self.threshold, max_chunk_seconds=self.chunk_seconds, **options,
        )

    def _audio_capture_lost(self) -> None:
        self._discard_capture_draft()
        if not self._capture_reconnecting.is_set():
            self._capture_reconnecting.set()
            self.signals.device_state.emit(self.generation, "reconnecting")
            if self._interpreter is not None:
                self._connected.clear()
                self._interpreter.disconnect_audio()
            elif self._realtime is not None:
                self._realtime.commit()
        self._set_capture_warning("音频设备暂时不可用，正在尝试重连原设备。")

    def _audio_capture_ready(self) -> None:
        self.signals.device_state.emit(self.generation, "connected")
        if self._capture_reconnecting.is_set():
            self._capture_warning = ""
            self._capture_reconnecting.clear()
            self._report_status("")

    def _set_capture_warning(self, message: str) -> None:
        if message != self._capture_warning and not self._stopping.is_set():
            self._capture_warning = message
            self.signals.status.emit(self.generation, message)

    def _wait_for_device(self) -> AudioDevice | None:
        delay = self.AUDIO_RETRY_INITIAL
        while not self._stopping.wait(delay):
            try:
                matches = [
                    device for device in list_devices()
                    if device.name == self.device.name and device.kind == self.device.kind
                ]
            except CaptureError as error:
                if not error.recoverable:
                    raise
                matches = []
            if len(matches) == 1:
                return matches[0]
            if matches:
                self._set_capture_warning("找到多个同名音频设备，无法自动确认原设备。可停止后重新选择。")
            else:
                self._set_capture_warning("正在等待原音频设备重新连接。")
            delay = min(delay * 2, self.AUDIO_RETRY_MAX)
        return None

    def _recognize(self) -> None:
        worker = self._interpreter if self._interpreter is not None else self._realtime
        try:
            worker.run(self._stopping)
        except ProviderError as error:
            self._fail(str(error))
        except Exception:
            self._fail(
                "豆包同声传译连接发生错误，请检查 API Key 和网络后重试。"
                if self._interpreter is not None
                else "实时识别连接发生错误，可关闭 OpenAI Realtime 后重试。"
            )
        finally:
            if self._interpreter is not None:
                # VolcInterpreter returns after sending FinishSession and draining final subtitles.
                self.stop()
                self._capture_finished.wait(2.0)
                self.signals.stopped.emit(self.generation, self._error)

    def _interpret_source(self, key: str, original: str, final: bool) -> None:
        self.signals.source.emit(self.generation, key, original, final)

    def _interpret_result(self, key: str, original: str, translated: str) -> None:
        self.signals.result.emit(self.generation, key, original, translated)

    def _interpret_discard(self, key: str) -> None:
        self.signals.discard_source.emit(self.generation, key)

    def _realtime_source(self, key: str, original: str) -> None:
        if not self._stopping.is_set():
            self.signals.source.emit(self.generation, key, original, False)

    def _realtime_complete(self, key: str, original: str) -> None:
        if not self._stopping.is_set():
            self.signals.source.emit(self.generation, key, original, True)
            self._enqueue(key, original)

    def _stream_status(self, error: str) -> None:
        if not error:
            self._connected.set()
        self._report_status(error)

    def _report_status(self, error: str) -> None:
        if not self._stopping.is_set() and not self._capture_reconnecting.is_set():
            self.signals.status.emit(self.generation, error)

    def _handle_provider_error(self, error: ProviderError) -> bool:
        if self._stopping.is_set():
            return False
        if error.status in _PERMANENT_HTTP_ERRORS:
            self._fail(str(error))
            return False
        self._report_status(str(error))
        return not self._stopping.wait(4 if error.status == 429 else 2)

    def _fail(self, message: str) -> None:
        if not self._stopping.is_set():
            self._error = message
            self.stop()

    def _audio_expired(self, received: float) -> bool:
        return time.monotonic() - received > self.MAX_AUDIO_AGE

    def _recognize_final_audio(self) -> None:
        while not self._stopping.is_set():
            try:
                received, key, wav = self._pending.get(timeout=0.15)
            except queue.Empty:
                continue
            if self._stopping.is_set() or self._audio_expired(received):
                self._retire_draft(key, discard=True)
                continue
            assert isinstance(wav, bytes)
            try:
                source = self.translator.transcribe_audio(wav, cancelled=self._stopping.is_set)
            except ProviderError as error:
                self._retire_draft(key, discard=True)
                if not self._handle_provider_error(error):
                    break
            except Exception:
                self._retire_draft(key, discard=True)
                self._fail("语音识别服务返回了无法处理的结果。请检查 API 配置后重试。")
                break
            else:
                if source and self._publish_source(received, key, source, True):
                    _keep_latest(self._confirmed, (received, key, source))
                else:
                    self._retire_draft(key, discard=True)

    def _translate(self) -> None:
        pending = self._confirmed if self._two_pass else self._pending
        while not self._stopping.is_set():
            try:
                received, key, payload = pending.get(timeout=0.15)
            except queue.Empty:
                continue
            if self._stopping.is_set() or self._audio_expired(received):
                continue

            try:
                if isinstance(payload, str):
                    translated = TranslationResult(payload, self.translator.translate_text(payload))
                else:
                    translated = self.translator.translate(
                        payload, cancelled=self._stopping.is_set,
                        on_source=lambda text: self._publish_source(received, key, text, False),
                        on_source_final=lambda text: self._publish_source(received, key, text, True),
                    )
            except ProviderError as error:
                if not self._handle_provider_error(error):
                    break
                continue
            except Exception:
                self._fail("翻译服务返回了无法处理的结果。请检查 API 配置后重试。")
                break

            if self._stopping.is_set():
                break
            self._report_status("")
            if translated.translated and not self._audio_expired(received):
                self.signals.result.emit(self.generation, key, translated.source, translated.translated)

    def _publish_source(self, received: float, key: str, original: str, final: bool) -> bool:
        timely = not self._stopping.is_set() and not self._audio_expired(received)
        if final:
            self._retire_draft(key, discard=not timely)
        if timely:
            if final and not original:
                self.signals.discard_source.emit(self.generation, key)
            else:
                self.signals.source.emit(self.generation, key, original, final)
        return timely
