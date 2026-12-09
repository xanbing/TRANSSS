import ctypes
from dataclasses import dataclass
from threading import Event, Thread

from PySide6.QtCore import QObject, QTimer, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget,
)

from .capture import AudioDevice, CaptureError, _to_wav, capture_pcm
from .overlay import SubtitleHotkey
from .providers import ApiSettings, ProviderError, VoiceTranslator
from .settings import PROFILE_DEFAULTS, Credentials, Preferences, credential_id


_MIC_HOTKEY_ID = 0x4921
_RECORDING_BYTE_LIMIT = 30 * 16_000 * 2
_MIN_RECORDING_BYTES = 3_200
_PROVIDERS = (("DeepSeek", "deepseek"), ("OpenAI", "openai"), ("Google Gemini", "gemini"))
_HOTKEYS = (
    ("Ctrl+Alt+M", 0x0003), ("Ctrl+Shift+M", 0x0006), ("Alt+Shift+M", 0x0005),
)


@dataclass
class _Recording:
    finish: Event
    cancel: Event


class PushToTalk(QObject):
    state = Signal(str)
    translated = Signal(str)
    failed = Signal(str)
    _working = Signal(object)
    _finished = Signal(object, str, str)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._current: _Recording | None = None
        self._hotkey: SubtitleHotkey | None = None
        self._device: AudioDevice | None = None
        self._translator: VoiceTranslator | None = None
        self._poll = QTimer(self, interval=16, timerType=Qt.TimerType.PreciseTimer)
        self._poll.timeout.connect(self._check_release)
        self._working.connect(self._worker_translating, Qt.ConnectionType.QueuedConnection)
        self._finished.connect(self._worker_finished, Qt.ConnectionType.QueuedConnection)

    def enable(self, device: AudioDevice, translator: VoiceTranslator, modifiers: int) -> bool:
        self.disable()
        self._hotkey = SubtitleHotkey(self._pressed, identifier=_MIC_HOTKEY_ID, key=ord("M"), modifiers=modifiers)
        if not self._hotkey.registered:
            self._hotkey = None
            return False
        self._device, self._translator = device, translator
        return True

    def disable(self) -> None:
        self._poll.stop()
        if self._hotkey is not None:
            self._hotkey.release()
            self._hotkey = None
        if self._current is not None:
            self._current.cancel.set()
            self._current.finish.set()
            self._current = None
        self._device = self._translator = None

    def _pressed(self) -> None:
        if self._device is None or self._translator is None or self._current is not None:
            return
        recording = _Recording(Event(), Event())
        self._current = recording
        self.state.emit("正在录音，松开快捷键后翻译…")
        self._poll.start()
        Thread(target=self._record, args=(recording, self._device, self._translator), daemon=True).start()

    def _check_release(self) -> None:
        if not ctypes.windll.user32.GetAsyncKeyState(ord("M")) & 0x8000:
            self._poll.stop()
            if self._current is not None:
                self._current.finish.set()

    def _record(self, recording: _Recording, device: AudioDevice, translator: VoiceTranslator) -> None:
        pcm = bytearray()

        def add_audio(frame: bytes) -> None:
            remaining = _RECORDING_BYTE_LIMIT - len(pcm)
            pcm.extend(frame[:remaining])
            if len(pcm) >= _RECORDING_BYTE_LIMIT:
                recording.finish.set()

        try:
            capture_pcm(device.index, add_audio, recording.finish, expected_name=device.name, expected_kind="microphone")
            if recording.cancel.is_set():
                return
            if len(pcm) < _MIN_RECORDING_BYTES:
                self._finished.emit(recording, "", "录音太短，请按住快捷键说话。")
                return
            self._working.emit(recording)
            result = translator.translate(_to_wav(bytes(pcm)), cancelled=recording.cancel.is_set)
            if not recording.cancel.is_set():
                message = "没有识别到可翻译的语音。" if not result.translated else ""
                self._finished.emit(recording, result.translated, message)
        except (CaptureError, ProviderError) as error:
            self._finished.emit(recording, "", str(error))
        except Exception:
            self._finished.emit(recording, "", "麦克风翻译失败，请检查麦克风和服务配置。")

    @Slot(object)
    def _worker_translating(self, recording: _Recording) -> None:
        if recording is self._current:
            self._poll.stop()
            self.state.emit("正在翻译麦克风录音…")

    @Slot(object, str, str)
    def _worker_finished(self, recording: _Recording, text: str, error: str) -> None:
        if recording is not self._current:
            return
        self._poll.stop()
        self._current = None
        if error:
            self.failed.emit(error)
        else:
            self.translated.emit(text)


def _configured(choices: QComboBox, value) -> None:
    index = choices.findData(value)
    if index >= 0:
        choices.setCurrentIndex(index)


class MicrophonePage(QWidget):
    refresh_requested = Signal()
    overlay_changed = Signal(str, bool)

    def __init__(self, preferences: Preferences) -> None:
        super().__init__()
        self._preferences = preferences
        self._credentials = Credentials(preferences, namespace="microphone")
        saved = preferences.data.get("microphone", {})
        self._saved = saved if isinstance(saved, dict) else {}
        self._key_cache: dict[str, str] = {}
        self._models: dict[str, tuple[str, str]] = {}
        self._active_provider = ""
        self.controller = PushToTalk(self)
        self.controller.state.connect(self._progress)
        self.controller.translated.connect(self._translated)
        self.controller.failed.connect(self._failed)

        layout = QVBoxLayout(self)
        inputs = QGroupBox("按住说话 · 中文转英文")
        form = QFormLayout(inputs)
        self.enabled = QCheckBox("启用麦克风快捷键")
        self.enabled.setChecked(self._saved.get("enabled") is True)
        self.device = QComboBox()
        self.device.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.device.setMinimumContentsLength(18)
        refresh = QPushButton("刷新设备")
        refresh.clicked.connect(self.refresh_requested)
        device_row = QHBoxLayout()
        device_row.addWidget(self.device, 1)
        device_row.addWidget(refresh)
        self.hotkey = QComboBox()
        for label, value in _HOTKEYS:
            self.hotkey.addItem(label, value)
        _configured(self.hotkey, self._saved.get("hotkey"))
        self.provider = QComboBox()
        for label, value in _PROVIDERS:
            self.provider.addItem(label, value)
        _configured(self.provider, self._saved.get("provider"))
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.model = QLineEdit()
        self.asr_model = QLineEdit()
        self.remember = QCheckBox("在 Windows 凭据管理器中保存此通道的密钥")
        self.remember.setChecked(self._saved.get("remember") is True)
        apply = QPushButton("应用")
        apply.clicked.connect(self.apply)
        self.enabled.toggled.connect(self._toggle)
        form.addRow(self.enabled)
        form.addRow("麦克风", device_row)
        form.addRow("快捷键", self.hotkey)
        form.addRow("独立 API 供应商", self.provider)
        form.addRow("API Key", self.key)
        form.addRow("翻译模型", self.model)
        form.addRow("语音识别模型", self.asr_model)
        form.addRow(self.remember)
        form.addRow(apply)
        self.status = QLabel("按住快捷键录音，松开后显示英文字幕。")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(inputs)
        layout.addWidget(self.status)
        layout.addStretch()
        self.provider.currentIndexChanged.connect(self._switch_provider)
        self._switch_provider()

    def update_devices(self, devices: list[AudioDevice]) -> None:
        active = self.device.currentData()
        name = active.name if active else self._saved.get("device")
        self.device.clear()
        index = 0
        for device in devices:
            if device.kind == "microphone":
                self.device.addItem(device.name, device)
                if device.name == name:
                    index = self.device.count() - 1
        if self.device.count():
            self.device.setCurrentIndex(index)
        else:
            self.device.addItem("未发现麦克风")

    def activate_saved(self) -> None:
        if self.enabled.isChecked():
            self._arm()

    def _key_identity(self, provider: str) -> str:
        return credential_id(provider, "chat", PROFILE_DEFAULTS[provider]["endpoint"])

    def _switch_provider(self) -> None:
        if self._active_provider:
            self._key_cache[self._active_provider] = self.key.text().strip()
            self._models[self._active_provider] = (self.model.text(), self.asr_model.text())
        selected = self.provider.currentData()
        self._active_provider = selected
        defaults = PROFILE_DEFAULTS[selected]
        model = (defaults["model"], defaults.get("asr_model", ""))
        if self._saved.get("provider") == selected:
            model = (self._saved.get("model", model[0]), self._saved.get("asr_model", model[1]))
        model = self._models.get(selected, model)
        self.model.setText(model[0] if isinstance(model[0], str) else defaults["model"])
        self.asr_model.setText(model[1] if isinstance(model[1], str) else defaults.get("asr_model", ""))
        self.asr_model.setEnabled(selected == "openai")
        if selected not in self._key_cache and self.remember.isChecked():
            try:
                self._key_cache[selected] = self._credentials.read(self._key_identity(selected))
            except Exception:
                self.status.setText("暂时无法读取此通道的 Windows 凭据，可重新填写密钥。")
        self.key.setText(self._key_cache.get(selected, ""))

    def _toggle(self, enabled: bool) -> None:
        if not enabled:
            self.apply()

    def apply(self) -> None:
        selected = self.provider.currentData()
        device = self.device.currentData()
        self._saved = {
            "enabled": self.enabled.isChecked(), "device": device.name if device else self._saved.get("device"),
            "hotkey": self.hotkey.currentData(), "provider": selected,
            "model": self.model.text().strip(), "asr_model": self.asr_model.text().strip(),
            "remember": self.remember.isChecked(),
        }
        self._preferences.data["microphone"] = self._saved
        self._key_cache[selected] = self.key.text().strip()
        self.overlay_changed.emit("", False)
        self._arm()
        try:
            if self.remember.isChecked():
                self._credentials.write(self._key_identity(selected), self._key_cache[selected])
            else:
                self._credentials.forget()
            self._preferences.save()
        except Exception:
            self.status.setText(self.status.text() + " 设置暂时无法保存。")

    def _arm(self) -> None:
        self.controller.disable()
        if not self.enabled.isChecked():
            self.status.setText("麦克风快捷键已关闭。")
            return
        device = self.device.currentData()
        if device is None:
            self.status.setText("请选择麦克风并点击应用。")
            return
        if not self.key.text().strip():
            self.status.setText("请填写麦克风通道的 API Key 并点击应用。")
            return
        provider = self.provider.currentData()
        url = PROFILE_DEFAULTS[provider]["endpoint"]
        shared = ApiSettings(url, self.key.text(), self.model.text())
        try:
            if provider == "gemini":
                translator = VoiceTranslator("gemini", "English", direct=shared, source_language="zh")
            else:
                asr = ApiSettings(url, self.key.text(), self.asr_model.text())
                translator = VoiceTranslator("cascade", "English", asr=asr, chat=shared, asr_format=provider, source_language="zh")
        except ProviderError as error:
            self.status.setText(str(error))
            return
        if self.controller.enable(device, translator, self.hotkey.currentData()):
            self.status.setText(f"已启用，按住 {self.hotkey.currentText()} 说话。")
        else:
            self.status.setText("快捷键已被占用，请换一个后点击应用。")

    def _progress(self, message: str) -> None:
        self.status.setText(message)
        self.overlay_changed.emit(message, False)

    def _translated(self, text: str) -> None:
        self.status.setText(f"按住 {self.hotkey.currentText()} 可再次说话。")
        self.overlay_changed.emit(text, True)

    def _failed(self, message: str) -> None:
        self.status.setText(message)
        self.overlay_changed.emit(message, True)
