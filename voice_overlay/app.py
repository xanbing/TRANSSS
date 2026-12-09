from uuid import uuid4

from PySide6.QtCore import QTimer, Qt, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStyleFactory,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .caption_style import CaptionStyle, CaptionStyleEditor
from .captions import CaptionHistory
from .capture import MAX_WAV_SECONDS, CaptureError, list_devices
from .history_page import HistoryPage
from .microphone import MicrophonePage
from .overlay import SubtitleHotkey, SubtitleOverlay
from .providers import ApiSettings, ProviderError, VoiceTranslator
from .runtime import InterpreterSettings, SessionSignals, TranslationSession
from .settings import Credentials, Preferences, credential_id
from .volc_interpreter import ENDPOINT as INTERPRETATION_ENDPOINT
from .volc_languages import SOURCES as INTERPRETATION_SOURCES, target_choices


LANGUAGES = (
    ("简体中文", "zh", "Simplified Chinese"),
    ("繁體中文", "zh", "Traditional Chinese"),
    ("English", "en", "English"),
    ("日本語", "ja", "Japanese"),
    ("한국어", "ko", "Korean"),
    ("Español", "es", "Spanish"),
    ("Français", "fr", "French"),
    ("Deutsch", "de", "German"),
    ("Português", "pt", "Portuguese"),
    ("Русский", "ru", "Russian"),
    ("ไทย", "th", "Thai"),
    ("Tiếng Việt", "vi", "Vietnamese"),
)

PROFILES = (
    ("DeepSeek", "deepseek"),
    ("OpenAI", "openai"),
    ("Google Gemini", "gemini"),
    ("豆包同声传译 2.0", "volc_ast"),
    ("自定义兼容 API", "custom"),
)

PROFILE_HINTS = {
    "deepseek": "用同一把密钥调用 DeepSeek 语音转写与字幕翻译。",
    "openai": "按短句发送音频，原文随识别结果返回时显示。",
    "gemini": "将音频直接发送给 Gemini，由模型生成目标语言字幕。",
    "volc_ast": "使用已开通同声传译 2.0 的火山引擎 API Key。语种在「音频」页选择。",
    "custom": "音频发往转写接口，识别出的文字发往翻译接口。",
}

def label(text: str = "", *, wrap: bool = False) -> QLabel:
    item = QLabel(text)
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setWordWrap(wrap)
    return item


def field(title: str, widget: QWidget, accessory: QWidget | None = None) -> QWidget:
    container = QWidget()
    layout = QHBoxLayout(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    caption = label(title)
    caption.setMinimumWidth(104)
    caption.setBuddy(widget)
    widget.setAccessibleName(title)
    layout.addWidget(caption)
    layout.addWidget(widget, 1)
    if accessory is not None:
        layout.addWidget(accessory)
    return container


def group(title: str) -> tuple[QGroupBox, QVBoxLayout]:
    panel = QGroupBox(title)
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(10, 10, 10, 11)
    layout.setSpacing(8)
    return panel, layout


def spin(minimum: int, maximum: int, default: int, value, suffix: str = "") -> QSpinBox:
    box = QSpinBox()
    box.setRange(minimum, maximum)
    box.setValue(value if type(value) is int and minimum <= value <= maximum else default)
    box.setSuffix(suffix)
    return box


def select(box: QComboBox, value) -> None:
    index = box.findData(value)
    if index >= 0:
        box.setCurrentIndex(index)


class MainWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("TRANSSS")
        self.setMinimumSize(690, 470)
        self.resize(760, 530)

        application = QApplication.instance()
        self._system_style = application.style().objectName()
        self._system_palette = application.palette()

        self.preferences = Preferences()
        self.profiles = self.preferences.profiles()
        self.credentials = Credentials(self.preferences)
        self._credential_error = False
        self._key_cache: dict[str, str] = {}
        self._key_ids: dict[str, str] = {}
        self._profile = ""
        self._generation = 0
        self._caption_namespace = uuid4().hex
        self._session = None
        self._overlay_enabled = True
        self._overlay_moving = False
        self._device_state = "待机"
        self._caption_style = CaptionStyle.from_data(self.preferences.data)
        self._capture_error = ""
        self._style_save_timer = QTimer(self, singleShot=True, interval=300)
        self._style_save_timer.timeout.connect(self._save_caption_style)

        self.overlay = SubtitleOverlay(
            self.preferences.data.get("overlay_position", {"x": 1, "bottom": 229}), self._caption_style
        )
        self.overlay.position_changed.connect(self._persist_overlay_position)
        self.captions = CaptionHistory(self, storage_path=self.preferences.path.with_name("caption-history.json"))
        self.captions.changed.connect(self._refresh_captions)
        self.captions.storage_error.connect(self._history_error)
        self.hotkey = SubtitleHotkey(self._toggle_overlay)
        self.signals = SessionSignals()
        self.signals.status.connect(self._worker_status, Qt.ConnectionType.QueuedConnection)
        self.signals.device_state.connect(self._worker_device_state, Qt.ConnectionType.QueuedConnection)
        self.signals.segment_started.connect(self._worker_segment_started, Qt.ConnectionType.QueuedConnection)
        self.signals.source.connect(self._worker_source, Qt.ConnectionType.QueuedConnection)
        self.signals.discard_source.connect(self._worker_discard_source, Qt.ConnectionType.QueuedConnection)
        self.signals.result.connect(self._worker_result, Qt.ConnectionType.QueuedConnection)
        self.signals.stopped.connect(self._worker_stopped, Qt.ConnectionType.QueuedConnection)
        self.microphone_page = MicrophonePage(self.preferences)
        self.microphone_page.overlay_changed.connect(self.overlay.set_microphone_caption)
        self.microphone_page.refresh_requested.connect(self._refresh_devices)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        layout.addWidget(self._make_body(), 1)
        layout.addWidget(self._make_footer())

        select(self.provider, self.preferences.data.get("provider", "deepseek"))
        self._show_profile()
        self._refresh_devices(restore=True)
        self.microphone_page.activate_saved()
        self.skin.blockSignals(True)
        select(self.skin, self.preferences.data.get("ui_skin", "system"))
        self.skin.blockSignals(False)
        self._apply_ui_skin()
        self._refresh_captions()

    def _make_body(self) -> QWidget:
        self.tabs = QTabWidget()
        for page, name in (
            (self._make_audio_page(), "音频"),
            (self._make_api_page(), "API"),
            (self._make_overlay_page(), "字幕"),
            (HistoryPage(self.captions, notify=self._set_status), "历史"),
            (self.microphone_page, "我的麦克风"),
            (self._make_settings_page(), "设置"),
        ):
            scroll = QScrollArea()
            scroll.setFrameShape(QFrame.Shape.NoFrame)
            scroll.setWidgetResizable(True)
            scroll.setWidget(page)
            page.setAutoFillBackground(False)
            self.tabs.addTab(scroll, name)
        return self.tabs

    def _make_audio_page(self) -> QWidget:
        page = QWidget()
        self.audio_panel = page
        view = QVBoxLayout(page)
        device_box, layout = group("采集设备")
        self.device = QComboBox()
        self.device.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.device.setMinimumContentsLength(14)
        refresh = QPushButton("刷新")
        refresh.clicked.connect(self._refresh_devices)
        layout.addWidget(field("音频设备", self.device, refresh))
        self.audio_hint = label(wrap=True)
        layout.addWidget(self.audio_hint)
        view.addWidget(device_box)

        languages_box, layout = group("语言")
        self.source = QComboBox()
        self.source.addItem("自动检测", "")
        self.target = QComboBox()
        for name, source_code, target_name in LANGUAGES:
            if self.source.findData(source_code) < 0:
                self.source.addItem("中文" if source_code == "zh" else name, source_code)
            self.target.addItem(name, target_name)
        select(self.source, self.preferences.data.get("source_language", ""))
        select(self.target, self.preferences.data.get("target_language", "Simplified Chinese"))
        self.source.setToolTip("DeepSeek 语音转写始终自动检测原声语言。")
        self.standard_source_field = field("原声语言", self.source)
        self.standard_target_field = field("字幕语言", self.target)
        layout.addWidget(self.standard_source_field)
        layout.addWidget(self.standard_target_field)

        self.interpretation_source = QComboBox()
        self.interpretation_target = QComboBox()
        interpretation_source = self.preferences.data.get("interpretation_source", "en")
        for name, code in INTERPRETATION_SOURCES:
            self.interpretation_source.addItem(name, code)
        select(self.interpretation_source, interpretation_source)
        self._refresh_interpretation_targets(self.preferences.data.get("interpretation_target", "zh"))
        self.interpretation_source.currentIndexChanged.connect(lambda: self._refresh_interpretation_targets())
        self.interpretation_source_field = field("原声语言", self.interpretation_source)
        self.interpretation_target_field = field("字幕语言", self.interpretation_target)
        self.interpretation_hint = label("一般语种组合至少有一方是中文或英语。", wrap=True)
        layout.addWidget(self.interpretation_source_field)
        layout.addWidget(self.interpretation_target_field)
        layout.addWidget(self.interpretation_hint)
        view.addWidget(languages_box)

        self.timing_box, layout = group("语音检测")
        self.threshold = spin(40, 3000, 240, self.preferences.data.get("threshold"))
        self.threshold.setSingleStep(40)
        self.threshold.setToolTip("提高门限会减少小音量音效的触发。语音较轻时可调低。")
        layout.addWidget(field("检测门限", self.threshold))
        layout.addWidget(label("按说话停顿分句。", wrap=True))
        view.addWidget(self.timing_box)
        view.addStretch()
        self.device.currentIndexChanged.connect(self._update_audio_hint)
        return page

    def _refresh_interpretation_targets(self, preferred: str | None = None) -> None:
        target = self.interpretation_target
        preferred = preferred if preferred is not None else target.currentData()
        target.clear()
        for name, code in target_choices(self.interpretation_source.currentData()):
            target.addItem(name, code)
        select(target, preferred)
        target.setEnabled(target.count() > 1)

    def _make_overlay_page(self) -> QWidget:
        page = QWidget()
        view = QVBoxLayout(page)
        self.caption_editor = CaptionStyleEditor(self._caption_style)
        self.caption_editor.changed.connect(self._apply_caption_style)
        view.addWidget(self.caption_editor)

        overlay_box, layout = group("悬浮字幕")
        self.visibility = QPushButton("隐藏字幕")
        self.visibility.clicked.connect(self._toggle_overlay)
        self.move_button = QPushButton("调整位置")
        self.move_button.clicked.connect(self._toggle_move)
        reset = QPushButton("重置位置")
        reset.clicked.connect(lambda: self.overlay.reset_position(self.screen()))
        clear = QPushButton("清空字幕历史")
        clear.clicked.connect(self.captions.clear)
        controls = QGridLayout()
        controls.setHorizontalSpacing(8)
        controls.addWidget(self.move_button, 0, 0)
        controls.addWidget(reset, 0, 1)
        controls.addWidget(self.visibility, 0, 2)
        controls.addWidget(clear, 0, 3)
        layout.addLayout(controls)
        mode_tip = "自动置顶 · Ctrl+Alt+S 可手动显隐" if self.hotkey.registered else "自动置顶"
        layout.addWidget(label(mode_tip, wrap=True))
        view.addWidget(overlay_box)
        view.addStretch()
        return page

    def _make_api_page(self) -> QWidget:
        page = QWidget()
        self.api_panel = page
        view = QVBoxLayout(page)
        panel, layout = group("服务配置")
        self.provider = QComboBox()
        for name, value in PROFILES:
            self.provider.addItem(name, value)
        layout.addWidget(field("供应商", self.provider))
        self.profile_hint = label(wrap=True)
        layout.addWidget(self.profile_hint)
        self.realtime = QCheckBox("OpenAI Realtime 实时出字")
        self.realtime.setChecked(self.preferences.data.get("openai_realtime", True) is True)
        layout.addWidget(self.realtime)
        self.deepseek_two_pass = QCheckBox("DeepSeek 二遍校正")
        self.deepseek_two_pass.setChecked(self.preferences.data.get("deepseek_two_pass") is True)
        self.deepseek_two_pass.setToolTip("先送句首识别草稿，停顿后再识别整段。草稿音频会额外计入 API 用量。")
        layout.addWidget(self.deepseek_two_pass)

        self.endpoint = QLineEdit()
        self.endpoint.setPlaceholderText("https://api.example.com/v1")
        self.key = QLineEdit()
        self.key.setPlaceholderText("粘贴供应商提供的密钥")
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.model = QLineEdit()
        self.endpoint_field = field("API 基础地址", self.endpoint)
        self.key_field = field("API Key", self.key)
        self.model_field = field("翻译模型", self.model)
        for item in (self.endpoint_field, self.key_field, self.model_field):
            layout.addWidget(item)

        self.asr_format = QComboBox()
        self.asr_format.addItem("OpenAI 兼容语音转写", "openai")
        self.asr_format.addItem("DeepSeek 语音转写", "deepseek")
        self.asr_endpoint = QLineEdit()
        self.asr_endpoint.setPlaceholderText("https://api.example.com/v1")
        self.asr_key = QLineEdit()
        self.asr_key.setPlaceholderText("粘贴转写供应商的密钥")
        self.asr_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.asr_model = QLineEdit()
        self.asr_format_field = field("转写接口", self.asr_format)
        self.asr_endpoint_field = field("转写 API 基础地址", self.asr_endpoint)
        self.asr_key_field = field("转写 API Key", self.asr_key)
        self.asr_model_field = field("转写模型", self.asr_model)
        for item in (self.asr_format_field, self.asr_endpoint_field, self.asr_key_field, self.asr_model_field):
            layout.addWidget(item)

        self.remember = QCheckBox("将密钥保存到 Windows 凭据管理器")
        self.remember.setChecked(self.preferences.data.get("remember_keys") is True)
        layout.addWidget(self.remember)
        self.provider.currentIndexChanged.connect(self._show_profile)
        self.realtime.toggled.connect(self._show_asr_model)
        self.deepseek_two_pass.toggled.connect(self._save_two_pass)
        self.asr_format.currentIndexChanged.connect(self._show_asr_model)
        self.endpoint.editingFinished.connect(lambda: self._load_key("chat", self.endpoint, self.key))
        self.asr_endpoint.editingFinished.connect(lambda: self._load_key("asr", self.asr_endpoint, self.asr_key))
        view.addWidget(panel)
        view.addStretch()
        return page

    def _make_footer(self) -> QWidget:
        footer = QWidget()
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.status_text = label("选择输入设备和 API 服务，再开始翻译。", wrap=True)
        self.status_text.setMinimumHeight(30)
        self.start_button = QPushButton("开始翻译")
        self.start_button.setMinimumWidth(86)
        self.start_button.clicked.connect(self._start_or_stop)
        exit_button = QPushButton("退出")
        exit_button.setMinimumWidth(66)
        exit_button.clicked.connect(self.close)
        layout.addWidget(self.status_text, 1)
        layout.addWidget(self.start_button)
        layout.addWidget(exit_button)
        return footer

    def _make_settings_page(self) -> QWidget:
        page = QWidget()
        view = QVBoxLayout(page)
        panel, layout = group("界面外观")
        self.skin = QComboBox()
        self.skin.addItem("默认（跟随系统）", "system")
        self.skin.addItem("复古", "retro")
        self.skin.currentIndexChanged.connect(self._change_ui_skin)
        layout.addWidget(field("界面皮肤", self.skin))
        view.addWidget(panel)
        view.addStretch()
        return page

    def _apply_ui_skin(self) -> None:
        application = QApplication.instance()
        retro = self.skin.currentData() == "retro"
        style = QStyleFactory.create("Windows" if retro else self._system_style)
        if style is not None and style.objectName() != application.style().objectName():
            application.setStyle(style)
            application.setPalette(style.standardPalette() if retro else self._system_palette)

    def _change_ui_skin(self) -> None:
        self._apply_ui_skin()
        self.preferences.data["ui_skin"] = self.skin.currentData()
        try:
            self.preferences.save()
        except OSError:
            self._set_status("暂时无法保存界面皮肤。", True)

    def _show_profile(self) -> None:
        profile = self.provider.currentData()
        if profile == self._profile:
            return
        self._store_profile()
        self._profile = profile
        current = self.profiles[profile]
        interpretation = self._using_interpretation()
        self.realtime.setVisible(profile == "openai")
        self.deepseek_two_pass.setVisible(profile == "deepseek")
        self.endpoint.setText(INTERPRETATION_ENDPOINT if interpretation else current["endpoint"])
        self.endpoint.setReadOnly(profile != "custom")
        self.model.setText(current.get("model", ""))
        self.model_field.setVisible(not interpretation)
        self.key.setPlaceholderText("粘贴火山引擎豆包语音 API Key" if interpretation else "粘贴供应商提供的密钥")
        self.asr_endpoint.setText(current.get("asr_endpoint", ""))
        self.asr_model.setText(current.get("asr_model", ""))
        select(self.asr_format, current.get("asr_format", "openai"))
        custom = profile == "custom"
        for item in (self.asr_format_field, self.asr_endpoint_field, self.asr_key_field):
            item.setVisible(custom)
        for item in (self.standard_source_field, self.standard_target_field, self.timing_box):
            item.setVisible(not interpretation)
        for item in (self.interpretation_source_field, self.interpretation_target_field, self.interpretation_hint):
            item.setVisible(interpretation)
        self._show_asr_model()
        self._load_key("chat", self.endpoint, self.key)
        if custom:
            self._load_key("asr", self.asr_endpoint, self.asr_key)

    def _show_asr_model(self) -> None:
        realtime = self._using_realtime()
        hint = PROFILE_HINTS.get(self._profile, "")
        if realtime:
            hint = "持续发送音频，收到原文增量就显示。"
        elif self._using_two_pass():
            hint = "草稿先上屏，停顿后用完整音频校正。整段定稿后翻译。"
        self.profile_hint.setText(hint)
        self.asr_model_field.setVisible(
            (self._profile == "openai" and not realtime)
            or (self._profile == "custom" and self.asr_format.currentData() == "openai")
        )

    def _using_realtime(self) -> bool:
        return self._profile == "openai" and self.realtime.isChecked()

    def _using_two_pass(self) -> bool:
        return self._profile == "deepseek" and self.deepseek_two_pass.isChecked()

    def _using_interpretation(self) -> bool:
        return self._profile == "volc_ast"

    def _save_two_pass(self, enabled: bool) -> None:
        self._show_asr_model()
        self.preferences.data["deepseek_two_pass"] = enabled
        try:
            self.preferences.save()
        except OSError:
            self._set_status("暂时无法保存 DeepSeek 二遍校正设置。", True)

    def _store_profile(self) -> None:
        if not self._profile:
            return
        fields = {
            "endpoint": self.endpoint,
            "model": self.model,
            "asr_endpoint": self.asr_endpoint,
            "asr_model": self.asr_model,
        }
        profile = self.profiles[self._profile]
        for name, widget in fields.items():
            if name in profile:
                profile[name] = widget.text().strip()
        if "asr_format" in profile:
            profile["asr_format"] = self.asr_format.currentData()
        self._load_key("chat", self.endpoint, self.key)
        if self._profile == "custom":
            self._load_key("asr", self.asr_endpoint, self.asr_key)
        for role, widget in (("chat", self.key), ("asr", self.asr_key)):
            if role in self._key_ids and (role == "chat" or self._profile == "custom"):
                self._key_cache[self._key_ids[role]] = widget.text().strip()

    def _load_key(self, role: str, endpoint: QLineEdit, key: QLineEdit) -> None:
        current = self._key_ids.get(role)
        identity = credential_id(self._profile, role, endpoint.text())
        if identity == current:
            return
        if current:
            self._key_cache[current] = key.text().strip()
        self._key_ids[role] = identity
        if identity not in self._key_cache:
            try:
                self._key_cache[identity] = self.credentials.read(identity) if self.remember.isChecked() else ""
            except Exception:
                self._credential_error = True
                self._key_cache[identity] = ""
                self._set_status("暂时无法读取 Windows 凭据。可以手动输入密钥。", True)
        key.setText(self._key_cache[identity])

    def _refresh_devices(self, checked: bool = False, *, restore: bool = False) -> None:
        current = self.device.currentData()
        name, kind = (current.name, current.kind) if current is not None else (None, None)
        if restore:
            name = self.preferences.data.get("device_name")
            kind = self.preferences.data.get("device_kind")
        self._capture_error = ""
        try:
            devices = list_devices()
        except CaptureError as error:
            devices = []
            self._capture_error = str(error)
        self.device.blockSignals(True)
        self.device.clear()
        for device in devices:
            prefix = "播放回录" if device.kind == "loopback" else "麦克风"
            suffix = " · 默认" if device.is_default else ""
            self.device.addItem(f"{prefix} / {device.name}{suffix}", device)
            if (name, kind) == (device.name, device.kind):
                self.device.setCurrentIndex(self.device.count() - 1)
        if not devices:
            self.device.addItem("未发现音频设备")
        self.device.blockSignals(False)
        self.microphone_page.update_devices(devices)
        self._update_audio_hint()

    def _update_audio_hint(self) -> None:
        device = self.device.currentData()
        if device is None:
            hint = self._capture_error or "连接耳机、扬声器或麦克风后，点击刷新。"
        elif device.kind == "loopback":
            hint = "采集此设备上的所有声音。游戏支持单独的语音聊天输出时，可把队友语音送到独立设备再回录。"
        else:
            hint = "采集此麦克风收到的声音。"
        self.audio_hint.setText(hint)

    def _build_translator(self) -> VoiceTranslator:
        selected = self.profiles[self._profile]
        shared = ApiSettings(selected["endpoint"], self.key.text(), selected["model"])
        options = {"source_language": self.source.currentData()}
        target = self.target.currentData()
        if self._profile == "gemini":
            return VoiceTranslator("gemini", target, direct=shared, **options)

        if self._profile == "custom":
            asr = ApiSettings(selected["asr_endpoint"], self.asr_key.text(), selected["asr_model"])
            asr_format = selected["asr_format"]
        else:
            model = "gpt-transcribe" if self._using_realtime() else selected.get("asr_model", "")
            asr = ApiSettings(selected["endpoint"], self.key.text(), model)
            asr_format = self._profile
        return VoiceTranslator("cascade", target, asr=asr, chat=shared, asr_format=asr_format, **options)

    def _start_or_stop(self) -> None:
        if self._session is not None:
            self._session.stop()
            self.start_button.setEnabled(False)
            self.overlay.set_status("正在停止…")
            self._set_status("正在停止音频采集…")
            return

        device = self.device.currentData()
        if device is None:
            self._set_status(self._capture_error or "没有可用的音频设备。连接设备后点击刷新。", True)
            self.overlay.set_status("已停止工作")
            return
        self._store_profile()
        realtime = self._using_realtime()
        interpretation = None
        try:
            translator = None
            if self._using_interpretation():
                interpretation = InterpreterSettings(
                    self.key.text(), self.interpretation_source.currentData(), self.interpretation_target.currentData()
                )
            else:
                translator = self._build_translator()
            selected_api = ApiSettings(self.endpoint.text(), self.key.text()) if realtime else None
            session = TranslationSession(
                self._generation + 1, device, translator, self.threshold.value(), MAX_WAV_SECONDS,
                self.signals, realtime=selected_api, deepseek_two_pass=self._using_two_pass(),
                interpretation=interpretation,
            )
        except ProviderError as error:
            self._set_status(str(error), True)
            self.overlay.set_status("已停止工作")
            return

        saved = self._save_preferences()
        self._generation += 1
        self._session = session
        self._device_state = "正在连接…"
        self.captions.begin_session()
        self._set_running(True)
        status = "正在连接 OpenAI Realtime…" if realtime else "正在监听所选设备。"
        if interpretation:
            status = "正在连接豆包同声传译 2.0…"
        self.overlay.set_status(self._device_state)
        self._set_status(status if saved else "此设备暂时无法保存部分设置或密钥。", not saved)
        self._session.start()

    def _set_running(self, running: bool) -> None:
        self.audio_panel.setEnabled(not running)
        self.api_panel.setEnabled(not running)
        self.start_button.setText("停止翻译" if running else "开始翻译")
        self.start_button.setEnabled(True)

    def _set_status(self, message: str, warning: bool = False) -> None:
        self.status_text.setText(f"⚠ {message}" if warning else message)

    @Slot(int, str)
    def _worker_status(self, generation: int, error: str) -> None:
        if self._session is not None and generation == self._generation and self.start_button.isEnabled():
            if error or self._device_state == "监听中":
                self._set_status(error or "正在监听所选设备。", bool(error))
            if self._device_state != "音频设备重连中…":
                self.overlay.set_status("服务连接异常" if error else self._device_state)

    @Slot(int, str)
    def _worker_device_state(self, generation: int, state: str) -> None:
        if self._session is None or generation != self._generation or not self.start_button.isEnabled():
            return
        self._device_state = "音频设备重连中…" if state == "reconnecting" else "监听中"
        self.overlay.set_status(self._device_state)
        if state == "connected":
            self._set_status("正在监听所选设备。")

    @Slot(int, str, str, bool)
    def _worker_source(self, generation: int, key: str, original: str, final: bool) -> None:
        accepting = self.start_button.isEnabled() or (final and self._using_interpretation())
        if self._session is not None and generation == self._generation and accepting:
            self.captions.update_source(f"{self._caption_namespace}:{generation}:{key}", original, final)

    @Slot(int, str)
    def _worker_segment_started(self, generation: int, key: str) -> None:
        if self._session is not None and generation == self._generation:
            self.captions.note_segment(f"{self._caption_namespace}:{generation}:{key}")

    @Slot(int, str)
    def _worker_discard_source(self, generation: int, key: str) -> None:
        if self._session is not None and generation == self._generation:
            self.captions.discard_source(f"{self._caption_namespace}:{generation}:{key}")

    @Slot(int, str, str, str)
    def _worker_result(self, generation: int, key: str, original: str, translated: str) -> None:
        accepting = self.start_button.isEnabled() or self._using_interpretation()
        if self._session is not None and generation == self._generation and accepting:
            self.captions.update_translation(f"{self._caption_namespace}:{generation}:{key}", original, translated)

    def _refresh_captions(self) -> None:
        self.overlay.set_captions(self.captions.snapshots())

    @Slot(int, str)
    def _worker_stopped(self, generation: int, error: str) -> None:
        if generation != self._generation:
            return
        self._session = None
        self._device_state = "已停止工作"
        self.overlay.set_status(self._device_state)
        self._set_running(False)
        self._set_status(error or "音频采集已停止。", bool(error))
        self.captions.finish_session()

    def _history_error(self, message: str) -> None:
        self._set_status(message, True)

    def _apply_caption_style(self) -> None:
        style = self.caption_editor.value()
        if style != self._caption_style:
            self._caption_style = style
            self.overlay.set_appearance(style)
            self.preferences.data["caption_style"] = style.to_data()
            self._style_save_timer.start()

    def _save_caption_style(self) -> None:
        try:
            self.preferences.save()
        except OSError:
            self._set_status("暂时无法保存字幕样式。", True)

    def _toggle_overlay(self) -> None:
        self._set_overlay_enabled(not self._overlay_enabled)

    def _set_overlay_enabled(self, enabled: bool) -> None:
        self._overlay_enabled = enabled
        if not enabled and self._overlay_moving:
            self._toggle_move()
        self.overlay.set_enabled(enabled)
        self.visibility.setText("隐藏字幕" if enabled else "显示字幕")

    def _toggle_move(self) -> None:
        moving = not self._overlay_moving
        if moving and not self._overlay_enabled:
            self._set_overlay_enabled(True)
        self._overlay_moving = moving
        self.move_button.setText("锁定位置" if moving else "调整位置")
        self.overlay.set_moving(moving)

    def _persist_overlay_position(self) -> None:
        self.preferences.data["overlay_position"] = self.overlay.position()
        try:
            self.preferences.save()
        except OSError:
            self._set_status("暂时无法保存字幕位置。", True)

    def _save_preferences(self) -> bool:
        device = self.device.currentData()
        self.preferences.data.update(
            profiles=self.profiles,
            provider=self._profile,
            source_language=self.source.currentData(),
            target_language=self.target.currentData(),
            interpretation_source=self.interpretation_source.currentData(),
            interpretation_target=self.interpretation_target.currentData(),
            threshold=self.threshold.value(),
            caption_style=self._caption_style.to_data(),
            ui_skin=self.skin.currentData(),
            openai_realtime=self.realtime.isChecked(),
            deepseek_two_pass=self.deepseek_two_pass.isChecked(),
            overlay_position=self.overlay.position(),
            remember_keys=self.remember.isChecked(),
        )
        if device is not None:
            self.preferences.data.update(device_name=device.name, device_kind=device.kind)
        saved = not self._credential_error
        try:
            if self.remember.isChecked():
                for identity, value in self._key_cache.items():
                    if value or not self._credential_error:
                        self.credentials.write(identity, value)
            else:
                self.credentials.forget()
        except Exception:
            saved = False
        try:
            self.preferences.save()
        except OSError:
            saved = False
        return saved

    def closeEvent(self, event: QCloseEvent) -> None:
        self.microphone_page.controller.disable()
        if self._session is not None:
            self._session.stop()
        self._style_save_timer.stop()
        self.captions.finish_session()
        self._store_profile()
        self._save_preferences()
        self.overlay.close()
        self.hotkey.release()
        super().closeEvent(event)
