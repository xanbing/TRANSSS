import re

from PySide6.QtCore import QIODevice, QSaveFile, QStandardPaths
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget


def _markdown_text(entries: list[str]) -> str:
    blocks = []
    for entry in entries:
        # A source phrase can contain literal Markdown fences of any length.
        longest = max((len(match.group()) for match in re.finditer(r"`+", entry)), default=0)
        fence = "`" * max(3, longest + 1)
        newline = "" if entry.endswith("\n") else "\n"
        blocks.append(f"{fence}text\n{entry}{newline}{fence}")
    return "\n\n".join(blocks) + "\n"


class HistoryPage(QWidget):
    def __init__(self, captions, *, notify) -> None:
        super().__init__()
        self._captions = captions
        self._notify = notify
        self._shown_records: list[str] = []

        layout = QVBoxLayout(self)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setUndoRedoEnabled(False)
        self.text.setAccessibleName("字幕原文历史")
        self.text.setPlaceholderText("暂无原文记录。")
        layout.addWidget(self.text, 1)

        actions = QHBoxLayout()
        actions.addStretch()
        self.export_txt = QPushButton("导出 TXT…")
        self.export_md = QPushButton("导出 Markdown…")
        for button, extension in ((self.export_txt, ".txt"), (self.export_md, ".md")):
            button.setEnabled(False)
            button.clicked.connect(lambda _checked=False, suffix=extension: self._export(suffix))
            actions.addWidget(button)
        layout.addLayout(actions)
        self._captions.history_changed.connect(self._on_changed)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._refresh()

    def _on_changed(self) -> None:
        if self.isVisible():
            self._refresh()

    def _refresh(self) -> None:
        records = self._read_records()
        if records is None:
            return
        self.text.setPlaceholderText("暂无原文记录。")
        self.export_txt.setEnabled(bool(records))
        self.export_md.setEnabled(bool(records))
        if records == self._shown_records:
            return
        previous = self._shown_records
        scroll = self.text.verticalScrollBar()
        position = scroll.value()
        at_end = position == scroll.maximum()
        if previous and records[:len(previous)] == previous:
            end = QTextCursor(self.text.document())
            end.movePosition(QTextCursor.MoveOperation.End)
            end.insertText("\n\n" + "\n\n".join(records[len(previous):]))
        else:
            self.text.setPlainText("\n\n".join(records))
        scroll.setValue(scroll.maximum() if at_end else position)
        self._shown_records = records

    def _read_records(self) -> list[str] | None:
        try:
            return self._captions.original_history()
        except OSError:
            message = "暂时无法读取字幕历史。"
            self.text.setPlaceholderText(message)
            self.export_txt.setEnabled(False)
            self.export_md.setEnabled(False)
            self._notify(message, True)
            return None

    def _export(self, suffix: str) -> None:
        records = self._read_records()
        if not records:
            return
        text_file = suffix == ".txt"
        documents = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        file_type = "纯文本 (*.txt)" if text_file else "Markdown (*.md)"
        dialog = QFileDialog(self, "导出字幕原文", documents, file_type)
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        dialog.setDefaultSuffix(suffix[1:])
        dialog.selectFile(f"TRANSSS-原文{suffix}")
        accepted = dialog.exec()
        paths = dialog.selectedFiles() if accepted else []
        dialog.deleteLater()
        if not paths:
            return

        value = "\n\n".join(records) if text_file else _markdown_text(records)
        payload = value.encode("utf-8")
        file = QSaveFile(paths[0])
        if not file.open(QIODevice.OpenModeFlag.WriteOnly):
            self._notify("无法导出原文，请检查保存位置和文件权限。", True)
            return
        if file.write(payload) != len(payload):
            file.cancelWriting()
            self._notify("原文导出失败，请检查磁盘空间和文件权限。", True)
            return
        if not file.commit():
            self._notify("原文导出失败，请检查保存位置和文件权限。", True)
            return
        self._notify(f"已导出 {len(records)} 条原文。")
