from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QProcess, QUrl, QSize, QThread, QTimer, Signal
from PySide6.QtGui import QDesktopServices, QFont, QPixmap
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSpinBox,
    QStackedWidget, QVBoxLayout, QWidget,
)

from core.config import ConfigStore, default_output_dir
from core.engine import GenerationOptions, build_command, validate_generation
from core.i18n import tr
from core.storage import HistoryStore
from core.model_registry import (
    SD_CHECKPOINT, Z_IMAGE, make_profile, migrate_model_profiles,
    profile_ready, save_model_profiles,
)
from core.ollama_runtime import OllamaRuntimeManager, find_ollama_executable

APP_VERSION = "0.2.4"
OLLAMA_CONTEXT_LENGTH = 4096
RELEASES_URL = "https://github.com/leejet/stable-diffusion.cpp/releases/latest"

STYLESHEET = """
QMainWindow, QWidget { background: #10131b; color: #e8eaf1; font-family: 'Segoe UI', 'Tahoma'; font-size: 10pt; }
QFrame#sidebar { background: #151a25; border: 0; }
QFrame#card, QFrame#panel { background: #191f2c; border: 1px solid #293142; border-radius: 14px; }
QFrame#softPanel { background: #171d29; border: 1px solid #273143; border-radius: 12px; }
QLabel#brand { font-size: 16pt; font-weight: 700; color: #f3f4f8; }
QLabel#muted { color: #929bad; }
QLabel#heading { font-size: 19pt; font-weight: 700; color: #f4f5f8; }
QLabel#subheading { color: #9aa4b6; font-size: 9.5pt; }
QLabel#section { font-size: 11pt; font-weight: 650; color: #e7e9ef; }
QLabel#status { background: #21362e; color: #80dfb1; border-radius: 10px; padding: 6px 11px; font-weight: 600; }
QPushButton { background: #252d3c; color: #e7eaf0; border: 1px solid #354057; border-radius: 9px; padding: 9px 13px; }
QPushButton:hover { background: #303a4d; border-color: #66738e; }
QPushButton:disabled { color: #657084; background: #1b202b; border-color: #262e3d; }
QPushButton#primary { background: #8062dc; color: white; border: 1px solid #9278e5; font-weight: 700; padding: 12px 18px; }
QPushButton#primary:hover { background: #9276e7; }
QPushButton#danger { background: #552b38; border-color: #754052; color: #ffcfda; }
QPushButton#nav { background: transparent; border: 0; color: #aeb7c8; text-align: left; padding: 12px 14px; }
QPushButton#nav:hover { background: #202838; color: #f6f7fa; }
QPushButton#nav[selected="true"] { background: #2a2440; color: #c9b9ff; border: 1px solid #4d3e73; }
QLineEdit, QTextEdit, QPlainTextEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: #111722; border: 1px solid #303a4d; border-radius: 8px; padding: 9px; color: #edf0f7; selection-background-color: #8062dc; }
QLineEdit:focus, QTextEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus { border: 1px solid #8b70e5; }
QTextEdit { padding: 11px; }
QComboBox::drop-down { border: 0; width: 25px; }
QCheckBox { color: #cbd1dd; spacing: 9px; }
QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #536078; border-radius: 4px; background: #111722; }
QCheckBox::indicator:checked { background: #8062dc; border-color: #9a84e7; }
QProgressBar { background: #202737; border: 0; border-radius: 5px; height: 8px; text-align: center; }
QProgressBar::chunk { background: #9478ed; border-radius: 5px; }
QScrollArea { border: 0; background: transparent; }
QScrollBar:vertical { width: 9px; background: #121722; margin: 3px; }
QScrollBar::handle:vertical { background: #3a455b; min-height: 25px; border-radius: 4px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""


class ModelProfileDialog(QDialog):
    def __init__(self, language: str, profile: dict[str, Any] | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.language = language
        self.original = dict(profile or {})
        self.setWindowTitle(tr("edit_model", language) if profile else tr("add_model", language))
        self.setMinimumWidth(650)
        form = QFormLayout(self)
        self.name_edit = QLineEdit(str(self.original.get("name", "")))
        form.addRow(tr("model_name", language), self.name_edit)

        self.type_combo = QComboBox()
        self.type_combo.addItem(tr("z_image_type", language), Z_IMAGE)
        self.type_combo.addItem(tr("sd_checkpoint_type", language), SD_CHECKPOINT)
        current_type = self.original.get("model_type", Z_IMAGE)
        self.type_combo.setCurrentIndex(0 if current_type == Z_IMAGE else 1)
        self.type_combo.currentIndexChanged.connect(self.update_type_fields)
        form.addRow(tr("model_type", language), self.type_combo)

        self.model_path_edit = QLineEdit(str(self.original.get("model_path", "")))
        form.addRow(tr("checkpoint_file", language), self.file_row(
            self.model_path_edit, "Model files (*.gguf *.safetensors *.sft *.ckpt *.pt *.pth);;All files (*.*)"
        ))

        self.encoder_label = QLabel(tr("text_encoder", language))
        self.encoder_path_edit = QLineEdit(str(self.original.get("text_encoder_path", "")))
        form.addRow(self.encoder_label, self.file_row(
            self.encoder_path_edit, "GGUF model (*.gguf);;Safetensors (*.safetensors);;All files (*.*)"
        ))

        self.vae_label = QLabel(tr("vae", language))
        self.vae_path_edit = QLineEdit(str(self.original.get("vae_path", "")))
        form.addRow(self.vae_label, self.file_row(
            self.vae_path_edit, "VAE (*.safetensors *.sft *.gguf);;All files (*.*)"
        ))

        self.note = QLabel(tr("model_type_hint", language))
        self.note.setObjectName("muted")
        self.note.setWordWrap(True)
        form.addRow(self.note)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)
        self.update_type_fields()

    def file_row(self, edit: QLineEdit, file_filter: str) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        browse = QPushButton(tr("browse", self.language))
        browse.clicked.connect(lambda: self.pick_file(edit, file_filter))
        row.addWidget(edit, 1)
        row.addWidget(browse)
        return holder

    def pick_file(self, edit: QLineEdit, file_filter: str) -> None:
        start = edit.text().strip()
        if Path(start).is_file():
            start = str(Path(start).parent)
        path, _ = QFileDialog.getOpenFileName(self, tr("browse", self.language), start, file_filter)
        if path:
            edit.setText(path)

    def update_type_fields(self) -> None:
        is_z_image = self.type_combo.currentData() == Z_IMAGE
        self.encoder_label.setVisible(is_z_image)
        self.encoder_path_edit.parentWidget().setVisible(is_z_image)
        self.vae_label.setVisible(is_z_image)
        self.vae_path_edit.parentWidget().setVisible(True)
        self.vae_label.setText(tr("vae", self.language) + ("" if is_z_image else f" ({tr('optional', self.language)})"))
        self.note.setText(
            tr("z_image_model_note", self.language)
            if is_z_image else
            tr("sd_checkpoint_model_note", self.language)
        )

    def get_profile(self) -> dict[str, Any]:
        model_type = str(self.type_combo.currentData())
        name = self.name_edit.text().strip()
        profile = dict(self.original)
        if not profile.get("id"):
            profile = make_profile(name, model_type)
        profile.update({
            "name": name or "New model",
            "model_type": model_type,
            "model_path": self.model_path_edit.text().strip(),
            "text_encoder_path": self.encoder_path_edit.text().strip() if model_type == Z_IMAGE else "",
            "vae_path": self.vae_path_edit.text().strip(),
        })
        if model_type == SD_CHECKPOINT:
            profile["steps"] = int(profile.get("steps", 20))
            profile["cfg_scale"] = float(profile.get("cfg_scale", 7.0))
            profile["sampling_method"] = str(profile.get("sampling_method", "euler_a"))
        else:
            profile["steps"] = int(profile.get("steps", 8))
            profile["cfg_scale"] = float(profile.get("cfg_scale", 1.0))
            profile["sampling_method"] = str(profile.get("sampling_method", "euler"))
        return profile


class PromptEnhancerWorker(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, base_url: str, model: str, prompt: str, context_length: int = OLLAMA_CONTEXT_LENGTH):
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.model = model.strip()
        self.prompt = prompt
        self.context_length = max(1024, min(int(context_length), 8192))

    def run(self) -> None:
        system = (
            "You are a professional prompt editor for general, non-explicit image generation. "
            "Rewrite the user's idea into one clear, visually specific image prompt. "
            "Preserve the subject, intent, setting, composition, and requested style. "
            "Improve clarity, lighting, camera/framing, materials, and useful visual details only when relevant. "
            "Do not add unrelated objects or change the subject. Do not add nudity or explicit sexual content. "
            "Return only the improved prompt, without explanations, headings, quotes, or markdown."
        )
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": self.prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.35, "num_ctx": self.context_length},
        }
        try:
            request = urllib.request.Request(
                self.base_url + "/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=300) as response:
                data = json.loads(response.read().decode("utf-8"))
            result = str(data.get("message", {}).get("content", "")).strip()
            if not result:
                raise RuntimeError("Ollama returned an empty response.")
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class OllamaImportWorker(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, gguf_path: str, model_name: str, executable_path: str = ""):
        super().__init__()
        self.gguf_path = gguf_path
        self.model_name = model_name
        self.executable_path = executable_path

    def run(self) -> None:
        executable = find_ollama_executable(self.executable_path)
        if not executable:
            self.failed.emit("Ollama executable was not found. Install Ollama for Windows first.")
            return
        if not Path(self.gguf_path).is_file():
            self.failed.emit("Select a valid Qwen GGUF file.")
            return
        safe_name = re.sub(r"[^a-zA-Z0-9._:-]", "-", self.model_name.strip()).strip("-")
        if not safe_name:
            self.failed.emit("Enter a valid Ollama model name.")
            return
        try:
            with tempfile.TemporaryDirectory(prefix="lic-ollama-") as temp_dir:
                modelfile = Path(temp_dir) / "Modelfile"
                # Forward slashes avoid Windows backslash escaping in Ollama's Modelfile parser.
                quoted_path = json.dumps(Path(self.gguf_path).resolve().as_posix())
                modelfile.write_text(f"FROM {quoted_path}\nPARAMETER temperature 0.35\n", encoding="utf-8")
                result = subprocess.run(
                    [executable, "create", safe_name, "-f", str(modelfile)],
                    cwd=temp_dir, capture_output=True, text=True, timeout=3600, check=False,
                )
                output = (result.stdout or "") + "\n" + (result.stderr or "")
                if result.returncode != 0:
                    raise RuntimeError(output.strip() or f"ollama create exited with code {result.returncode}")
            self.succeeded.emit(f"Model '{safe_name}' is ready in Ollama.")
        except Exception as exc:
            self.failed.emit(str(exc))


class OllamaTestWorker(QThread):
    succeeded = Signal(str)
    failed = Signal(str)

    def __init__(self, base_url: str, model: str):
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.model = model.strip()

    def run(self) -> None:
        try:
            request = urllib.request.Request(self.base_url + "/api/tags", method="GET")
            with urllib.request.urlopen(request, timeout=10) as response:
                data = json.loads(response.read().decode("utf-8"))
            models = [str(item.get("name", "")) for item in data.get("models", [])]
            available = set(models)
            if self.model and self.model not in available and f"{self.model}:latest" not in available:
                raise RuntimeError(
                    "Ollama is running, but the selected model was not found. Installed models: "
                    + (", ".join(models) if models else "(none)")
                )
            if not self.model:
                raise RuntimeError("Enter an Ollama model name before testing.")
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": "Reply with exactly CONNECTION_OK"}],
                "stream": False,
                "options": {"num_ctx": OLLAMA_CONTEXT_LENGTH, "temperature": 0},
            }
            test_request = urllib.request.Request(
                self.base_url + "/api/chat",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(test_request, timeout=300) as response:
                test_data = json.loads(response.read().decode("utf-8"))
            reply = str(test_data.get("message", {}).get("content", "")).strip()
            if not reply:
                raise RuntimeError("Ollama responded, but the selected model returned an empty answer.")
            self.succeeded.emit("Ollama model test passed. Reply: " + reply + " · Models: " + (", ".join(models) if models else "(none)"))
        except Exception as exc:
            self.failed.emit(str(exc))
class PathRow(QWidget):
    def __init__(self, value: str, file_filter: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.file_filter = file_filter
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.edit = QLineEdit(value)
        self.edit.setMinimumHeight(40)
        self.browse = QPushButton("Browse")
        self.browse.setMinimumHeight(40)
        self.browse.setFixedWidth(105)
        self.browse.clicked.connect(self.pick)
        layout.addWidget(self.edit, 1)
        layout.addWidget(self.browse)

    def pick(self) -> None:
        start = self.edit.text().strip()
        if Path(start).is_file():
            start = str(Path(start).parent)
        path, _ = QFileDialog.getOpenFileName(self, "Select file", start, self.file_filter)
        if path:
            self.edit.setText(path)

    def value(self) -> str:
        return self.edit.text().strip()


class ImageCard(QFrame):
    def __init__(self, record: dict[str, Any], language: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.record = record
        self.setObjectName("card")
        self.setMinimumWidth(210)
        self.setMaximumWidth(260)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)
        preview = QLabel()
        preview.setAlignment(Qt.AlignCenter)
        preview.setFixedSize(220, 160)
        preview.setStyleSheet("background:#10151e;border-radius:8px;color:#7e899d;")
        pixmap = QPixmap(record["image_path"])
        if not pixmap.isNull():
            preview.setPixmap(pixmap.scaled(preview.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        else:
            preview.setText("Preview unavailable")
        layout.addWidget(preview, alignment=Qt.AlignCenter)
        prompt = QLabel(record.get("prompt", ""))
        prompt.setWordWrap(True)
        prompt.setMaximumHeight(45)
        prompt.setStyleSheet("color:#d9deea;font-weight:600;")
        layout.addWidget(prompt)
        model_label = record.get("model_name", "") or "Unknown model"
        meta = QLabel(f'{record.get("width", 0)} × {record.get("height", 0)}  •  Seed {record.get("seed", -1)}\n{model_label}')
        meta.setObjectName("muted")
        layout.addWidget(meta)
        buttons = QHBoxLayout()
        open_btn = QPushButton(tr("open_image", language))
        open_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(record["image_path"])))
        buttons.addWidget(open_btn)
        self.use_btn = QPushButton(tr("copy_prompt", language))
        buttons.addWidget(self.use_btn)
        self.delete_btn = QPushButton(tr("delete", language))
        self.delete_btn.setObjectName("danger")
        buttons.addWidget(self.delete_btn)
        layout.addLayout(buttons)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.config = ConfigStore()
        self.history = HistoryStore()
        self.model_profiles = migrate_model_profiles(self.config)
        self.language = self.config.get("language", "fa")
        self.prompt_worker: PromptEnhancerWorker | None = None
        self.ollama_import_worker: OllamaImportWorker | None = None
        self.ollama_test_worker: OllamaTestWorker | None = None
        self.ollama_runtime: OllamaRuntimeManager | None = None
        self.ollama_start_checks = 0
        self.ollama_status_timer: QTimer | None = None
        self.queue: deque[dict[str, Any]] = deque()
        self.current_job: dict[str, Any] | None = None
        self.stop_requested = False
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self.read_stdout)
        self.process.readyReadStandardError.connect(self.read_stderr)
        self.process.finished.connect(self.process_finished)
        self.process.errorOccurred.connect(self.process_error)
        self.text_refs: list[tuple[QWidget, str, str]] = []
        self.nav_buttons: dict[str, QPushButton] = {}
        self.current_page = 0
        self.setWindowTitle(f"Local Image Creator · {APP_VERSION}")
        self.setMinimumSize(1080, 700)
        self.resize(1320, 820)
        self.setStyleSheet(STYLESHEET)
        self.build_ui()
        self.start_ollama_runtime()
        self.refresh_model_status()
        self.load_gallery()

    def t(self, key: str) -> str:
        return tr(key, self.language)

    def register_text(self, widget: QWidget, key: str, method: str = "setText") -> QWidget:
        self.text_refs.append((widget, key, method))
        getattr(widget, method)(self.t(key))
        return widget

    def label(self, key: str, object_name: str | None = None) -> QLabel:
        widget = QLabel()
        if object_name:
            widget.setObjectName(object_name)
        return self.register_text(widget, key)  # type: ignore[return-value]

    def button(self, key: str, object_name: str | None = None) -> QPushButton:
        widget = QPushButton()
        if object_name:
            widget.setObjectName(object_name)
        return self.register_text(widget, key)  # type: ignore[return-value]

    def build_ui(self) -> None:
        self.text_refs.clear()
        root = QWidget()
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        self.sidebar = QFrame()
        self.sidebar.setObjectName("sidebar")
        self.sidebar.setFixedWidth(218)
        side = QVBoxLayout(self.sidebar)
        side.setContentsMargins(17, 25, 17, 20)
        side.setSpacing(9)
        brand = QLabel("LIC")
        brand.setObjectName("brand")
        side.addWidget(brand)
        tagline = self.label("tagline", "muted")
        tagline.setWordWrap(True)
        side.addWidget(tagline)
        side.addSpacing(25)
        side.addWidget(self.label("workspace", "muted"))
        for index, key in enumerate(("create", "gallery", "models", "settings")):
            btn = self.button(key, "nav")
            btn.setProperty("page", index)
            btn.clicked.connect(lambda checked=False, i=index: self.set_page(i))
            self.nav_buttons[key] = btn
            side.addWidget(btn)
        side.addStretch(1)
        privacy = QFrame()
        privacy.setObjectName("softPanel")
        privacy_layout = QVBoxLayout(privacy)
        privacy_layout.setContentsMargins(12, 12, 12, 12)
        privacy_layout.addWidget(self.label("privacy", "section"))
        privacy_text = self.label("privacy_text", "muted")
        privacy_text.setWordWrap(True)
        privacy_layout.addWidget(privacy_text)
        side.addWidget(privacy)
        version = QLabel(f"v{APP_VERSION}")
        version.setObjectName("muted")
        side.addWidget(version)

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(25, 20, 25, 22)
        content_layout.setSpacing(17)
        header = QHBoxLayout()
        self.header_title = self.label("app_name", "section")
        header.addWidget(self.header_title)
        header.addStretch(1)
        self.status_label = QLabel()
        self.status_label.setObjectName("status")
        header.addWidget(self.status_label)
        self.language_btn = QPushButton("🌐 EN" if self.language == "fa" else "🌐 فارسی")
        self.language_btn.clicked.connect(self.toggle_language)
        header.addWidget(self.language_btn)
        content_layout.addLayout(header)

        self.stack = QStackedWidget()
        self.create_page = self.build_create_page()
        self.gallery_page = self.build_gallery_page()
        self.models_page = self.build_models_page()
        self.settings_page = self.build_settings_page()
        for page in (self.create_page, self.gallery_page, self.models_page, self.settings_page):
            self.stack.addWidget(page)
        content_layout.addWidget(self.stack, 1)

        root_layout.addWidget(self.sidebar)
        root_layout.addWidget(content, 1)
        self.setCentralWidget(root)
        self.apply_language_direction()
        self.set_page(self.current_page)
        self.refresh_texts()

    def build_create_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addWidget(self.label("create_title", "heading"))
        layout.addWidget(self.label("create_subtitle", "subheading"))

        columns = QHBoxLayout()
        columns.setSpacing(15)
        left = QFrame()
        left.setObjectName("panel")
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(17, 16, 17, 16)
        left_layout.setSpacing(9)
        prompt_header = QHBoxLayout()
        prompt_header.addWidget(self.label("prompt", "section"))
        prompt_header.addStretch(1)
        self.enhance_prompt_btn = self.button("enhance_prompt")
        self.enhance_prompt_btn.clicked.connect(self.enhance_prompt)
        prompt_header.addWidget(self.enhance_prompt_btn)
        left_layout.addLayout(prompt_header)

        self.prompt_edit = QPlainTextEdit()
        self.prompt_edit.setPlaceholderText(self.t("prompt_hint"))
        self.prompt_edit.setMinimumHeight(145)
        self.prompt_edit.setMaximumHeight(190)
        left_layout.addWidget(self.prompt_edit)

        self.prompt_options_btn = QPushButton(self.t("more_prompt_options") + "  ▾")
        self.prompt_options_btn.setCheckable(True)
        self.prompt_options_btn.toggled.connect(self.toggle_prompt_options)
        left_layout.addWidget(self.prompt_options_btn)
        self.prompt_options_panel = QFrame()
        self.prompt_options_panel.setObjectName("softPanel")
        prompt_options_layout = QVBoxLayout(self.prompt_options_panel)
        prompt_options_layout.setContentsMargins(10, 10, 10, 10)
        prompt_options_layout.addWidget(self.label("negative", "muted"))
        self.negative_edit = QPlainTextEdit()
        self.negative_edit.setPlaceholderText(self.t("negative_hint"))
        self.negative_edit.setMaximumHeight(65)
        prompt_options_layout.addWidget(self.negative_edit)
        self.prompt_options_panel.hide()
        left_layout.addWidget(self.prompt_options_panel)

        left_layout.addWidget(self.label("generation_settings", "section"))
        model_row = QHBoxLayout()
        model_row.addWidget(self.label("model_select", "muted"))
        self.image_model_combo = QComboBox()
        self.image_model_combo.setMinimumHeight(38)
        self.image_model_combo.currentIndexChanged.connect(self.on_image_model_changed)
        model_row.addWidget(self.image_model_combo, 1)
        left_layout.addLayout(model_row)

        size_row = QHBoxLayout()
        size_row.addWidget(self.label("size", "muted"))
        self.size_combo = QComboBox()
        self.size_combo.addItem("Square · 512 × 512", (512, 512))
        self.size_combo.addItem("Portrait · 512 × 768", (512, 768))
        self.size_combo.addItem("Landscape · 768 × 512", (768, 512))
        self.size_combo.addItem("Portrait · 640 × 896", (640, 896))
        self.size_combo.addItem("Landscape · 896 × 640", (896, 640))
        size_row.addWidget(self.size_combo, 1)
        left_layout.addLayout(size_row)

        self.advanced_settings_btn = QPushButton(self.t("advanced_settings") + "  ▾")
        self.advanced_settings_btn.setCheckable(True)
        self.advanced_settings_btn.toggled.connect(self.toggle_advanced_settings)
        left_layout.addWidget(self.advanced_settings_btn)
        self.advanced_settings_panel = QFrame()
        self.advanced_settings_panel.setObjectName("softPanel")
        advanced_layout = QVBoxLayout(self.advanced_settings_panel)
        advanced_layout.setContentsMargins(10, 10, 10, 10)
        advanced_layout.setSpacing(7)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(7)
        grid.addWidget(self.label("steps", "muted"), 0, 0)
        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(1, 100)
        self.steps_spin.setValue(int(self.config.get("steps", 8)))
        grid.addWidget(self.steps_spin, 0, 1)
        grid.addWidget(self.label("guidance", "muted"), 1, 0)
        self.cfg_spin = QDoubleSpinBox()
        self.cfg_spin.setRange(0.1, 20.0)
        self.cfg_spin.setSingleStep(0.1)
        self.cfg_spin.setDecimals(1)
        self.cfg_spin.setValue(float(self.config.get("cfg_scale", 1.0)))
        grid.addWidget(self.cfg_spin, 1, 1)
        grid.addWidget(self.label("seed", "muted"), 2, 0)
        self.seed_edit = QLineEdit(str(self.config.get("seed", -1)))
        grid.addWidget(self.seed_edit, 2, 1)
        advanced_layout.addLayout(grid)

        self.offload_check = QCheckBox()
        self.register_text(self.offload_check, "offload", "setText")
        self.offload_check.setChecked(bool(self.config.get("offload_to_cpu", True)))
        self.flash_check = QCheckBox()
        self.register_text(self.flash_check, "flash", "setText")
        self.flash_check.setChecked(bool(self.config.get("flash_attention", True)))
        self.tiling_check = QCheckBox()
        self.register_text(self.tiling_check, "tiling", "setText")
        if not bool(self.config.get("vae_tiling_user_set", False)):
            # Full-frame VAE decoding is faster and avoids tile seams at the default 512px size.
            self.config.set("vae_tiling", False)
        self.tiling_check.setChecked(bool(self.config.get("vae_tiling", False)))
        self.tiling_check.toggled.connect(self.on_vae_tiling_changed)
        self.text_encoder_cpu_check = QCheckBox()
        self.register_text(self.text_encoder_cpu_check, "text_encoder_cpu", "setText")
        self.text_encoder_cpu_check.setChecked(bool(self.config.get("text_encoder_on_cpu", True)))
        advanced_layout.addWidget(self.offload_check)
        advanced_layout.addWidget(self.text_encoder_cpu_check)
        advanced_layout.addWidget(self.flash_check)
        advanced_layout.addWidget(self.tiling_check)
        self.advanced_settings_panel.hide()
        left_layout.addWidget(self.advanced_settings_panel)

        actions = QHBoxLayout()
        self.generate_btn = self.button("generate", "primary")
        self.generate_btn.clicked.connect(self.enqueue_generation)
        self.stop_btn = self.button("stop", "danger")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_generation)
        self.clear_btn = self.button("clear")
        self.clear_btn.clicked.connect(lambda: (self.prompt_edit.clear(), self.negative_edit.clear()))
        actions.addWidget(self.generate_btn, 2)
        actions.addWidget(self.stop_btn)
        actions.addWidget(self.clear_btn)
        left_layout.addLayout(actions)

        right = QFrame()
        right.setObjectName("panel")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(15, 15, 15, 15)
        right_layout.setSpacing(10)
        preview_header = QHBoxLayout()
        preview_header.addWidget(self.label("preview", "section"))
        preview_header.addStretch(1)
        self.queue_label = QLabel("0")
        self.queue_label.setObjectName("muted")
        preview_header.addWidget(self.queue_label)
        right_layout.addLayout(preview_header)
        self.preview_label = QLabel(self.t("preview_hint"))
        self.preview_label.setAlignment(Qt.AlignCenter)
        self.preview_label.setWordWrap(True)
        self.preview_label.setMinimumSize(360, 330)
        self.preview_label.setStyleSheet("background:#10151f;border:1px dashed #3b465b;border-radius:12px;color:#78849a;padding:20px;")
        right_layout.addWidget(self.preview_label, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        right_layout.addWidget(self.progress)
        self.progress_label = QLabel(self.t("status_idle"))
        self.progress_label.setObjectName("muted")
        right_layout.addWidget(self.progress_label)
        bottom = QHBoxLayout()
        self.open_output_btn = self.button("open_output")
        self.open_output_btn.clicked.connect(self.open_output_folder)
        self.log_toggle_btn = QPushButton("⌄  " + self.t("logs"))
        self.log_toggle_btn.clicked.connect(self.toggle_log)
        bottom.addWidget(self.open_output_btn)
        bottom.addStretch(1)
        bottom.addWidget(self.log_toggle_btn)
        right_layout.addLayout(bottom)
        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMaximumHeight(120)
        self.log_view.hide()
        right_layout.addWidget(self.log_view)
        columns.addWidget(left, 6)
        columns.addWidget(right, 5)
        layout.addLayout(columns, 1)
        return page

    def build_gallery_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.addWidget(self.label("gallery_title", "heading"))
        titles.addWidget(self.label("gallery_subtitle", "subheading"))
        header.addLayout(titles)
        header.addStretch(1)
        refresh = self.button("refresh")
        refresh.clicked.connect(self.load_gallery)
        header.addWidget(refresh)
        layout.addLayout(header)
        self.gallery_scroll = QScrollArea()
        self.gallery_scroll.setWidgetResizable(True)
        self.gallery_content = QWidget()
        self.gallery_grid = QGridLayout(self.gallery_content)
        self.gallery_grid.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.gallery_grid.setSpacing(13)
        self.gallery_scroll.setWidget(self.gallery_content)
        layout.addWidget(self.gallery_scroll, 1)
        return page

    def build_models_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self.label("models_title", "heading"))
        subtitle = self.label("models_subtitle", "subheading")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 6, 0)
        content_layout.setSpacing(10)

        registry_panel = QFrame()
        registry_panel.setObjectName("panel")
        registry_layout = QVBoxLayout(registry_panel)
        registry_layout.setContentsMargins(15, 13, 15, 13)
        registry_layout.setSpacing(8)
        header = QHBoxLayout()
        header.addWidget(self.label("model_registry", "section"))
        header.addStretch(1)
        self.model_count_label = QLabel()
        self.model_count_label.setObjectName("muted")
        header.addWidget(self.model_count_label)
        registry_layout.addLayout(header)

        self.model_list = QListWidget()
        self.model_list.setMinimumHeight(4 * 39 + 8)
        self.model_list.setMaximumHeight(4 * 39 + 8)
        self.model_list.currentRowChanged.connect(self.update_model_details)
        registry_layout.addWidget(self.model_list)

        self.model_detail_label = QLabel()
        self.model_detail_label.setObjectName("muted")
        self.model_detail_label.setWordWrap(True)
        registry_layout.addWidget(self.model_detail_label)

        model_actions = QHBoxLayout()
        self.add_model_btn = self.button("add_model", "primary")
        self.add_model_btn.clicked.connect(self.add_model_profile)
        self.edit_model_btn = self.button("edit_model")
        self.edit_model_btn.clicked.connect(self.edit_model_profile)
        self.remove_model_btn = self.button("remove_model", "danger")
        self.remove_model_btn.clicked.connect(self.remove_model_profile)
        self.default_model_btn = self.button("set_default")
        self.default_model_btn.clicked.connect(self.set_default_model)
        for btn in (self.add_model_btn, self.edit_model_btn, self.remove_model_btn, self.default_model_btn):
            model_actions.addWidget(btn)
        registry_layout.addLayout(model_actions)
        content_layout.addWidget(registry_panel)

        engine_panel = QFrame()
        engine_panel.setObjectName("panel")
        engine_layout = QVBoxLayout(engine_panel)
        engine_layout.setContentsMargins(15, 11, 15, 11)
        engine_layout.setSpacing(7)
        self.engine_toggle = QPushButton(self.t("engine_settings") + "  ▾")
        self.engine_toggle.setCheckable(True)
        self.engine_toggle.toggled.connect(self.toggle_engine_settings)
        engine_layout.addWidget(self.engine_toggle)
        self.engine_settings_body = QWidget()
        engine_body_layout = QVBoxLayout(self.engine_settings_body)
        engine_body_layout.setContentsMargins(0, 4, 0, 0)
        engine_body_layout.setSpacing(7)
        self.engine_row = self.add_path_row(
            engine_body_layout, "engine", "engine_path",
            "Executables (*.exe);;All files (*.*)"
        )
        download_row = QHBoxLayout()
        download_btn = self.button("engine_download")
        download_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(RELEASES_URL)))
        download_row.addWidget(download_btn)
        download_row.addStretch(1)
        engine_body_layout.addLayout(download_row)
        self.engine_settings_body.hide()
        engine_layout.addWidget(self.engine_settings_body)
        content_layout.addWidget(engine_panel)

        assistant_panel = QFrame()
        assistant_panel.setObjectName("panel")
        assistant_layout = QVBoxLayout(assistant_panel)
        assistant_layout.setContentsMargins(15, 11, 15, 11)
        assistant_layout.setSpacing(7)
        self.assistant_toggle = QPushButton(self.t("prompt_assistant") + "  ▾")
        self.assistant_toggle.setCheckable(True)
        self.assistant_toggle.toggled.connect(self.toggle_assistant_settings)
        assistant_layout.addWidget(self.assistant_toggle)

        self.assistant_settings_body = QWidget()
        assistant_body_layout = QVBoxLayout(self.assistant_settings_body)
        assistant_body_layout.setContentsMargins(0, 4, 0, 0)
        assistant_body_layout.setSpacing(8)
        note = self.label("prompt_assistant_note", "muted")
        note.setWordWrap(True)
        assistant_body_layout.addWidget(note)

        assistant_form = QFormLayout()
        self.ollama_url_edit = QLineEdit(str(self.config.get("ollama_url", "http://127.0.0.1:11434")))
        self.ollama_url_edit.textChanged.connect(lambda value: self.config.set("ollama_url", value.strip()))
        assistant_form.addRow(self.t("ollama_url"), self.ollama_url_edit)

        ollama_exe_holder = QWidget()
        ollama_exe_row = QHBoxLayout(ollama_exe_holder)
        ollama_exe_row.setContentsMargins(0, 0, 0, 0)
        self.ollama_exe_path_edit = QLineEdit(str(self.config.get("ollama_executable", "")))
        self.ollama_exe_path_edit.textChanged.connect(lambda value: self.config.set("ollama_executable", value.strip()))
        ollama_exe_browse = self.button("browse")
        ollama_exe_browse.clicked.connect(self.pick_ollama_executable)
        ollama_exe_row.addWidget(self.ollama_exe_path_edit, 1)
        ollama_exe_row.addWidget(ollama_exe_browse)
        assistant_form.addRow(self.t("ollama_executable"), ollama_exe_holder)

        self.ollama_model_edit = QLineEdit(str(self.config.get("ollama_prompt_model", "local-image-helper")))
        self.ollama_model_edit.textChanged.connect(lambda value: self.config.set("ollama_prompt_model", value.strip()))
        assistant_form.addRow(self.t("ollama_model"), self.ollama_model_edit)

        qwen_holder = QWidget()
        qwen_row = QHBoxLayout(qwen_holder)
        qwen_row.setContentsMargins(0, 0, 0, 0)
        self.ollama_qwen_path_edit = QLineEdit(str(self.config.get("ollama_qwen_path", self.first_qwen_path())))
        self.ollama_qwen_path_edit.textChanged.connect(lambda value: self.config.set("ollama_qwen_path", value.strip()))
        qwen_browse = self.button("browse")
        qwen_browse.clicked.connect(self.pick_ollama_qwen_file)
        qwen_row.addWidget(self.ollama_qwen_path_edit, 1)
        qwen_row.addWidget(qwen_browse)
        assistant_form.addRow(self.t("qwen_model_file"), qwen_holder)
        assistant_body_layout.addLayout(assistant_form)

        assistant_actions = QHBoxLayout()
        self.ollama_import_btn = self.button("import_qwen", "primary")
        self.ollama_import_btn.clicked.connect(self.import_qwen_to_ollama)
        self.ollama_test_btn = self.button("test_ollama")
        self.ollama_test_btn.clicked.connect(self.test_ollama_connection)
        assistant_actions.addWidget(self.ollama_import_btn)
        assistant_actions.addWidget(self.ollama_test_btn)
        assistant_actions.addStretch(1)
        assistant_body_layout.addLayout(assistant_actions)
        self.ollama_status_label = QLabel()
        self.ollama_status_label.setObjectName("muted")
        self.ollama_status_label.setWordWrap(True)
        assistant_body_layout.addWidget(self.ollama_status_label)
        self.assistant_settings_body.hide()
        assistant_layout.addWidget(self.assistant_settings_body)
        content_layout.addWidget(assistant_panel)
        content_layout.addStretch(1)

        scroll.setWidget(content)
        layout.addWidget(scroll, 1)
        self.refresh_model_combo()
        self.refresh_model_list()
        return page

    def toggle_engine_settings(self, expanded: bool) -> None:
        self.engine_settings_body.setVisible(expanded)
        self.engine_toggle.setText(self.t("engine_settings") + ("  ▴" if expanded else "  ▾"))

    def toggle_assistant_settings(self, expanded: bool) -> None:
        self.assistant_settings_body.setVisible(expanded)
        self.assistant_toggle.setText(self.t("prompt_assistant") + ("  ▴" if expanded else "  ▾"))

    def toggle_prompt_options(self, expanded: bool) -> None:
        self.prompt_options_panel.setVisible(expanded)
        self.prompt_options_btn.setText(
            self.t("more_prompt_options") + ("  ▴" if expanded else "  ▾")
        )

    def toggle_advanced_settings(self, expanded: bool) -> None:
        self.advanced_settings_panel.setVisible(expanded)
        self.advanced_settings_btn.setText(
            self.t("advanced_settings") + ("  ▴" if expanded else "  ▾")
        )

    def first_qwen_path(self) -> str:
        for profile in self.model_profiles:
            if profile.get("model_type") == Z_IMAGE and profile.get("text_encoder_path"):
                return str(profile["text_encoder_path"])
        return str(self.config.get("text_encoder_path", ""))

    def refresh_model_list(self) -> None:
        if not hasattr(self, "model_list"):
            return
        selected_id = self.selected_profile_id() if hasattr(self, "image_model_combo") else self.config.get("selected_image_model", "")
        self.model_list.blockSignals(True)
        self.model_list.clear()
        selected_row = 0

        # Keep four simple slots visible by default; additional profiles append below.
        visible_rows = max(4, len(self.model_profiles))
        for index in range(visible_rows):
            if index < len(self.model_profiles):
                profile = self.model_profiles[index]
                ready, _ = profile_ready(profile)
                family = "Z-Image" if profile.get("model_type") == Z_IMAGE else "SD checkpoint"
                status = self.t("model_ready") if ready else self.t("model_incomplete")
                marker = " ✓" if ready else " !"
                item = QListWidgetItem(f"{index + 1:02d}   {profile.get('name', 'Model')}   ·   {family}   ·   {status}{marker}")
                item.setData(Qt.UserRole, profile.get("id"))
                if profile.get("id") == selected_id:
                    selected_row = index
            else:
                item = QListWidgetItem(f"{index + 1:02d}   +   {self.t('empty_model_slot')}")
                item.setData(Qt.UserRole, None)
                item.setForeground(Qt.gray)
            self.model_list.addItem(item)

        self.model_list.setCurrentRow(selected_row)
        self.model_list.blockSignals(False)
        if hasattr(self, "model_count_label"):
            self.model_count_label.setText(self.t("models_count").format(count=len(self.model_profiles)))
        self.update_model_details()
        current = self.model_profile_from_list()
        has_profile = current is not None
        self.edit_model_btn.setEnabled(has_profile)
        self.remove_model_btn.setEnabled(has_profile)
        self.default_model_btn.setEnabled(has_profile)

    def update_model_details(self, _row: int = -1) -> None:
        if not hasattr(self, "model_detail_label"):
            return
        profile = self.model_profile_from_list()
        if not profile:
            self.model_detail_label.setText(self.t("empty_slot_hint"))
            return
        ready, errors = profile_ready(profile)
        default_marker = "  ·  " + self.t("default_model") if profile.get("id") == self.config.get("selected_image_model") else ""
        summary = f"{profile.get('name', '')}  ·  {'Ready' if ready else 'Setup required'}{default_marker}"
        if errors:
            summary += "  ·  " + "; ".join(errors)
        self.model_detail_label.setText(summary)

    def model_profile_from_list(self) -> dict[str, Any] | None:
        if not hasattr(self, "model_list"):
            return None
        item = self.model_list.currentItem()
        if not item:
            return None
        profile_id = item.data(Qt.UserRole)
        return next((p for p in self.model_profiles if p.get("id") == profile_id), None)

    def add_model_profile(self) -> None:
        dialog = ModelProfileDialog(self.language, parent=self)
        if dialog.exec() == QDialog.Accepted:
            profile = dialog.get_profile()
            if not profile.get("model_path"):
                QMessageBox.warning(self, self.t("notice"), self.t("models_missing"))
                return
            self.model_profiles.append(profile)
            save_model_profiles(self.config, self.model_profiles, profile["id"])
            self.refresh_model_combo(profile["id"])
            self.refresh_model_list()
            self.refresh_model_status()

    def edit_model_profile(self) -> None:
        current = self.model_profile_from_list()
        if not current:
            QMessageBox.information(self, self.t("notice"), self.t("select_model"))
            return
        dialog = ModelProfileDialog(self.language, current, self)
        if dialog.exec() == QDialog.Accepted:
            updated = dialog.get_profile()
            self.model_profiles = [updated if p.get("id") == current.get("id") else p for p in self.model_profiles]
            save_model_profiles(self.config, self.model_profiles)
            self.refresh_model_combo(updated["id"])
            self.refresh_model_list()
            self.refresh_model_status()

    def remove_model_profile(self) -> None:
        current = self.model_profile_from_list()
        if not current:
            QMessageBox.information(self, self.t("notice"), self.t("select_model"))
            return
        answer = QMessageBox.question(
            self, self.t("remove_model"), self.t("confirm_remove_model"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self.model_profiles = [p for p in self.model_profiles if p.get("id") != current.get("id")]
            if not self.model_profiles:
                fallback = make_profile("New Z-Image model", Z_IMAGE)
                self.model_profiles.append(fallback)
            new_default = self.model_profiles[0]["id"]
            save_model_profiles(self.config, self.model_profiles, new_default)
            self.refresh_model_combo(new_default)
            self.refresh_model_list()
            self.refresh_model_status()

    def set_default_model(self) -> None:
        profile = self.model_profile_from_list()
        if not profile:
            return
        self.config.set("selected_image_model", profile["id"])
        self.refresh_model_combo(profile["id"])
        self.refresh_model_list()

    def refresh_model_combo(self, selected_id: str | None = None) -> None:
        if not hasattr(self, "image_model_combo"):
            return
        current = selected_id or str(self.config.get("selected_image_model", ""))
        self.image_model_combo.blockSignals(True)
        self.image_model_combo.clear()
        for profile in self.model_profiles:
            ready, _ = profile_ready(profile)
            label = str(profile.get("name", "Model"))
            if not ready:
                label += "  (! setup)"
            self.image_model_combo.addItem(label, profile.get("id"))
        index = self.image_model_combo.findData(current)
        if index < 0 and self.image_model_combo.count():
            index = 0
        self.image_model_combo.setCurrentIndex(index)
        self.image_model_combo.blockSignals(False)
        if self.image_model_combo.currentData():
            self.config.set("selected_image_model", self.image_model_combo.currentData())
        if hasattr(self, "steps_spin"):
            self.on_image_model_changed(self.image_model_combo.currentIndex())

    def selected_profile_id(self) -> str:
        if hasattr(self, "image_model_combo") and self.image_model_combo.currentData():
            return str(self.image_model_combo.currentData())
        return str(self.config.get("selected_image_model", ""))

    def selected_profile(self) -> dict[str, Any] | None:
        profile_id = self.selected_profile_id()
        return next((p for p in self.model_profiles if p.get("id") == profile_id), None)

    def on_image_model_changed(self, index: int) -> None:
        profile = self.selected_profile()
        if not profile or not hasattr(self, "steps_spin"):
            return
        self.config.set("selected_image_model", profile.get("id"))
        self.steps_spin.setValue(int(profile.get("steps", 8)))
        self.cfg_spin.setValue(float(profile.get("cfg_scale", 1.0)))
        default_size = (512, 512)
        match = self.size_combo.findData(default_size)
        if match >= 0:
            self.size_combo.setCurrentIndex(match)
        self.refresh_model_status()

    def start_ollama_runtime(self) -> None:
        base_url = str(self.config.get("ollama_url", "http://127.0.0.1:11434"))
        executable = str(self.config.get("ollama_executable", ""))
        self.ollama_runtime = OllamaRuntimeManager(base_url, executable)
        try:
            status = self.ollama_runtime.acquire()
            if hasattr(self, "ollama_status_label"):
                messages = {
                    "started": self.t("ollama_starting_background"),
                    "starting": self.t("ollama_starting_background"),
                    "already-managed": self.t("ollama_background_ready"),
                    "already-running": self.t("ollama_already_running"),
                    "external-url": self.t("ollama_external_url"),
                }
                self.ollama_status_label.setText(messages.get(status, self.t("ollama_starting_background")))
        except Exception as exc:
            if hasattr(self, "ollama_status_label"):
                self.ollama_status_label.setText(self.t("ollama_auto_start_failed") + "\\n" + str(exc))
            return

        self.ollama_start_checks = 0
        self.ollama_status_timer = QTimer(self)
        self.ollama_status_timer.setInterval(1000)
        self.ollama_status_timer.timeout.connect(self.check_ollama_startup)
        self.ollama_status_timer.start()
        self.check_ollama_startup()

    def check_ollama_startup(self) -> None:
        if not self.ollama_runtime:
            return
        self.ollama_start_checks += 1
        if self.ollama_runtime.is_available():
            if hasattr(self, "ollama_status_label"):
                self.ollama_status_label.setText(self.t("ollama_background_ready"))
            if self.ollama_status_timer:
                self.ollama_status_timer.stop()
        elif self.ollama_start_checks >= 30:
            if hasattr(self, "ollama_status_label"):
                self.ollama_status_label.setText(self.t("ollama_auto_start_timeout"))
            if self.ollama_status_timer:
                self.ollama_status_timer.stop()

    def pick_ollama_executable(self) -> None:
        start = self.ollama_exe_path_edit.text().strip()
        if Path(start).is_file():
            start = str(Path(start).parent)
        path, _ = QFileDialog.getOpenFileName(
            self, self.t("browse"), start, "Ollama executable (ollama.exe);;All files (*.*)"
        )
        if path:
            self.ollama_exe_path_edit.setText(path)
            self.config.set("ollama_executable", path)

    def on_vae_tiling_changed(self, enabled: bool) -> None:
        self.config.set("vae_tiling", bool(enabled))
        self.config.set("vae_tiling_user_set", True)

    def start_ollama_runtime(self) -> None:
        base_url = str(self.config.get("ollama_url", "http://127.0.0.1:11434"))
        executable = str(self.config.get("ollama_executable", ""))
        self.ollama_runtime = OllamaRuntimeManager(base_url, executable)
        try:
            status = self.ollama_runtime.acquire()
            messages = {
                "started": self.t("ollama_starting_background"),
                "starting": self.t("ollama_starting_background"),
                "already-managed": self.t("ollama_background_ready"),
                "already-running": self.t("ollama_already_running"),
                "external-url": self.t("ollama_external_url"),
            }
            self.ollama_status_label.setText(messages.get(status, self.t("ollama_starting_background")))
        except Exception as exc:
            self.ollama_status_label.setText(self.t("ollama_auto_start_failed") + "\\n" + str(exc))
            return

        self.ollama_start_checks = 0
        self.ollama_status_timer = QTimer(self)
        self.ollama_status_timer.setInterval(1000)
        self.ollama_status_timer.timeout.connect(self.check_ollama_startup)
        self.ollama_status_timer.start()
        self.check_ollama_startup()

    def check_ollama_startup(self) -> None:
        if not self.ollama_runtime:
            return
        self.ollama_start_checks += 1
        if self.ollama_runtime.is_available():
            self.ollama_status_label.setText(self.t("ollama_background_ready"))
            if self.ollama_status_timer:
                self.ollama_status_timer.stop()
        elif self.ollama_start_checks >= 30:
            self.ollama_status_label.setText(self.t("ollama_auto_start_timeout"))
            if self.ollama_status_timer:
                self.ollama_status_timer.stop()

    def pick_ollama_executable(self) -> None:
        start = self.ollama_exe_path_edit.text().strip()
        if Path(start).is_file():
            start = str(Path(start).parent)
        path, _ = QFileDialog.getOpenFileName(
            self, self.t("browse"), start, "Ollama executable (ollama.exe);;All files (*.*)"
        )
        if path:
            self.ollama_exe_path_edit.setText(path)
            self.config.set("ollama_executable", path)

    def on_vae_tiling_changed(self, enabled: bool) -> None:
        self.config.set("vae_tiling", bool(enabled))
        self.config.set("vae_tiling_user_set", True)

    def pick_ollama_qwen_file(self) -> None:
        start = self.ollama_qwen_path_edit.text().strip()
        if Path(start).is_file():
            start = str(Path(start).parent)
        path, _ = QFileDialog.getOpenFileName(
            self, self.t("browse"), start, "GGUF model (*.gguf);;All files (*.*)"
        )
        if path:
            self.ollama_qwen_path_edit.setText(path)
            self.config.set("ollama_qwen_path", path)

    def import_qwen_to_ollama(self) -> None:
        path = self.ollama_qwen_path_edit.text().strip()
        name = self.ollama_model_edit.text().strip()
        if not path or not Path(path).is_file():
            QMessageBox.warning(self, self.t("notice"), "Select the existing Qwen GGUF file first.")
            return
        self.ollama_import_btn.setEnabled(False)
        self.ollama_status_label.setText(self.t("enhancing_prompt"))
        self.ollama_import_worker = OllamaImportWorker(
            path, name, self.ollama_exe_path_edit.text().strip()
        )
        self.ollama_import_worker.succeeded.connect(self.on_ollama_imported)
        self.ollama_import_worker.failed.connect(self.on_ollama_failed)
        self.ollama_import_worker.start()

    def on_ollama_imported(self, message: str) -> None:
        self.ollama_import_btn.setEnabled(True)
        self.ollama_status_label.setText(message)
        QMessageBox.information(self, self.t("success"), self.t("ollama_import_done") + "\n" + message)

    def on_ollama_failed(self, message: str) -> None:
        self.ollama_import_btn.setEnabled(True)
        self.ollama_status_label.setText(message)
        QMessageBox.warning(self, self.t("error"), self.t("ollama_import_failed") + "\n" + message)

    def test_ollama_connection(self) -> None:
        self.ollama_test_btn.setEnabled(False)
        self.ollama_status_label.setText("Checking local Ollama...")
        self.ollama_test_worker = OllamaTestWorker(
            self.ollama_url_edit.text().strip(), self.ollama_model_edit.text().strip()
        )
        self.ollama_test_worker.succeeded.connect(self.on_ollama_tested)
        self.ollama_test_worker.failed.connect(self.on_ollama_failed_test)
        self.ollama_test_worker.start()

    def on_ollama_tested(self, message: str) -> None:
        self.ollama_test_btn.setEnabled(True)
        self.ollama_status_label.setText(message)
        QMessageBox.information(self, self.t("success"), self.t("ollama_connection_ok") + "\n" + message)

    def on_ollama_failed_test(self, message: str) -> None:
        self.ollama_test_btn.setEnabled(True)
        self.ollama_status_label.setText(message)
        QMessageBox.warning(self, self.t("error"), message)

    def enhance_prompt(self) -> None:
        prompt = self.prompt_edit.toPlainText().strip()
        if not prompt:
            QMessageBox.information(self, self.t("notice"), self.t("prompt_required"))
            return
        url = self.ollama_url_edit.text().strip() if hasattr(self, "ollama_url_edit") else self.config.get("ollama_url", "http://127.0.0.1:11434")
        model = self.ollama_model_edit.text().strip() if hasattr(self, "ollama_model_edit") else self.config.get("ollama_prompt_model", "local-image-helper")
        if not model:
            QMessageBox.warning(self, self.t("notice"), self.t("ollama_model_missing"))
            return
        self.enhance_prompt_btn.setEnabled(False)
        self.progress_label.setText(self.t("enhancing_prompt"))
        context_length = int(self.config.get("ollama_num_ctx", OLLAMA_CONTEXT_LENGTH))
        self.prompt_worker = PromptEnhancerWorker(url, model, prompt, context_length)
        self.prompt_worker.succeeded.connect(self.on_prompt_enhanced)
        self.prompt_worker.failed.connect(self.on_prompt_enhance_failed)
        self.prompt_worker.start()

    def on_prompt_enhanced(self, result: str) -> None:
        self.enhance_prompt_btn.setEnabled(True)
        self.progress_label.setText(self.t("status_idle"))
        dialog = QMessageBox(self)
        dialog.setWindowTitle(self.t("prompt_enhanced_title"))
        dialog.setText(self.t("use_enhanced_prompt"))
        dialog.setDetailedText(result)
        dialog.setStandardButtons(QMessageBox.Yes | QMessageBox.No)
        dialog.setDefaultButton(QMessageBox.Yes)
        if dialog.exec() == QMessageBox.Yes:
            self.prompt_edit.setPlainText(result)

    def on_prompt_enhance_failed(self, message: str) -> None:
        self.enhance_prompt_btn.setEnabled(True)
        self.progress_label.setText(self.t("status_error"))
        QMessageBox.warning(self, self.t("error"), self.t("ollama_unavailable") + "\n" + message)

    def add_path_row(self, parent_layout: QVBoxLayout, label_key: str, config_key: str, file_filter: str) -> PathRow:
        parent_layout.addWidget(self.label(label_key, "section"))
        row = PathRow(str(self.config.get(config_key, "")), file_filter)
        row.edit.setPlaceholderText("Choose a local file...")
        row.edit.textChanged.connect(lambda value, k=config_key: self.config.set(k, value))
        row.edit.textChanged.connect(lambda _value: self.refresh_model_status())
        row.browse.setText(self.t("browse"))
        parent_layout.addWidget(row)
        return row

    def build_settings_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.label("settings", "heading"))
        panel = QFrame()
        panel.setObjectName("panel")
        form = QVBoxLayout(panel)
        form.setContentsMargins(18, 18, 18, 18)
        form.setSpacing(13)
        form.addWidget(self.label("language", "section"))
        self.language_combo = QComboBox()
        self.language_combo.addItem("فارسی", "fa")
        self.language_combo.addItem("English", "en")
        self.language_combo.setCurrentIndex(0 if self.language == "fa" else 1)
        self.language_combo.currentIndexChanged.connect(self.change_language)
        form.addWidget(self.language_combo)
        form.addWidget(self.label("output_folder", "section"))
        output_row = QHBoxLayout()
        self.output_edit = QLineEdit(str(self.config.get("output_dir", default_output_dir())))
        self.output_edit.textChanged.connect(lambda value: self.config.set("output_dir", value))
        output_browse = self.button("choose_folder")
        output_browse.clicked.connect(self.pick_output_folder)
        output_row.addWidget(self.output_edit, 1)
        output_row.addWidget(output_browse)
        form.addLayout(output_row)
        form.addWidget(self.label("about", "section"))
        about = self.label("about_text", "muted")
        about.setWordWrap(True)
        form.addWidget(about)
        layout.addWidget(panel)
        layout.addStretch(1)
        return page

    def set_page(self, index: int) -> None:
        self.current_page = index
        if hasattr(self, "stack"):
            self.stack.setCurrentIndex(index)
        keys = ("create", "gallery", "models", "settings")
        for key, btn in self.nav_buttons.items():
            btn.setProperty("selected", keys.index(key) == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    def refresh_texts(self) -> None:
        for widget, key, method in self.text_refs:
            try:
                getattr(widget, method)(self.t(key))
            except RuntimeError:
                continue
        self.language_btn.setText("🌐 EN" if self.language == "fa" else "🌐 فارسی")
        self.prompt_edit.setPlaceholderText(self.t("prompt_hint"))
        self.negative_edit.setPlaceholderText(self.t("negative_hint"))
        if hasattr(self, "log_toggle_btn"):
            self.log_toggle_btn.setText("⌄  " + self.t("logs"))
        if hasattr(self, "prompt_options_btn"):
            self.prompt_options_btn.setText(self.t("more_prompt_options") + ("  ▴" if self.prompt_options_btn.isChecked() else "  ▾"))
        if hasattr(self, "advanced_settings_btn"):
            self.advanced_settings_btn.setText(self.t("advanced_settings") + ("  ▴" if self.advanced_settings_btn.isChecked() else "  ▾"))
        if hasattr(self, "engine_toggle"):
            self.engine_toggle.setText(self.t("engine_settings") + ("  ▴" if self.engine_toggle.isChecked() else "  ▾"))
        if hasattr(self, "assistant_toggle"):
            self.assistant_toggle.setText(self.t("prompt_assistant") + ("  ▴" if self.assistant_toggle.isChecked() else "  ▾"))
        for row in (getattr(self, "engine_row", None),):
            if row is not None:
                row.browse.setText(self.t("browse"))
        if hasattr(self, "model_list"):
            self.refresh_model_list()
        self.refresh_model_status()
        self.update_queue_label()

    def apply_language_direction(self) -> None:
        direction = Qt.RightToLeft if self.language == "fa" else Qt.LeftToRight
        self.setLayoutDirection(direction)
        QApplication.instance().setLayoutDirection(direction)

    def toggle_language(self) -> None:
        self.language = "en" if self.language == "fa" else "fa"
        self.config.set("language", self.language)
        self.apply_language_direction()
        self.language_combo.setCurrentIndex(0 if self.language == "fa" else 1)
        self.refresh_texts()
        self.load_gallery()

    def change_language(self, index: int) -> None:
        if not hasattr(self, "language_combo"):
            return
        value = self.language_combo.currentData()
        if value and value != self.language:
            self.language = value
            self.config.set("language", value)
            self.apply_language_direction()
            self.refresh_texts()
            self.load_gallery()

    def refresh_model_status(self) -> None:
        if not hasattr(self, "engine_row"):
            return
        engine_ready = bool(self.engine_row.value()) and Path(self.engine_row.value()).is_file()
        profile = self.selected_profile() if hasattr(self, "image_model_combo") else None
        model_ready = False
        missing: list[str] = []
        if profile:
            model_ready, missing = profile_ready(profile)
        ready = engine_ready and model_ready
        if hasattr(self, "status_label"):
            self.status_label.setText(self.t("ready") if ready else self.t("not_ready"))
            self.status_label.setStyleSheet(
                "background:#21362e;color:#80dfb1;border-radius:10px;padding:6px 11px;"
                if ready else
                "background:#45351f;color:#f4c77c;border-radius:10px;padding:6px 11px;"
            )
        if hasattr(self, "model_detail_label"):
            self.update_model_details()

    def selected_size(self) -> tuple[int, int]:
        size = self.size_combo.currentData()
        return size if size else (512, 512)

    def create_job(self) -> dict[str, Any]:
        profile = self.selected_profile()
        if not profile:
            raise ValueError(self.t("select_model"))
        width, height = self.selected_size()
        seed_text = self.seed_edit.text().strip()
        try:
            seed = int(seed_text)
        except ValueError:
            seed = -1
        output_dir = Path(self.output_edit.text().strip() or str(default_output_dir())).expanduser()
        output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        output_path = output_dir / f"image_{stamp}.png"
        is_z_image = profile.get("model_type") == Z_IMAGE
        options = GenerationOptions(
            prompt=self.prompt_edit.toPlainText(),
            negative_prompt=self.negative_edit.toPlainText(),
            diffusion_model=str(profile.get("model_path", "")) if is_z_image else "",
            text_encoder=str(profile.get("text_encoder_path", "")) if is_z_image else "",
            vae=str(profile.get("vae_path", "")),
            output_path=str(output_path),
            width=width,
            height=height,
            steps=self.steps_spin.value(),
            cfg_scale=self.cfg_spin.value(),
            seed=seed,
            offload_to_cpu=self.offload_check.isChecked(),
            text_encoder_on_cpu=self.text_encoder_cpu_check.isChecked(),
            flash_attention=self.flash_check.isChecked(),
            vae_tiling=self.tiling_check.isChecked(),
            model_type=str(profile.get("model_type", Z_IMAGE)),
            checkpoint_path=str(profile.get("model_path", "")) if not is_z_image else "",
            sampling_method=str(profile.get("sampling_method", "euler")),
        )
        return {
            "options": options,
            "engine": self.engine_row.value(),
            "model_id": profile.get("id"),
            "model_name": profile.get("name"),
        }

    def enqueue_generation(self) -> None:
        job = self.create_job()
        options: GenerationOptions = job["options"]
        errors = validate_generation(options, job["engine"])
        if errors:
            QMessageBox.warning(self, self.t("notice"), "\n".join(errors) + "\n\n" + self.t("warning_models"))
            return
        self.queue.append(job)
        self.config.data.update({
            "width": options.width, "height": options.height, "steps": options.steps,
            "cfg_scale": options.cfg_scale, "seed": options.seed,
            "offload_to_cpu": options.offload_to_cpu, "text_encoder_on_cpu": options.text_encoder_on_cpu,
            "flash_attention": options.flash_attention,
            "vae_tiling": options.vae_tiling,
        })
        self.config.save()
        self.log_view.appendPlainText(self.t("queued_msg"))
        self.update_queue_label()
        if self.process.state() != QProcess.Running:
            self.start_next_job()

    def start_next_job(self) -> None:
        if not self.queue:
            self.current_job = None
            self.generate_btn.setEnabled(True)
            self.stop_btn.setEnabled(False)
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            self.progress_label.setText(self.t("status_idle"))
            self.update_queue_label()
            return
        self.current_job = self.queue.popleft()
        self.stop_requested = False
        options: GenerationOptions = self.current_job["options"]
        args = build_command(options)
        engine_path = self.current_job["engine"]
        self.log_view.appendPlainText(
            "\n> [" + str(self.current_job.get("model_name", "Image model")) + "] "
            + Path(engine_path).name + " " + " ".join(args)
        )
        # Keep Generate enabled while processing so the user can queue another prompt.
        self.generate_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.progress.setRange(0, 0)
        self.progress_label.setText(self.t("working"))
        self.preview_label.setText(self.t("working"))
        self.process.setWorkingDirectory(str(Path(engine_path).parent))
        self.process.start(engine_path, args)
        self.update_queue_label()

    def read_stdout(self) -> None:
        data = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        if data.strip():
            self.log_view.appendPlainText(data.rstrip())

    def read_stderr(self) -> None:
        data = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
        if data.strip():
            self.log_view.appendPlainText(data.rstrip())

    def process_finished(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        self.read_stdout()
        self.read_stderr()
        job = self.current_job
        if job:
            options: GenerationOptions = job["options"]
            output = Path(options.output_path)
            if self.stop_requested:
                self.progress_label.setText(self.t("status_idle"))
            elif exit_code == 0 and output.is_file() and output.stat().st_size > 0:
                self.history.add(
                    str(output), options.prompt, options.negative_prompt,
                    options.width, options.height, options.seed,
                    str(job.get("model_id", "")), str(job.get("model_name", "")),
                )
                self.show_preview(output)
                self.progress_label.setText(self.t("status_done"))
                self.log_view.appendPlainText(self.t("generation_done"))
                self.load_gallery()
            else:
                self.progress_label.setText(self.t("status_error"))
                self.log_view.appendPlainText(self.t("generation_failed"))
                QMessageBox.warning(self, self.t("error"), self.t("generation_failed"))
        self.current_job = None
        self.progress.setRange(0, 100)
        self.progress.setValue(100 if exit_code == 0 and not self.stop_requested else 0)
        self.stop_btn.setEnabled(False)
        self.generate_btn.setEnabled(True)
        if self.queue:
            self.start_next_job()
        else:
            self.update_queue_label()

    def process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.FailedToStart:
            self.log_view.appendPlainText(self.t("engine_not_found"))
            self.progress_label.setText(self.t("status_error"))
            self.stop_btn.setEnabled(False)
            self.generate_btn.setEnabled(True)
            self.current_job = None
            self.progress.setRange(0, 100)
            self.progress.setValue(0)

    def stop_generation(self) -> None:
        self.queue.clear()
        self.stop_requested = True
        if self.process.state() != QProcess.NotRunning:
            self.process.kill()
        else:
            self.current_job = None
            self.stop_btn.setEnabled(False)
            self.generate_btn.setEnabled(True)
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
        self.log_view.appendPlainText(self.t("stopped"))
        self.update_queue_label()

    def update_queue_label(self) -> None:
        if hasattr(self, "queue_label"):
            count = len(self.queue) + (1 if self.current_job else 0)
            self.queue_label.setText(f"{self.t('queued')}: {count}")

    def show_preview(self, path: Path) -> None:
        pixmap = QPixmap(str(path))
        if not pixmap.isNull():
            self.preview_label.setPixmap(pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
            self.preview_label.setText("")

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self.current_job is None and hasattr(self, "preview_label"):
            recent = self.history.list_recent(1)
            if recent:
                pixmap = QPixmap(recent[0]["image_path"])
                if not pixmap.isNull():
                    self.preview_label.setPixmap(pixmap.scaled(self.preview_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def load_gallery(self) -> None:
        if not hasattr(self, "gallery_grid"):
            return
        while self.gallery_grid.count():
            item = self.gallery_grid.takeAt(0)
            widget = item.widget()
            if widget:
                widget.deleteLater()
        records = self.history.list_recent()
        if not records:
            empty = QLabel(self.t("empty_gallery"))
            empty.setObjectName("muted")
            empty.setAlignment(Qt.AlignCenter)
            self.gallery_grid.addWidget(empty, 0, 0)
            return
        columns = 3
        for index, record in enumerate(records):
            card = ImageCard(record, self.language)
            card.use_btn.clicked.connect(lambda checked=False, prompt=record.get("prompt", ""): self.use_prompt(prompt))
            card.delete_btn.clicked.connect(lambda checked=False, item=record: self.delete_image(item))
            self.gallery_grid.addWidget(card, index // columns, index % columns)

    def use_prompt(self, prompt: str) -> None:
        self.prompt_edit.setPlainText(prompt)
        self.set_page(0)

    def delete_image(self, record: dict[str, Any]) -> None:
        answer = QMessageBox.question(
            self, self.t("delete"), self.t("confirm_delete"),
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            path = Path(record["image_path"])
            self.history.delete(str(path))
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                QMessageBox.warning(self, self.t("error"), str(exc))
            self.load_gallery()

    def toggle_log(self) -> None:
        self.log_view.setVisible(not self.log_view.isVisible())

    def open_output_folder(self) -> None:
        path = Path(self.output_edit.text().strip() or str(default_output_dir())).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def pick_output_folder(self) -> None:
        start = self.output_edit.text().strip() or str(default_output_dir())
        path = QFileDialog.getExistingDirectory(self, self.t("select_output"), start)
        if path:
            self.output_edit.setText(path)
            self.config.set("output_dir", path)

    def closeEvent(self, event: Any) -> None:
        if self.process.state() != QProcess.NotRunning:
            self.process.kill()
        if self.ollama_status_timer:
            self.ollama_status_timer.stop()
        if self.ollama_runtime:
            try:
                self.ollama_runtime.release()
            except Exception:
                pass
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("Daniyal Local Image Creator")
    app.setOrganizationName("Daniyal")
    app.setFont(QFont("Segoe UI", 10))
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
