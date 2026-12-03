from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

APP_NAME = "Daniyal Local Image Creator"


def user_data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    path = base / "DaniyalLocalImageCreator"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_output_dir() -> Path:
    pictures = Path.home() / "Pictures"
    path = pictures / "LocalImageCreator"
    path.mkdir(parents=True, exist_ok=True)
    return path


DEFAULT_CONFIG: dict[str, Any] = {
    "language": "fa", "engine_path": "", "diffusion_path": "",
    "text_encoder_path": "", "vae_path": "", "output_dir": str(default_output_dir()),
    "width": 512, "height": 512, "steps": 8, "cfg_scale": 1.0, "seed": -1,
    "offload_to_cpu": True, "flash_attention": True, "vae_tiling": False,
}


class ConfigStore:
    def __init__(self) -> None:
        self.path = user_data_dir() / "settings.json"
        self.data = dict(DEFAULT_CONFIG)
        self.load()

    def load(self) -> dict[str, Any]:
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data.update(loaded)
            except (OSError, json.JSONDecodeError):
                pass
        return self.data

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.data, indent=2, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.path)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value
        self.save()

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)
