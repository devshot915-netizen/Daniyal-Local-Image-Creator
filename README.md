# Daniyal Local Image Creator

A bilingual (Persian / English), local-first Windows desktop application for generating images with **Z-Image Turbo** through the upstream **stable-diffusion.cpp** engine.

> This repository contains the desktop UI and integration code. Model weights and the upstream engine executable are intentionally not bundled.

## What is included in v0.1.0

- Clean dark desktop interface with Persian and English language switching.
- Local file pickers for the diffusion GGUF, Qwen GGUF text encoder, VAE safetensors, and `sd-cli.exe` / `sd.exe`.
- Z-Image command construction with prompt, negative prompt, resolution, steps, CFG scale, seed, CPU offload, Flash Attention, and VAE tiling.
- Asynchronous generation using `QProcess`, so the UI remains responsive.
- Generation queue, stop action, engine log, output folder, image preview, local gallery, and SQLite history.
- Local settings stored under the user's application data folder.

## Required local assets

| Component | Suggested file |
|---|---|
| Diffusion model | `z_image_turbo-Q3_K.gguf` |
| Text encoder | `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` |
| VAE | `ae.safetensors` |
| Engine | `sd-cli.exe` from a Windows stable-diffusion.cpp release |

Keep these files on your own computer. Do not commit model weights or engine binaries to this Git repository. The app allows you to choose their actual locations, so they do not have to live inside the project folder.

### Engine setup

1. Open the [official stable-diffusion.cpp releases](https://github.com/leejet/stable-diffusion.cpp/releases/latest).
2. Download and extract a Windows x64 build. On NVIDIA systems, select a CUDA 12 x64 build when compatible with the installed NVIDIA driver. A CPU build is a fallback but will be considerably slower.
3. In the app, open **Models & Engine** and select `sd-cli.exe` (or `sd.exe` for older builds).
4. Select the three model files listed above and press **Check files**.

The app currently targets the documented stable-diffusion.cpp Z-Image CLI interface. Because upstream CLI options can change, if generation reports an unknown argument, compare your engine version with the upstream Z-Image guide and update the app's command adapter accordingly.

## Install on Windows

Requirements: Windows 10/11, Python 3.10 or newer, and enough free RAM / disk for your models and generated images.

1. Download this repository as a ZIP and extract it.
2. Double-click `install.bat` once. It creates a local virtual environment and installs PySide6.
3. Double-click `start.bat` to run the app.
4. Configure the engine and model file paths in **Models & Engine**.
5. Enter a prompt and press **Generate image**.

To build a Windows application folder with PyInstaller, run `build_exe.bat` after installation. The first release is distributed as source; a signed standalone installer is not included in this repository yet.

## Run from a terminal

```powershell
py -3 -m venv .venv
.venv\\Scripts\\activate
python -m pip install -r requirements.txt
python main.py
```

## Tests

```powershell
python -m unittest discover -s tests -v
```

## Local storage

- App settings: `%LOCALAPPDATA%\\DaniyalLocalImageCreator\\settings.json`
- Generation history: `%LOCALAPPDATA%\\DaniyalLocalImageCreator\\history.sqlite3`
- Generated images: by default `%USERPROFILE%\\Pictures\\LocalImageCreator`

All prompts and image-generation requests are sent only to the engine executable that you selected on your own computer. The app does not contain cloud API calls, analytics, accounts, or telemetry.

## Hardware note

Z-Image Turbo Q3 with CPU offload is a low-VRAM configuration, not a guarantee of fast generation. On a 4 GB GPU with 16 GB system RAM, start with 512×512 and the default 8 steps. Larger dimensions may require more time and memory or may fail depending on the exact GPU, driver, and engine build.

## Project status

**v0.1.0 — first functional source release.** The command builder and validation tests pass. The GUI still needs a real Windows smoke test with the user's exact engine build and model files before a tested installer can be claimed.

## License

MIT for this repository's original code. The upstream engine and downloaded model files retain their own licenses and terms.
