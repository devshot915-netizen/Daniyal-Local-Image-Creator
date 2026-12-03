# Daniyal Local Image Creator

**Current app version: 0.2.4**

A bilingual (Persian / English), local-first Windows desktop application for image generation with **stable-diffusion.cpp**.

The app now supports a multi-model library, model selection on the Create page, and an optional local Ollama prompt assistant.

> The repository contains application code only. Model weights and engine binaries are not bundled.

## v0.2.4 features

- Dark bilingual desktop UI with Persian RTL and English LTR.
- Simplified model manager: four visible model slots by default, with an Add Model action for more.
- Unlimited local image model profiles: add, edit, remove, and set a default.
- Select the active image model directly on the Create page.
- Z-Image Turbo profile with separate diffusion GGUF, Qwen text encoder, and VAE paths.
- Stable Diffusion 1.x / 2.x single-checkpoint profile with optional VAE override.
- Model-specific CLI arguments and sampling defaults.
- Local Qwen prompt enhancement through Ollama's HTTP API, with a conservative 4096-token context setting for lower-memory PCs.
- Optional CPU execution for the Z-Image Qwen text encoder to reduce peak GPU memory use on 4 GB cards.
- Automatically starts local Ollama in a hidden background process on app launch and stops it after the last Daniyal app closes, only when this app started it.
- Shared process leases allow other Daniyal apps using the same runtime manager to keep Ollama alive until the last app closes.
- VAE tiling is disabled by default for 512px generation to avoid overlapped tile work; it remains available as a manual low-memory option.
- Automatically starts local Ollama in a hidden background process when the app opens and stops it after the last Daniyal client closes (only when the app started it).
- Shared process leases allow Daniyal Image Creator and LORE Chat to use one Ollama server without closing it while the other app remains open.
- VAE tiling is off by default for 512px generation to avoid overlapped tile work; it remains available as a manual low-memory option.
- Import the existing local Qwen GGUF into Ollama from the app.
- Per-image history records the model profile used.
- Queue, stop generation, image preview, local gallery, and SQLite history.
- All model weights remain outside GitHub.

## Supported model profiles

### Z-Image Turbo

Required:
- Diffusion model: **z_image_turbo-Q3_K.gguf**
- Text encoder: **Qwen3-4B-Instruct-2507-Q4_K_M.gguf**
- VAE: **ae.safetensors**

### Stable Diffusion checkpoint

The app supports stable-diffusion.cpp single-file checkpoints for SD 1.x / 2.x using the -m / --model option. A VAE override is optional when the checkpoint already contains a matching VAE. Model files must match the selected architecture and checkpoint requirements.

The model library is not limited to four items. Add as many profiles as you need, provided the installed sd-cli.exe supports their architecture.

Official compatibility references:
- [stable-diffusion.cpp supported models](https://github.com/leejet/stable-diffusion.cpp/blob/master/README.md)
- [SD 1.x / 2.x / SDXL single-file checkpoints](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/sd.md)
- [Z-Image model components and CLI](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/models/z_image.md)

## Local prompt assistant (optional)

The Prompt Assistant uses an Ollama model on this computer to rewrite a rough description into a clearer general-purpose, non-explicit image prompt.

You can use either the regular Windows installer or the standalone portable ZIP:

- **Portable ZIP:** download the standard `ollama-windows-amd64.zip` from the [official Ollama releases](https://github.com/ollama/ollama/releases/latest) and extract it. Do not use the MLX ZIP for a standard NVIDIA Windows setup.
- Set the `ollama.exe` path once in **Models & Engine → Prompt Assistant**. The app launches Ollama silently when it opens and releases it after the last Daniyal app closes. If Ollama was already running outside the app, it is left alone rather than being terminated unexpectedly.
- To run Ollama only while you need it, open PowerShell in the extracted folder and run:

      .\ollama.exe serve

  Keep that terminal open while using the app. Press `Ctrl+C` in that terminal to stop the server. This does not install Ollama as an always-running Windows background app.
1. Keep the existing Qwen GGUF from the Z-Image setup; do not download another copy.
2. In the app, open **Models & Engine** and expand **Prompt Assistant**.
3. Confirm the local URL is **http://127.0.0.1:11434**.
4. Set the model name to **local-image-helper** (or the exact name shown by `ollama list`).
5. If the model is already listed in Ollama, skip **Import Qwen into Ollama**. Otherwise, the app can look for a portable `Ollama/ollama.exe` folder near the app, or use an installed Ollama CLI.
6. Click **Test Ollama connection**. This performs a small real chat request using a 4096-token context, not just a server ping.
7. Return to **Create** and click **Enhance prompt with AI**.

The assistant calls only the local Ollama API at http://127.0.0.1:11434 by default. It does not use a cloud model or transmit prompts to an external service. Requests use a 4096-token context by default to avoid the oversized KV-cache allocation encountered on lower-memory PCs.

Official Ollama references:
- [Ollama for Windows](https://ollama.com/download/windows)
- [Importing GGUF models](https://github.com/ollama/ollama/blob/main/docs/import.mdx)
- [Local API](https://github.com/ollama/ollama/blob/main/docs/api/introduction.mdx)

## Engine setup

1. Download a Windows CUDA 12 build from the [official stable-diffusion.cpp releases](https://github.com/leejet/stable-diffusion.cpp/releases/latest).
2. Extract it and keep the required CUDA runtime DLLs beside sd-cli.exe.
3. Open **Models & Engine** and select sd-cli.exe.
4. Add or edit a model profile and select its model component files.
5. Return to **Create**, select the active image model, enter a prompt, and generate.

The current engine CLI deprecates --diffusion-fa; this app uses the replacement syntax --flash-attn off,diffusion=on.

## Windows install

Requirements: Windows 10/11, Python 3.10+, and enough free RAM / disk for the model files and outputs.

1. Download this repository ZIP from GitHub and extract it.
2. Run install.bat once.
3. Run start.bat.
4. Configure the engine and model profiles in **Models & Engine**.

To package a folder build with PyInstaller, run build_exe.bat after installation.

## Local storage

- Settings and model registry: %LOCALAPPDATA%/DaniyalLocalImageCreator/settings.json
- Generation history: %LOCALAPPDATA%/DaniyalLocalImageCreator/history.sqlite3
- Generated images: by default %USERPROFILE%/Pictures/LocalImageCreator

Model files and generated images are not uploaded to GitHub. All core image generation uses the selected local engine.

## Hardware note

On a GTX 1650-class 4 GB GPU with 16 GB RAM, begin with 512×512, CPU weight offload, and the Z-Image text encoder on CPU to reserve VRAM for diffusion. Keep the 8-step Z-Image Turbo schedule and original model weights; do not lower resolution or steps just for speed. VAE tiling is off by default at 512×512 because overlapping tiles can add work and may affect output; enable it only if a VAE memory error requires it. Flash Attention is enabled for the diffusion module, but its speed effect depends on GPU architecture, driver, and model. SDXL and larger architectures are not recommended as the first additional model for this hardware.

## Tests

Run:

    python -m unittest discover -s tests -v

The tests cover model registry migration, profile validation, and command generation. A Windows GUI/GPU test is still required on the target PC after updating.

## License

MIT for this repository's original code. Upstream engines and model files retain their own licenses and terms.
