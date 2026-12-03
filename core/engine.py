from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class GenerationOptions:
    prompt: str
    negative_prompt: str
    diffusion_model: str
    text_encoder: str
    vae: str
    output_path: str
    width: int = 512
    height: int = 512
    steps: int = 8
    cfg_scale: float = 1.0
    seed: int = -1
    offload_to_cpu: bool = True
    flash_attention: bool = True
    vae_tiling: bool = True


def validate_generation(options: GenerationOptions, engine_path: str) -> list[str]:
    errors: list[str] = []
    if not engine_path or not Path(engine_path).is_file():
        errors.append("Select a valid stable-diffusion.cpp executable (sd-cli.exe or sd.exe).")
    if not options.prompt.strip():
        errors.append("Enter a prompt before generating.")
    for label, value in (("Diffusion model", options.diffusion_model),
                         ("Qwen text encoder", options.text_encoder), ("VAE", options.vae)):
        if not value or not Path(value).is_file():
            errors.append(f"Select a valid {label} file.")
    if options.width < 256 or options.height < 256:
        errors.append("Image width and height must be at least 256 pixels.")
    if options.width % 16 or options.height % 16:
        errors.append("Z-Image width and height must be multiples of 16.")
    if not 1 <= options.steps <= 100:
        errors.append("Steps must be between 1 and 100.")
    if options.seed < -1:
        errors.append("Seed must be -1 (random) or a non-negative integer.")
    if not options.output_path:
        errors.append("Choose an output path.")
    return errors


def build_command(options: GenerationOptions) -> list[str]:
    """Build arguments for the documented stable-diffusion.cpp Z-Image CLI."""
    args = [
        "--diffusion-model", str(Path(options.diffusion_model)),
        "--vae", str(Path(options.vae)), "--llm", str(Path(options.text_encoder)),
        "-p", options.prompt.strip(), "-n", options.negative_prompt.strip(),
        "--cfg-scale", str(options.cfg_scale), "--steps", str(options.steps),
        "--seed", str(options.seed), "-H", str(options.height), "-W", str(options.width),
        "-o", str(Path(options.output_path)),
    ]
    if options.offload_to_cpu:
        args.append("--offload-to-cpu")
    if options.flash_attention:
        # Supported compatibility flag for the diffusion model's Flash Attention.
        # The newer --flash-attn option expects an explicit backend assignment,
        # not the value "auto".
        args.append("--diffusion-fa")
    if options.vae_tiling:
        args.append("--vae-tiling")
    # Capture detailed engine diagnostics in the app's log panel.
    args.append("-v")
    return args


def find_engine_candidates(root: Path) -> Sequence[Path]:
    names = ("sd-cli.exe", "sd.exe", "sd-cli", "sd")
    candidates: list[Path] = []
    for name in names:
        candidates.extend(root.rglob(name))
    return candidates
