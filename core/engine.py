from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .model_registry import SD_CHECKPOINT, Z_IMAGE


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
    text_encoder_on_cpu: bool = True
    flash_attention: bool = True
    vae_tiling: bool = True
    model_type: str = Z_IMAGE
    checkpoint_path: str = ""
    sampling_method: str = "euler"


def validate_generation(options: GenerationOptions, engine_path: str) -> list[str]:
    errors: list[str] = []
    if not engine_path or not Path(engine_path).is_file():
        errors.append("Select a valid stable-diffusion.cpp executable (sd-cli.exe or sd.exe).")
    if not options.prompt.strip():
        errors.append("Enter a prompt before generating.")

    if options.model_type == Z_IMAGE:
        required = (
            ("Z-Image diffusion model", options.diffusion_model),
            ("Qwen text encoder", options.text_encoder),
            ("VAE", options.vae),
        )
    elif options.model_type == SD_CHECKPOINT:
        required = (("Stable Diffusion checkpoint", options.checkpoint_path),)
        if options.vae:
            required += (("VAE", options.vae),)
    else:
        errors.append(f"Unsupported image model type: {options.model_type}")
        required = ()

    for label, value in required:
        if not value or not Path(value).is_file():
            errors.append(f"Select a valid {label} file.")

    if options.width < 256 or options.height < 256:
        errors.append("Image width and height must be at least 256 pixels.")
    multiple = 16 if options.model_type == Z_IMAGE else 8
    if options.width % multiple or options.height % multiple:
        errors.append(f"Image width and height must be multiples of {multiple} for this model.")
    if not 1 <= options.steps <= 100:
        errors.append("Steps must be between 1 and 100.")
    if options.seed < -1:
        errors.append("Seed must be -1 (random) or a non-negative integer.")
    if not options.output_path:
        errors.append("Choose an output path.")
    return errors


def build_command(options: GenerationOptions) -> list[str]:
    """Build arguments for the selected stable-diffusion.cpp model family."""
    args: list[str] = []

    if options.model_type == Z_IMAGE:
        args.extend([
            "--diffusion-model", str(Path(options.diffusion_model)),
            "--vae", str(Path(options.vae)),
            "--llm", str(Path(options.text_encoder)),
        ])
    elif options.model_type == SD_CHECKPOINT:
        args.extend(["-m", str(Path(options.checkpoint_path))])
        if options.vae:
            args.extend(["--vae", str(Path(options.vae))])
    else:
        raise ValueError(f"Unsupported image model type: {options.model_type}")

    args.extend([
        "-p", options.prompt.strip(),
        "-n", options.negative_prompt.strip(),
        "--cfg-scale", str(options.cfg_scale),
        "--steps", str(options.steps),
        "--seed", str(options.seed),
        "-H", str(options.height),
        "-W", str(options.width),
        "-o", str(Path(options.output_path)),
    ])
    if options.sampling_method:
        args.extend(["--sampling-method", options.sampling_method])
    if options.offload_to_cpu:
        args.append("--offload-to-cpu")
    if options.model_type == Z_IMAGE and options.text_encoder_on_cpu:
        # Keep Qwen text-encoder runtime off the GPU on low-VRAM devices.
        args.append("--clip-on-cpu")
    if options.flash_attention:
        # The current upstream CLI deprecates --diffusion-fa in favor of this assignment.
        args.extend(["--flash-attn", "off,diffusion=on"])
    if options.vae_tiling:
        args.append("--vae-tiling")
    args.append("-v")
    return args


def find_engine_candidates(root: Path) -> Sequence[Path]:
    names = ("sd-cli.exe", "sd.exe", "sd-cli", "sd")
    candidates: list[Path] = []
    for name in names:
        candidates.extend(root.rglob(name))
    return candidates
