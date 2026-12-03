from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4


Z_IMAGE = "z_image"
SD_CHECKPOINT = "sd_checkpoint"


def make_profile(
    name: str,
    model_type: str,
    model_path: str = "",
    text_encoder_path: str = "",
    vae_path: str = "",
    steps: int | None = None,
    cfg_scale: float | None = None,
) -> dict[str, Any]:
    if model_type not in (Z_IMAGE, SD_CHECKPOINT):
        raise ValueError(f"Unsupported model type: {model_type}")
    defaults = {
        Z_IMAGE: {"steps": 8, "cfg_scale": 1.0, "sampling_method": "euler"},
        SD_CHECKPOINT: {"steps": 20, "cfg_scale": 7.0, "sampling_method": "euler_a"},
    }[model_type]
    return {
        "id": uuid4().hex,
        "name": name.strip() or "New model",
        "model_type": model_type,
        "model_path": model_path.strip(),
        "text_encoder_path": text_encoder_path.strip(),
        "vae_path": vae_path.strip(),
        "steps": int(steps if steps is not None else defaults["steps"]),
        "cfg_scale": float(cfg_scale if cfg_scale is not None else defaults["cfg_scale"]),
        "sampling_method": defaults["sampling_method"],
    }


def migrate_model_profiles(config: Any) -> list[dict[str, Any]]:
    """Create a model registry from legacy single-model settings without losing paths."""
    profiles = config.get("image_models", None)
    if isinstance(profiles, list) and profiles:
        return profiles

    legacy_diffusion = str(config.get("diffusion_path", "") or "")
    legacy_encoder = str(config.get("text_encoder_path", "") or "")
    legacy_vae = str(config.get("vae_path", "") or "")
    profile = {
        "id": "z_image_turbo",
        "name": "Z-Image Turbo",
        "model_type": Z_IMAGE,
        "model_path": legacy_diffusion,
        "text_encoder_path": legacy_encoder,
        "vae_path": legacy_vae,
        "steps": int(config.get("steps", 8)),
        "cfg_scale": float(config.get("cfg_scale", 1.0)),
        "sampling_method": "euler",
    }
    profiles = [profile]
    config.set("image_models", profiles)
    config.set("selected_image_model", profile["id"])
    return profiles


def save_model_profiles(config: Any, profiles: list[dict[str, Any]], selected_id: str | None = None) -> None:
    if not profiles:
        raise ValueError("At least one image model profile is required.")
    ids = [str(profile.get("id", "")) for profile in profiles]
    if any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError("Model profile IDs must be unique and non-empty.")
    config.set("image_models", profiles)
    if selected_id and selected_id in ids:
        config.set("selected_image_model", selected_id)
    elif config.get("selected_image_model") not in ids:
        config.set("selected_image_model", ids[0])


def profile_ready(profile: dict[str, Any]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    model_type = profile.get("model_type")
    model_path = str(profile.get("model_path", "") or "")
    if not model_path or not Path(model_path).is_file():
        errors.append("Select a valid image model/checkpoint file.")
    if model_type == Z_IMAGE:
        encoder = str(profile.get("text_encoder_path", "") or "")
        vae = str(profile.get("vae_path", "") or "")
        if not encoder or not Path(encoder).is_file():
            errors.append("Select a valid Qwen text encoder file.")
        if not vae or not Path(vae).is_file():
            errors.append("Select a valid VAE file.")
    elif model_type == SD_CHECKPOINT:
        vae = str(profile.get("vae_path", "") or "")
        if vae and not Path(vae).is_file():
            errors.append("The selected VAE file does not exist.")
    else:
        errors.append(f"Unsupported model type: {model_type}")
    return not errors, errors
