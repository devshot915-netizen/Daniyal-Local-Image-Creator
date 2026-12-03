import tempfile
import unittest
from pathlib import Path

from core.config import ConfigStore
from core.model_registry import SD_CHECKPOINT, Z_IMAGE, make_profile, migrate_model_profiles, profile_ready, save_model_profiles


class FakeConfig:
    def __init__(self, values=None):
        self.data = dict(values or {})

    def get(self, key, default=None):
        return self.data.get(key, default)

    def set(self, key, value):
        self.data[key] = value


class ModelRegistryTests(unittest.TestCase):
    def test_legacy_settings_are_migrated_without_losing_paths(self):
        config = FakeConfig({
            "diffusion_path": "D:/models/z-image.gguf",
            "text_encoder_path": "D:/models/qwen.gguf",
            "vae_path": "D:/models/ae.safetensors",
        })
        profiles = migrate_model_profiles(config)
        self.assertEqual(len(profiles), 1)
        self.assertEqual(profiles[0]["model_type"], Z_IMAGE)
        self.assertEqual(profiles[0]["model_path"], "D:/models/z-image.gguf")
        self.assertEqual(profiles[0]["text_encoder_path"], "D:/models/qwen.gguf")
        self.assertEqual(config.get("selected_image_model"), "z_image_turbo")

    def test_can_create_multiple_model_types(self):
        z_image = make_profile("Z-Image", Z_IMAGE, "z.gguf", "qwen.gguf", "vae.safetensors")
        checkpoint = make_profile("SD 1.5", SD_CHECKPOINT, "checkpoint.safetensors")
        self.assertEqual(z_image["model_type"], Z_IMAGE)
        self.assertEqual(checkpoint["model_type"], SD_CHECKPOINT)
        self.assertEqual(checkpoint["steps"], 20)
        self.assertEqual(checkpoint["cfg_scale"], 7.0)

    def test_profile_requires_family_specific_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            main = root / "main.safetensors"
            enc = root / "qwen.gguf"
            vae = root / "vae.safetensors"
            main.write_bytes(b"x")
            enc.write_bytes(b"x")
            vae.write_bytes(b"x")
            ready, errors = profile_ready({
                "model_type": Z_IMAGE, "model_path": str(main),
                "text_encoder_path": str(enc), "vae_path": str(vae),
            })
            self.assertTrue(ready)
            self.assertEqual(errors, [])
            ready, errors = profile_ready({
                "model_type": SD_CHECKPOINT, "model_path": str(main), "vae_path": "",
            })
            self.assertTrue(ready)
            self.assertEqual(errors, [])

    def test_registry_rejects_duplicate_ids(self):
        config = FakeConfig()
        profile = make_profile("one", SD_CHECKPOINT)
        with self.assertRaises(ValueError):
            save_model_profiles(config, [profile, dict(profile)])


if __name__ == "__main__":
    unittest.main()
