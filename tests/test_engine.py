import tempfile
import unittest
from pathlib import Path

from core.engine import GenerationOptions, build_command, validate_generation


class EngineCommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.engine = root / "sd-cli.exe"
        self.diffusion = root / "z_image_turbo-Q3_K.gguf"
        self.encoder = root / "qwen.gguf"
        self.vae = root / "ae.safetensors"
        for path in (self.engine, self.diffusion, self.encoder, self.vae):
            path.write_bytes(b"test")
        self.output = root / "out.png"
        self.options = GenerationOptions(
            prompt="a small red fox", negative_prompt="blurry",
            diffusion_model=str(self.diffusion), text_encoder=str(self.encoder),
            vae=str(self.vae), output_path=str(self.output),
            width=512, height=768, steps=8, cfg_scale=1.0, seed=-1,
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_validate_accepts_existing_assets(self):
        self.assertEqual(validate_generation(self.options, str(self.engine)), [])

    def test_command_contains_all_model_parts_and_prompt(self):
        command = build_command(self.options)
        self.assertIn("--diffusion-model", command)
        self.assertIn(str(self.diffusion), command)
        self.assertIn("--llm", command)
        self.assertIn(str(self.encoder), command)
        self.assertIn("--vae", command)
        self.assertIn(str(self.vae), command)
        self.assertIn("a small red fox", command)
        self.assertIn("blurry", command)
        self.assertIn("--offload-to-cpu", command)
        self.assertIn("--vae-tiling", command)
        self.assertIn("--diffusion-fa", command)
        self.assertNotIn("auto", command)
        self.assertIn("-v", command)

    def test_rejects_non_multiple_of_16_dimensions(self):
        invalid = GenerationOptions(**{**self.options.__dict__, "width": 513})
        self.assertTrue(any("multiples of 16" in item for item in validate_generation(invalid, str(self.engine))))


if __name__ == "__main__":
    unittest.main()
