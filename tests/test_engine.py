import tempfile
import unittest
from pathlib import Path

from core.engine import GenerationOptions, build_command, validate_generation
from core.model_registry import SD_CHECKPOINT, Z_IMAGE


class EngineCommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.engine = root / "sd-cli.exe"
        self.diffusion = root / "z_image_turbo-Q3_K.gguf"
        self.encoder = root / "qwen.gguf"
        self.vae = root / "ae.safetensors"
        self.checkpoint = root / "sd15.safetensors"
        for path in (self.engine, self.diffusion, self.encoder, self.vae, self.checkpoint):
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

    def test_validate_accepts_existing_z_image_assets(self):
        self.assertEqual(validate_generation(self.options, str(self.engine)), [])

    def test_z_image_command_contains_all_components(self):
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
        self.assertIn("--clip-on-cpu", command)
        self.assertIn("--vae-tiling", command)
        self.assertIn("--flash-attn", command)
        self.assertIn("off,diffusion=on", command)
        self.assertIn("-v", command)

    def test_sd_checkpoint_command_uses_single_file_model(self):
        options = GenerationOptions(
            prompt="a small red fox", negative_prompt="",
            diffusion_model="", text_encoder="", vae="",
            output_path=str(self.output), width=512, height=512,
            steps=20, cfg_scale=7.0, seed=-1,
            model_type=SD_CHECKPOINT, checkpoint_path=str(self.checkpoint),
            sampling_method="euler_a",
        )
        self.assertEqual(validate_generation(options, str(self.engine)), [])
        command = build_command(options)
        self.assertIn("-m", command)
        self.assertIn(str(self.checkpoint), command)
        self.assertNotIn("--llm", command)
        self.assertNotIn("--diffusion-model", command)
        self.assertIn("--sampling-method", command)
        self.assertIn("euler_a", command)
        self.assertNotIn("--clip-on-cpu", command)

    def test_rejects_non_multiple_of_16_dimensions_for_z_image(self):
        invalid = GenerationOptions(**{**self.options.__dict__, "width": 513})
        self.assertTrue(any("multiples of 16" in item for item in validate_generation(invalid, str(self.engine))))

    def test_sd_checkpoint_allows_multiples_of_eight(self):
        options = GenerationOptions(
            prompt="test", negative_prompt="", diffusion_model="", text_encoder="",
            vae="", output_path=str(self.output), width=520, height=512,
            model_type=SD_CHECKPOINT, checkpoint_path=str(self.checkpoint),
        )
        self.assertEqual(validate_generation(options, str(self.engine)), [])


if __name__ == "__main__":
    unittest.main()
