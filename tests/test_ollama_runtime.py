import unittest

from core.ollama_runtime import is_managed_local_url


class OllamaRuntimeUrlTests(unittest.TestCase):
    def test_default_loopback_addresses_are_managed(self):
        self.assertTrue(is_managed_local_url("http://127.0.0.1:11434"))
        self.assertTrue(is_managed_local_url("http://localhost:11434"))
        self.assertTrue(is_managed_local_url("http://[::1]:11434"))

    def test_non_loopback_or_non_default_port_is_not_managed(self):
        self.assertFalse(is_managed_local_url("https://example.com:11434"))
        self.assertFalse(is_managed_local_url("http://192.168.1.20:11434"))
        self.assertFalse(is_managed_local_url("http://127.0.0.1:11435"))

    def test_malformed_url_is_rejected(self):
        self.assertFalse(is_managed_local_url("not a url"))


if __name__ == "__main__":
    unittest.main()
