import unittest

from tinker_workflows.training.configs import ModalLoRABackendConfig, TinkerLoRABackendConfig


class ConfigTests(unittest.TestCase):
    def test_shared_defaults_and_validation(self):
        self.assertEqual(vars(ModalLoRABackendConfig("m", 4)), vars(TinkerLoRABackendConfig("m", 4)))
        for config in (ModalLoRABackendConfig, TinkerLoRABackendConfig):
            with self.assertRaises(ValueError):
                config("m", 0)

    def test_provenance_is_tinker_only(self):
        TinkerLoRABackendConfig("m", 4, loss="stable_reinforce")
        with self.assertRaisesRegex(ValueError, "provenance"):
            ModalLoRABackendConfig("m", 4, loss="stable_reinforce")
