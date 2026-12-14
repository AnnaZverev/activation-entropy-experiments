"""Проверка обоих автономных скриптов без данных, обучения и GPU."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import colab_entropy_experiment as cifar
import colab_entropy_real_video as video


def dist(name, version):
    return SimpleNamespace(metadata={"Name": name}, version=version)


class EnvironmentTest(unittest.TestCase):
    def test_multiple_copies_and_loaded_versions(self):
        installed = [dist("numpy", "2.4.6"), dist("NumPy", "1.26.4"),
                     dist("pkg_a", "2"), dist("Pkg.A", "2"), dist("pkg-a", "1"),
                     dist("Pillow", "13.0.0"), dist(None, "0")]
        for script in (cifar, video):
            with self.subTest(script=script.__name__), tempfile.TemporaryDirectory() as out:
                with patch("importlib.metadata.distributions", return_value=installed), \
                     patch.dict(sys.modules, {"numpy": SimpleNamespace(__version__="2.4.6"),
                                              "PIL": SimpleNamespace(__version__="12.0.0"), "cv2": None}):
                    script.save_environment(out, "cpu")
                env = json.loads((Path(out) / "environment.json").read_text(encoding="utf-8"))
                self.assertEqual(env["packages"], {"numpy": "2.4.6", "pkg_a": "2", "Pillow": "13.0.0"})
                copies = env["duplicate_distributions"]
                self.assertEqual([x["version"] for x in copies["numpy"]], ["2.4.6", "1.26.4"])
                self.assertEqual([x["version"] for x in copies["pkg-a"]], ["2", "2", "1"])
                self.assertEqual(env["imported_modules"]["numpy"], "2.4.6")
                self.assertEqual(env["imported_modules"]["PIL"], "12.0.0")
                self.assertNotIn("cv2", env["imported_modules"])
                self.assertIsNone(env["gpu"])
                self.assertIsNone(env["cudnn"])


if __name__ == "__main__":
    unittest.main()
