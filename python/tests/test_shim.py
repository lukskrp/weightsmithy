import hashlib
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import weightsmithy as ws

try:
    import numpy as np
    from safetensors.numpy import save_file
    HAVE_ST = True
except Exception:
    HAVE_ST = False


def sha256_hex(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        h.update(fh.read())
    return h.hexdigest()


@unittest.skipUnless(HAVE_ST, "safetensors/numpy not available")
class TestShim(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name

    def _tiny_base(self, values=(1.0, 2.0, 3.0, 4.0)):
        path = os.path.join(self.dir, "tiny.safetensors")
        save_file({"layer0.weight": np.array(values, dtype=np.float32).reshape(2, 2)}, path)
        return path

    def test_load_save_mode_roundtrip(self):
        mode = {"name": "m", "base_sha256": "sha256:x", "format_version": 1, "patches": []}
        p = os.path.join(self.dir, "m.json")
        ws.save_mode(mode, p)
        self.assertEqual(ws.load_mode(p), mode)

    def test_verify_tiny(self):
        base = self._tiny_base()
        mode = {
            "name": "tiny",
            "base_sha256": "sha256:" + sha256_hex(base),
            "format_version": 1,
            "patches": [{"tensor": "layer0.weight", "indices": [0], "deltas": [0.1]}],
        }
        mp = os.path.join(self.dir, "tiny-mode.json")
        ws.save_mode(mode, mp)
        report = ws.verify(base, mp)
        self.assertTrue(report["passed"])
        self.assertEqual(report["tensors"][0]["touched"], 1)

    def test_diff_recipe_exact(self):
        base_vals = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        base = os.path.join(self.dir, "base.safetensors")
        save_file({"w": base_vals}, base)
        a = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
        b = np.array([[1.0], [2.0]], dtype=np.float32)
        tuned = os.path.join(self.dir, "tuned.safetensors")
        save_file({"w": base_vals + (b @ a).astype(np.float32)}, tuned)
        out = os.path.join(self.dir, "recipe.json")
        report = ws.diff_recipe(base, tuned, "exact", out, max_rel_err=0.001, noise_mult=0)
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(report["tensors"]), 1)
        rec = ws.load_mode(out)
        self.assertEqual(len(rec["patches"]), 1)
        self.assertEqual(rec["patches"][0]["lora"]["rank"], 1)


if __name__ == "__main__":
    unittest.main()
