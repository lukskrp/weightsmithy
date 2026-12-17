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

    def test_child_env_prepends_bundled_cuda_libs(self):
        bindir = self.dir
        exe = os.path.join(bindir, "weightsmithy.exe" if os.name == "nt" else "weightsmithy")
        open(exe, "w").close()
        open(os.path.join(bindir, "cublas_fake.dll"), "w").close()
        env = ws._core._child_env(exe)
        key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        self.assertEqual(env[key].split(os.pathsep)[0], bindir)
        # Without bundled libs the loader path is untouched.
        clean_dir = os.path.join(bindir, "clean")
        os.mkdir(clean_dir)
        exe2 = os.path.join(clean_dir, "weightsmithy")
        open(exe2, "w").close()
        clean = ws._core._child_env(exe2)
        self.assertNotEqual((clean.get(key) or "").split(os.pathsep)[0], clean_dir)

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

    def test_diff_recipe_script_hub_fetch_lines(self):
        base_vals = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        base = os.path.join(self.dir, "base.safetensors")
        save_file({"w": base_vals}, base)
        tuned = os.path.join(self.dir, "tuned.safetensors")
        save_file({"w": base_vals + 0.1}, tuned)
        script = os.path.join(self.dir, "reproduce.sh")
        ws.diff_recipe(base, tuned, "hub-test", os.path.join(self.dir, "r.json"),
                       max_rel_err=0.5, noise_mult=0, emit_script=script,
                       base_repo="org/base-model", tuned_repo="org/tuned-model")
        with open(script, encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn('huggingface-cli download "org/base-model" "base.safetensors"', text)
        self.assertIn('huggingface-cli download "org/tuned-model" "tuned.safetensors"', text)


class TestHubHelpers(unittest.TestCase):
    def _fake_hf(self):
        calls = {}

        class FakeApi:
            def __init__(self, token=None):
                calls["token"] = token

            def create_repo(self, repo_id, private=None, exist_ok=False):
                calls["create_repo"] = (repo_id, private, exist_ok)

            def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message):
                calls["upload_file"] = (path_or_fileobj, path_in_repo, repo_id, commit_message)
                return f"https://huggingface.co/{repo_id}/blob/main/{path_in_repo}"

        import types

        fake = types.SimpleNamespace()
        fake.HfApi = FakeApi

        def download(**kw):
            calls["download"] = kw
            return "/dl/file"

        def snapshot(**kw):
            calls["snapshot"] = kw
            return "/dl/repo"

        fake.hf_hub_download = download
        fake.snapshot_download = snapshot
        return fake, calls

    def test_hub_fetch_file_and_snapshot(self):
        fake, calls = self._fake_hf()
        p = ws.hub_fetch("org/model", filename="model.safetensors", local_dir="/x", hf=fake)
        self.assertEqual(p, "/dl/file")
        self.assertEqual(calls["download"]["repo_id"], "org/model")
        self.assertEqual(calls["download"]["filename"], "model.safetensors")
        p2 = ws.hub_fetch("org/model", hf=fake)
        self.assertEqual(p2, "/dl/repo")
        self.assertIn("snapshot", calls)

    def test_push_mode_creates_and_uploads(self):
        fake, calls = self._fake_hf()
        url = ws.push_mode("/tmp/my-mode.json", "org/modes", token="hf_test", hf=fake)
        self.assertEqual(calls["token"], "hf_test")
        self.assertEqual(calls["create_repo"][0], "org/modes")
        self.assertEqual(calls["upload_file"][1], "my-mode.json")
        self.assertIn("org/modes", url)


if __name__ == "__main__":
    unittest.main()
