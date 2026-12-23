"""Native build, staging and packaging without a GPU or installed CUDA."""
from argparse import Namespace
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import bootstrap
from tools import warpbro_aot as aot


class NativeBuild(unittest.TestCase):
    def test_detection_and_explicit_override(self):
        args = Namespace(cubins=False, cubin_arch=None, no_gpu=False, ptx_only=False)
        with patch.object(subprocess, "run") as run:
            run.return_value.stdout = "8.6\n8.6\n12.0\n"
            self.assertEqual(aot.targets(args, "sm_75", {}), ["sm_86", "sm_120"])
            run.side_effect = FileNotFoundError()
            self.assertEqual(aot.targets(args, "sm_75", {}), [])
            args.ptx_only = True
            self.assertEqual(aot.targets(args, "sm_75", {}), [])
            args.ptx_only, args.no_gpu = False, True
            self.assertEqual(aot.targets(args, "sm_75", {}), [])
            args.cubins = True
            self.assertEqual(aot.targets(args, "sm_75", {}), ["sm_75"])
            args.cubins, args.cubin_arch = False, "sm_86, sm_89"
            self.assertEqual(aot.targets(args, "sm_75", {}), ["sm_86", "sm_89"])
            args.cubin_arch = "../sm_86"
            with self.assertRaises(ValueError):
                aot.targets(args, "sm_75", {})
            self.assertEqual(run.call_count, 2)

    def test_install_rolls_back_when_replacing_binary_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "release" / bootstrap.BIN_NAME
            dest = root / "bin" / bootstrap.BIN_NAME
            exe.parent.mkdir()
            dest.parent.mkdir()
            exe.write_bytes(b"new")
            dest.write_bytes(b"old")
            old = dest.with_suffix(".cuda")
            old.mkdir()
            (old / ".warpbro-aot").touch()
            (old / "saved").write_bytes(b"old image")
            args = Namespace(force_install=False, cubins=False, cubin_arch=None,
                             ptx_only=True, no_gpu=True)
            with patch.multiple(bootstrap, RELEASE_BIN=exe, INSTALL_DIR=dest.parent), \
                 patch.object(bootstrap, "build_env", return_value={}), \
                 patch.object(bootstrap, "stage_ngx_dlls"):
                for target in ("shutil.copy2", "tools.warpbro_aot._replace_binary"):
                    with patch(target, side_effect=OSError("write failed")), self.assertRaises(OSError):
                        bootstrap.run_install(args)
                    self.assertEqual(dest.read_bytes(), b"old")
                    self.assertEqual((old / "saved").read_bytes(), b"old image")
                self.assertEqual(bootstrap.run_install(args), 0)
                self.assertEqual(dest.read_bytes(), b"new")
                self.assertFalse(old.exists())

    def test_old_executable_reports_rebuild_command(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            subprocess, "run", side_effect=subprocess.CalledProcessError(1, "export")
        ):
            with self.assertRaisesRegex(RuntimeError, "bootstrap.py i -f"):
                aot.stage(Path(tmp) / "old", ["sm_86"], {})

    def test_release_install_and_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "release" / bootstrap.BIN_NAME
            exe.parent.mkdir()
            exe.write_bytes(b"release")
            tool = root / "assembler"
            tool.write_bytes(b"one")
            env = {"CUDA_OXIDE_PTXAS": str(tool)}
            calls = []

            def fake(cmd, **kwargs):
                if cmd[0] == str(exe):
                    self.assertEqual(cmd[1], "--export-cuda-ptx")
                    out = Path(cmd[2])
                    out.mkdir()
                    (out / "world.ptx").write_bytes(b"kernel")
                else:
                    calls.append(cmd)
                    Path(cmd[-1]).write_bytes(b"\x7fELFbinary")

            with patch.object(subprocess, "run", side_effect=fake):
                aot.stage(exe, ["sm_86"], env)
                images = aot.stage(exe, ["sm_86"], env)
                self.assertEqual(len(calls), 1)
                self.assertIn("-arch=sm_86", calls[0])
                images[0][2].write_bytes(b"damaged")
                aot.stage(exe, ["sm_86"], env)
                self.assertEqual(len(calls), 2)
                tool.write_bytes(b"two")
                images = aot.stage(exe, ["sm_86", "sm_89"], env)
                self.assertEqual(len(calls), 4)
            dest = root / bootstrap.BIN_NAME
            aot.publish(dest, images)
            folder = dest.with_suffix(".cuda")
            self.assertEqual(len(list(folder.glob("*/*.cubin"))), 2)
            with patch.object(bootstrap, "RELEASE_BIN", exe), patch.object(
                bootstrap, "DIST_DIR", root / "dist"
            ), patch.object(bootstrap, "release_version", return_value="test"):
                with zipfile.ZipFile(bootstrap.package()) as archive:
                    names = archive.namelist()
                    self.assertEqual(sum(n.endswith(".cubin") for n in names), 2)
                    self.assertEqual(sum(n.endswith(".sha256") for n in names), 2)
                    self.assertFalse(any(n.endswith(".ptx") for n in names))
            aot.stage(dest, [], env)
            self.assertFalse(folder.exists())
            folder.mkdir()
            with self.assertRaises(RuntimeError):
                aot.publish(dest, [])
