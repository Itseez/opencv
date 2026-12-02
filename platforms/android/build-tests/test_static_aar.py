import contextlib
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_static_aar


class GradleReached(Exception):
    pass


class StaticAarTest(unittest.TestCase):
    def test_library_discovery_uses_an_sdk_abi(self):
        for abi in ("arm64-v8a", "armeabi-v7a", "x86", "x86_64"):
            with self.subTest(abi=abi), tempfile.TemporaryDirectory() as directory:
                sdk = Path(directory)
                (sdk / "sdk/native/libs" / abi).mkdir(parents=True)
                staticlibs = sdk / "sdk/native/staticlibs" / abi
                staticlibs.mkdir(parents=True)
                for filename in ("libopencv_core.a", "libopencv_imgproc.a", "other.txt"):
                    (staticlibs / filename).touch()
                args = SimpleNamespace(
                    opencv_sdk_path=str(sdk), ndk_location="", cmake_location="",
                    android_compile_sdk="36", android_min_sdk="21",
                    android_target_sdk="36", java_version="1_8", offline=False)

                with contextlib.ExitStack() as stack:
                    for name in ("get_opencv_version", "get_ndk_version"):
                        stack.enter_context(mock.patch.object(build_static_aar, name, return_value="1.0.0"))
                    for name in ("cleanup", "fill_template"):
                        stack.enter_context(mock.patch.object(build_static_aar, name))
                    stack.enter_context(mock.patch.object(build_static_aar.shutil, "copytree"))
                    stack.enter_context(mock.patch.object(build_static_aar, "get_list_of_3rdparty_libs", return_value=[]))
                    linked = stack.enter_context(mock.patch.object(build_static_aar, "add_printing_linked_libs"))
                    stack.enter_context(mock.patch.object(build_static_aar.subprocess, "run", side_effect=GradleReached))
                    stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                    with self.assertRaises(GradleReached):
                        build_static_aar.main(args)
                    self.assertEqual(linked.call_args.args[0], str(sdk))
                    self.assertCountEqual(linked.call_args.args[1], ["opencv_core", "opencv_imgproc"])


if __name__ == "__main__":
    unittest.main()
