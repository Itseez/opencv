import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class PerfTestsTimingTest(unittest.TestCase):
    def test_missing_explicit_file_does_not_prevent_valid_reports(self):
        script = Path(__file__).with_name("perf_tests_timing.py")
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing.xml")
            logfile = Path(directory) / "core_perf.xml"
            logfile.write_text(
                '<testsuites><testsuite name="Fixture">'
                '<testcase classname="Fixture" name="Operation" '
                'status="run" time="60" />'
                '</testsuite></testsuites>', encoding="utf-8")
            for arguments in ([missing], [missing, str(logfile)]):
                with self.subTest(arguments=arguments):
                    result = subprocess.run(
                        [sys.executable, str(script), "-o", "txt"] + arguments,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        universal_newlines=True)
                    self.assertEqual(result.returncode, 0)
                    self.assertIn("IOError reading", result.stderr)
                    self.assertIn(missing, result.stderr)
                    if len(arguments) == 1:
                        self.assertEqual(result.stdout, "")
                    else:
                        self.assertIn("Overall time: 1.00 min", result.stdout)
                        self.assertIn("Operation::Fixture", result.stdout)

    def test_wildcards_match_explicit_filenames(self):
        script = Path(__file__).with_name("perf_tests_timing.py")
        with tempfile.TemporaryDirectory() as directory:
            logs = []
            for module, seconds in (("core", 60), ("imgproc", 120)):
                logfile = Path(directory) / (module + "_perf.xml")
                logfile.write_text(
                    '<testsuites><testsuite name="Fixture">'
                    '<testcase classname="Fixture" name="Operation/0" '
                    'value_param="0" status="run" time="{}" />'
                    '</testsuite></testsuites>'.format(seconds), encoding="utf-8")
                logs.append(str(logfile))

            def report(arguments, output="txt", extra=()):
                result = subprocess.run(
                    [sys.executable, str(script), "-o", output] + list(extra) + arguments,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    universal_newlines=True, check=True)
                return result.stdout

            explicit = report(logs)
            self.assertIn("Overall time: 3.00 min", explicit)
            self.assertIn("core", explicit)
            self.assertIn("imgproc", explicit)
            for pattern in ("*_perf.xml", "????_perf.xml"):
                with self.subTest(pattern=pattern):
                    expected = explicit if pattern.startswith("*") else report(logs[:1])
                    self.assertEqual(report([os.path.join(directory, pattern)]), expected)
            self.assertEqual(report([logs[0], os.path.join(directory, "*_perf.xml")]), explicit)
            self.assertEqual(report(logs + logs), explicit)
            self.assertEqual(report([os.path.join(directory, "missing*.xml")]), "")
            for output, extra in (("html", ()), ("txt", ("--failed-only",))):
                with self.subTest(output=output, extra=extra):
                    self.assertEqual(report([os.path.join(directory, "*_perf.xml")], output, extra),
                                     report(logs, output, extra))


if __name__ == "__main__":
    unittest.main()
