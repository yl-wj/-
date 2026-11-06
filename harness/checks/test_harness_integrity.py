"""验证错误不会被测评框架吞掉，防止空跑或子断言失败报绿。"""

from copy import deepcopy
import io
import unittest

from harness.runner import compare, parse_tap, summarize
from harness.context import ROOT
from harness.schema import load_registry
from harness.workers.unittest_worker import RecordingResult


class HarnessIntegrityChecks(unittest.TestCase):
    def test_all_existing_python_regressions_are_explicitly_registered(self):
        registry = load_registry(ROOT / "harness/suites.yml")
        registered = {target for suite in registry.suites for target in suite.targets}
        existing = {f"tests.{path.stem}" for path in (ROOT / "tests").glob("test_*.py")}
        self.assertEqual(existing - registered, set(), "新增根目录测试需要登记到全局套件")

    def test_subtest_failure_is_recorded_as_failure(self):
        class FailingCase(unittest.TestCase):
            def runTest(self):
                for value in (1, 2):
                    with self.subTest(value=value):
                        self.assertEqual(value, 1)
        result = unittest.TextTestRunner(stream=io.StringIO(), resultclass=RecordingResult).run(FailingCase())
        self.assertEqual(result.records[0]["status"], "failed")
        self.assertTrue(result.records[0]["details"])

    def test_empty_results_and_incomplete_tap_are_never_success(self):
        self.assertFalse(summarize([])["gate_passed"])
        self.assertFalse(parse_tap("ok 1 - incomplete output\n")["successful"])
        self.assertFalse(parse_tap("# tests 0\n# pass 0\n")["successful"])
        self.assertTrue(parse_tap("ok 1 - example\n# tests 1\n# pass 1\n")["successful"])

    def test_comparison_detects_failure_hidden_by_same_aggregate_count(self):
        baseline = {
            "manifest": {"profile": "offline", "selected_suites": ["example"], "repeat": 1, "registry_sha256": "same"},
            "results": [{"suite_id": "example", "repetition": 1, "successful": False,
                         "tests": [{"id": "a", "status": "passed"}, {"id": "b", "status": "failed"}]}],
            "summary": {"gate_passed": False},
        }
        candidate = deepcopy(baseline)
        candidate["results"][0]["tests"] = [{"id": "a", "status": "failed"}, {"id": "b", "status": "passed"}]
        difference = compare(baseline, candidate)
        self.assertEqual(difference["regressions"], ["example#1:a"])
        self.assertEqual(difference["improvements"], ["example#1:b"])

    def test_comparison_rejects_different_evaluation_scope(self):
        report = {"manifest": {"profile": "offline", "selected_suites": ["a"], "repeat": 1, "registry_sha256": "same"}}
        other = deepcopy(report)
        other["manifest"]["selected_suites"] = ["b"]
        with self.assertRaisesRegex(ValueError, "运行范围不一致"):
            compare(report, other)
