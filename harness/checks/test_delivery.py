"""在临时项目内验证发布产物，不读取或覆盖 ecs_demo/models。"""

from pathlib import Path
import tempfile
import unittest

from click.testing import CliRunner

from wj_ai.cli import cli
from wj_ai.core.domain import Domain
from wj_ai.dialogue_understanding.flow import FlowLoader
from wj_ai.training.model_storage import extract_model_archive, get_latest_model
from wj_ai.training.trainer import Trainer


class DeliveryChecks(unittest.TestCase):
    def create_project(self, root, action="utter_done"):
        (root / "domain.yml").write_text(
            "slots:\n  order_id:\n    type: text\nresponses:\n  utter_ask_order_id:\n    - text: 请提供订单号\n  utter_done:\n    - text: 已收到\n", encoding="utf-8",
        )
        (root / "config.yml").write_text("assistant_id: harness-fixture\n", encoding="utf-8")
        (root / "data").mkdir()
        (root / "data/flows.yml").write_text(
            f"flows:\n  query_order_detail:\n    description: 查询订单详情\n    steps:\n      - collect: order_id\n      - action: {action}\n", encoding="utf-8",
        )

    def test_training_archive_restores_domain_and_flow(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.create_project(root)
            result = Trainer().train(root)
            self.assertTrue(result.success, result.errors)
            restored = root / "restored"
            metadata = extract_model_archive(result.model_path, restored)
            self.assertEqual(metadata.flows_count, 1)
            self.assertIn("order_id", Domain.load(restored / "domain.yml").slots)
            self.assertEqual(FlowLoader().load(restored / "data").flows[0].id, "query_order_detail")

    def test_invalid_action_reference_prevents_package_creation(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.create_project(root, action="action_does_not_exist")
            result = Trainer().train(root)
            self.assertFalse(result.success)
            self.assertTrue(any("action_does_not_exist" in error for error in result.errors))
            self.assertFalse(list(root.glob("models/*.tar.gz")))

    def test_latest_model_selection_and_cli_version_are_available_offline(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for name in ("model-20260101-000000.tar.gz", "model-20261001-000000.tar.gz"):
                (root / name).write_bytes(b"")
            self.assertEqual(Path(get_latest_model(root)).name, "model-20261001-000000.tar.gz")
        result = CliRunner().invoke(cli, ["--version"])
        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("WJ AI Version", result.output)
