"""Exercise the real SDK loader with local stand-ins only. No CAN or motor SDK required."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
import read_joints
from drivers import _load_sdk_rebotarm_class


class TestArmSDK(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    @staticmethod
    def actuator(root):
        path = root / "reBotArm_control_py" / "actuator"
        path.mkdir(parents=True)
        (path.parent / "__init__.py").write_text("raise AssertionError('loaded full SDK')")
        return path

    def test_relative_imports_are_local_to_each_checkout(self):
        for number in (1, 2):
            root = self.root / str(number)
            path = self.actuator(root)
            (path / "temperature.py").write_text(f"LIMIT = {number}")
            (path / "rebotarm.py").write_text(
                "from __future__ import annotations\n"
                "from dataclasses import dataclass\n"
                "from .temperature import LIMIT\n"
                "@dataclass\nclass RebotArm:\n    limit: int = LIMIT\n"
            )
            cls = _load_sdk_rebotarm_class(root)
            self.assertEqual(cls().limit, number)
            self.assertIs(cls, _load_sdk_rebotarm_class(root))

    def test_missing_temperature_is_not_silently_ignored(self):
        path = self.actuator(self.root)
        (path / "rebotarm.py").write_text("from .temperature import TemperatureProtection\n")
        with self.assertRaisesRegex(ModuleNotFoundError, "temperature"):
            _load_sdk_rebotarm_class(self.root)

    def test_check_sdk_loads_legacy_sdk_without_connecting(self):
        path = self.actuator(self.root)
        (path / "rebotarm.py").write_text(
            "class RebotArm:\n"
            "    joint_names = [f'joint{i}' for i in range(1, 7)]\n"
            "    has_gripper = False\n"
            "    _channel = 'can2'\n"
            "    def __init__(self, path): pass\n"
            "    def connect(self): raise AssertionError('opened CAN')\n"
        )
        output = StringIO()
        with patch.object(read_joints.spec, "SDK_ROOT", self.root), \
                patch.object(sys, "argv", ["read_joints.py", "--check-sdk"]), redirect_stdout(output):
            read_joints.main()
        self.assertIn("SDK_OK channel=can2 joints=6 gripper=False", output.getvalue())

    def test_gripper_config_rejected_before_connection(self):
        arm = Mock(joint_names=read_joints.spec.JOINT_NAMES, has_gripper=True)
        with patch.object(read_joints, "_load_sdk_rebotarm_class", return_value=lambda config: arm), \
                self.assertRaisesRegex(ValueError, "gripper"):
            with read_joints.joint_reader():
                self.fail("unexpected connection")
        arm.connect.assert_not_called()

    def test_telemetry_stops_before_controller_close_on_interrupt(self):
        events = []
        arm = Mock(joint_names=read_joints.spec.JOINT_NAMES, has_gripper=False)
        ctrl = Mock()
        arm._ctrl_map = {"robstride": ctrl}
        arm._protection.close.side_effect = lambda: events.append("telemetry")
        ctrl.close.side_effect = lambda: events.append("controller")
        with patch.object(read_joints, "_load_sdk_rebotarm_class", return_value=lambda config: arm), \
                self.assertRaises(KeyboardInterrupt):
            with read_joints.joint_reader():
                raise KeyboardInterrupt
        self.assertEqual(events, ["telemetry", "controller"])
        arm.disconnect.assert_not_called()
        arm.enable_all.assert_not_called()
