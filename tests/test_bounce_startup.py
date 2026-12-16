"""Verify bounce start and exit paths using a fake SDK. No motors, CAN or UDP."""
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
import deploy_bounce as db
import drivers


class TestBounceStartup(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        sdk = self.sdk = Mock(joint_names=db.spec.JOINT_NAMES, has_gripper=False)
        sdk.arm.get_positions.return_value = np.zeros(6)
        sdk._motor_map = {name: Mock() for name in db.spec.JOINT_NAMES}
        for motor in sdk._motor_map.values():
            motor.robstride_get_param_f32.return_value = 0.
        with patch.object(drivers, "_load_sdk_rebotarm_class", return_value=lambda _: sdk):
            self.arm = drivers.RealRebotDriver()
        self.arm.ramp_to = Mock()
        stack.enter_context(patch.object(drivers, "RealRebotDriver", return_value=self.arm))
        stack.enter_context(patch.object(db.bb, "VisionUDP"))
        stack.enter_context(patch.object(db.bb, "tell_tracker"))
        stack.enter_context(patch.object(db, "load_demo", return_value={}))
        stack.enter_context(patch.object(db, "ROOT", tmp))
        stack.enter_context(patch.object(db, "CAL_FILE", tmp / "level.json"))
        stack.enter_context(patch.object(db, "NumpyMLPPolicy"))
        self.bouncer = stack.enter_context(patch.object(db, "Bouncer")).return_value
        policy = tmp / "policy.npz"
        policy.touch()
        self.argv = ["deploy_bounce.py", "--backend", "real", "--policy", str(policy), "--demo"]
        stack.enter_context(patch.object(sys, "argv", self.argv))
        self.answer = stack.enter_context(patch("builtins.input", side_effect=["yes", "yes"]))

    def test_refusal_never_connects(self):
        for answer in ("no", "", EOFError(), KeyboardInterrupt()):
            self.answer.side_effect = [answer]
            db.main()
        self.sdk.connect.assert_not_called()
        self.sdk.enable_all.assert_not_called()
        self.arm.ramp_to.assert_not_called()

    def test_bad_read_or_offset_rejected_before_enable(self):
        joint = self.sdk._motor_map[db.spec.JOINT_NAMES[3]]
        for direct, cached in [(.151, 0.), (0., -.151), (np.nan, 0.), (0., np.inf)]:
            joint.robstride_get_param_f32.return_value = direct
            self.sdk.arm.get_positions.return_value = [0., 0., 0., cached, 0., 0.]
            self.answer.side_effect = ["yes"]
            with self.assertRaisesRegex(RuntimeError, "REFUSING"):
                db.main()
        self.assertEqual(self.sdk.disconnect.call_count, 4)
        self.sdk.enable_all.assert_not_called()
        self.arm.ramp_to.assert_not_called()

    def test_gripper_config_refused_before_connection(self):
        self.sdk.has_gripper = True
        with self.assertRaisesRegex(ValueError, "gripper"):
            db.main()
        self.sdk.connect.assert_not_called()
        self.sdk.enable_all.assert_not_called()

    def test_interrupted_enable_disables_without_motion(self):
        self.sdk.start_control_loop.side_effect = KeyboardInterrupt
        db.main()
        self.sdk.disable_all.assert_called_once()
        self.sdk.disconnect.assert_called_once()
        self.arm.ramp_to.assert_not_called()

    def test_bad_feedback_after_enable_does_not_command_a_pose(self):
        self.arm.state = Mock(return_value=(0., np.full(6, .2), np.zeros(6)))
        db.main()
        self.arm.ramp_to.assert_not_called()
        self.sdk.disable_all.assert_called_once()
        self.sdk.disconnect.assert_called_once()

    def test_interrupted_unfold_goes_directly_to_rest(self):
        self.arm.ramp_to.side_effect = [KeyboardInterrupt(), None]
        db.main()
        calls = self.arm.ramp_to.call_args_list
        self.assertEqual(len(calls), 2)
        np.testing.assert_array_equal(calls[0].args[0], db.HOME)
        np.testing.assert_array_equal(calls[1].args[0], db.spec.REST_JOINT_POS)
        self.assertEqual([c.kwargs["max_vel"] for c in calls], [.3, .3])
        self.sdk.disable_all.assert_called_once()
        self.bouncer.episode.assert_not_called()

    def test_shadow_needs_second_confirmation_and_folds(self):
        self.answer.side_effect = ["yes", "no"]
        db.main()
        self.bouncer.episode.assert_not_called()
        np.testing.assert_array_equal(self.arm.ramp_to.call_args.args[0], db.spec.REST_JOINT_POS)
        self.sdk.disable_all.assert_called_once()

    def test_long_test_cancellation_before_active_bouncing_folds(self):
        self.argv.extend(["--mode", "run", "--long-test", "--max-s", "10"])
        self.answer.side_effect = ["yes", "no"]
        db.main()
        self.assertIn("10 s", self.answer.call_args.args[0])
        self.bouncer.episode.assert_not_called()
        np.testing.assert_array_equal(self.arm.ramp_to.call_args.args[0], db.spec.REST_JOINT_POS)
        self.sdk.disable_all.assert_called_once()

    def test_long_test_runs_once_with_selected_limit(self):
        self.argv.extend(["--mode", "run", "--long-test", "--max-s", "30"])
        self.bouncer.episode.return_value = dict(seconds=30., hits=89, apex_mean=.2, apex_std=.01, reason="time")
        db.main()
        self.assertEqual(self.answer.call_count, 2)
        self.assertIn("30 s", self.answer.call_args.args[0])
        self.bouncer.episode.assert_called_once_with(30., False, 60., None)
        np.testing.assert_array_equal(self.arm.ramp_to.call_args.args[0], db.spec.REST_JOINT_POS)
        self.sdk.disable_all.assert_called_once()
        self.sdk.disconnect.assert_called_once()

    def test_one_shadow_episode_and_normal_shutdown(self):
        self.bouncer.episode.return_value = dict(seconds=.4, hits=1, apex_mean=.12,
                                                apex_std=0., reason="ball outside demo volume")
        db.main()
        self.bouncer.episode.assert_called_once_with(5., True, 60., None)
        self.sdk.enable_all.assert_called_once()
        self.sdk.disable_all.assert_called_once()
        self.sdk.disconnect.assert_called_once()
        np.testing.assert_array_equal(self.arm.ramp_to.call_args.args[0], db.spec.REST_JOINT_POS)
