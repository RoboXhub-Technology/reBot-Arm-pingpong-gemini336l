"""No hardware, SDK, network, MuJoCo or CAN. Run python -m unittest discover -s tests -v."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ball_stream as bs
import cam_motion
import gemini
import gemini_calibration as gc
import gemini_drop_guide as gd
import read_joints
from rebot_lab.perception.orbbec import Gemini, stereo, stereo_geometry

PROFILE = dict(model="Gemini 336L", serial="TEST", firmware="mock", width=640, height=480, fps=90,
               K=[[400., 0., 320.], [0., 400., 240.], [0., 0., 1.]], baseline_m=.095,
               rectification="device", exposure=1000, gain=20, laser=False)
R = np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
T = np.array([-.44, .685, .76])
EMPTY = np.full((2, 480, 640), 24, np.uint8)


def samples():
    points = []
    for x in (.35, .44, .53):
        for y in (-.07, .07):
            for z in (.36, .48, .58):
                base = np.array([x, y, z])
                points.append(dict(base_m=base.tolist(), camera_m=(R @ base + T).tolist()))
    return dict(profile=PROFILE, points=points)


def image(centers=(240,)):
    images = EMPTY.copy()
    for y in centers:
        for im, x, gray in zip(images, (320, 270), (210, 110)):
            cv2.circle(im, (x, y), 10, gray, -1)
    return images


def dim_ball_scene():
    empty = np.full_like(EMPTY, 4)
    ball = empty.copy()
    for im, u in zip(ball, (320, 270)):
        cv2.circle(im, (u, 240), 10, 19, -1)
    return empty, ball


class TestCalibration(unittest.TestCase):
    def test_dim_ball_threshold_and_stream(self):
        # A Y8 change of exactly 15 cannot be recovered by lowering --gray alone.
        empty, ball = dim_ball_scene()
        with self.assertRaisesRegex(ValueError, "cannot isolate"):
            gc.learn(PROFILE, empty, ball, gray=(18, 200))
        for gray in (None, (18, 200)):
            appearance = gc.learn(PROFILE, empty, ball, gray=gray, pairs=[ball]*11, diff_threshold=10)
            self.assertEqual(appearance["diff_threshold"], 10)
            np.testing.assert_allclose(appearance["sample_camera_m"], [0, 0, .76], atol=1e-6)
        # The independent raw-pair gate must still reject fewer than 9 of 11 matches.
        with self.assertRaisesRegex(ValueError, "Unique ball"):
            gc.learn(PROFILE, empty, ball, gray=(18, 200), pairs=[ball]*8 + [empty]*3, diff_threshold=10)
        cal = gc.solve(dict(samples(), diff_threshold=10, boxes=appearance["boxes"]))
        loc = bs.gemini_locator(cal, appearance, PROFILE)
        loc.set_empty(*empty)
        self.assertEqual(len(loc.locate(*ball)[0]), 1)
        self.assertEqual(len(loc.locate(*empty)[0]), 0)
        with self.assertRaisesRegex(ValueError, "threshold changed"):
            bs.gemini_locator(cal, dict(appearance, diff_threshold=11), PROFILE)
        # Old files without a threshold retain the original value of 15.
        del cal["diff_threshold"], appearance["diff_threshold"]
        old = bs.gemini_locator(cal, appearance, PROFILE)
        old.set_empty(*empty)
        self.assertEqual(old.locate(*ball)[0], [])

    def test_diff_threshold_and_raw_frames_cli(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gc, "DATA", Path(tmp)), \
                patch("builtins.input", return_value=""), patch.object(gemini, "Gemini") as camera:
            camera.return_value.profile = PROFILE
            for value in ("0", "255", "-1"):
                with patch.object(sys, "argv", ["gemini.py", "learn", "--diff-threshold", value]), \
                        self.assertRaisesRegex(ValueError, "diff-threshold"):
                    gemini.main()
            camera.assert_not_called()
            target = gc.DATA / "ball.json"
            gc.write(target, {"previous": True})
            args = ["gemini.py", "learn", "--gray", "18", "200", "--diff-threshold", "10",
                    "--save-frames", "--dry-run"]
            empty, ball = dim_ball_scene()
            frames = [ball] * 8 + [empty] * 3
            with patch.object(sys, "argv", args), patch.object(gemini.time, "strftime", return_value="test"), \
                    patch.object(gemini, "fresh", side_effect=[[empty]*11, frames]), \
                    self.assertRaisesRegex(ValueError, "Unique ball"):
                gemini.main()
            self.assertEqual(gc.read(target), {"previous": True})
            self.assertEqual(gc.read(gc.DATA / "test" / "learn.json")["diff_threshold"], 10)
            with np.load(gc.DATA / "test" / "ball_frames.npz", allow_pickle=False) as raw:
                np.testing.assert_array_equal(raw["pairs"], frames)

    def test_gray_window_and_ambiguity(self):
        # A static distractor in one eye can outrank the ball without a stereo match.
        empty = np.full_like(EMPTY, 5)
        cv2.circle(empty[1], (120, 350), 10, 60, -1)
        ball = empty.copy()
        for im, u in zip(ball, (320, 270)):
            cv2.circle(im, (u, 240), 10, 35, -1)
        result = gc.learn(PROFILE, empty, ball, gray=(20, 128), pairs=[ball]*11)
        self.assertEqual([(b["g_lo"], b["g_hi"]) for b in result["boxes"]], [(20,128)]*2)
        np.testing.assert_allclose(result["sample_camera_m"], [0,0,.76], atol=1e-6)
        for limits in ((-1, 90), (50, 50), (0, 256), (40, 128)):
            with self.assertRaises(ValueError):
                gc.learn(PROFILE, empty, ball, gray=limits)
        with self.assertRaisesRegex(ValueError, "Unique ball"):
            gc.learn(PROFILE, empty, ball, gray=(20,128), pairs=[ball]*8 + [empty]*3)
        # An actual second stereo ball invalidates both calibration and learning.
        for pair in (empty, ball):
            cv2.circle(pair[0], (170,350), 10, 60, -1)
        with self.assertRaisesRegex(ValueError, "双目"):
            gc.learn(PROFILE, empty, ball, gray=(20, 128))

    def test_cli_learn_backup_dry_run_and_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gc, "DATA", Path(tmp)), \
                patch("builtins.input", return_value=""), patch.object(gemini, "Gemini") as camera:
            camera.return_value.profile = dict(PROFILE, laser=True, gain=64)
            target = gc.DATA / "ball.json"
            gc.write(target, {"previous": True})
            for mode in ("trial", "failed", "save"):
                args = ["gemini.py", "learn", "--gray", "90", "220", "--laser", "on"]
                if mode == "trial":
                    args.append("--dry-run")
                frames = [image()] * 11 if mode != "failed" else [image()] * 8 + [EMPTY] * 3
                with patch.object(sys, "argv", args), patch.object(gemini.time, "strftime", return_value=mode), \
                        patch.object(gemini, "fresh", side_effect=[[EMPTY]*11, frames]):
                    if mode == "failed":
                        with self.assertRaisesRegex(ValueError, "Unique ball"):
                            gemini.main()
                    else:
                        gemini.main()
                if mode != "save":
                    self.assertEqual(gc.read(target), {"previous": True})
            self.assertEqual(gc.read(gc.DATA / "save" / "ball.previous.json"), {"previous": True})
            self.assertIs(gc.read(target)["profile"]["laser"], True)
            self.assertEqual(gc.read(target)["boxes"][0]["g_lo"], 90)
            self.assertEqual(camera.return_value.close.call_count, 3)

    def test_camera_commands_reuse_learned_settings(self):
        profile = dict(PROFILE, laser=True, exposure=850, gain=42)
        with tempfile.TemporaryDirectory() as tmp, patch.object(gc, "DATA", Path(tmp)), \
                patch.object(gemini, "Gemini") as open_camera, patch.object(gemini, "collect"), \
                patch.object(gemini, "calibrate"), patch.object(gemini, "record"):
            gc.write(gc.DATA / "ball.json", {"profile": profile})
            for mode in ("record", "calibrate"):
                with patch.object(sys, "argv", ["gemini.py", mode]):
                    gemini.main()
                    args = open_camera.call_args.args[0]
                    self.assertEqual((args.laser, args.exposure, args.gain), ("on",850,42))
            with patch.object(sys, "argv", ["gemini.py", "calibrate", "--laser", "off"]), \
                    self.assertRaisesRegex(ValueError, "conflicts"):
                gemini.main()
            self.assertEqual(open_camera.call_count, 2)

    def test_status_and_stale_calibration(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gc, "DATA", Path(tmp)), \
                patch.object(gc, "LEVEL", Path(tmp)/"level.json"), patch.object(sys, "argv", ["gemini.py", "status"]), \
                patch.object(gemini, "Gemini", side_effect=AssertionError), \
                patch.object(read_joints, "joint_reader", side_effect=AssertionError):
            gemini.main()
            ball = gc.learn(PROFILE, EMPTY, image())
            gc.write(gc.DATA / "ball.json", ball)
            gc.write(gc.LEVEL, {"level_offset_deg": [0.]*6})
            cal = gc.solve(dict(samples(), boxes=ball["boxes"], level_deg=[0.]*6))
            gc.write(gc.DATA / "calibration.json", cal)
            gemini.main()
            gc.write(gc.LEVEL, {"level_offset_deg": [1.]*6})
            with self.assertRaisesRegex(ValueError, "leveling"):
                gemini.main()
            ball["boxes"][0]["g_lo"] += 1
            gc.write(gc.DATA / "ball.json", ball)
            with self.assertRaisesRegex(ValueError, "Ball parameters"):
                gemini.main()

    def test_fit_and_guard(self):
        cal = gc.solve(samples())
        self.assertLess(max(cal["loo_mm"]), 1e-8)
        np.testing.assert_allclose(cal["R_cam_from_base"], R, atol=1e-10)
        np.testing.assert_allclose(cal["t_cam_from_base"], T)
        gc.check_view(cal)
        with self.assertRaises(ValueError):
            gc.check_view(dict(cal, t_cam_from_base=[-.44, .3, .76]))
        bad = samples()
        bad["points"][4]["camera_m"][0] += .03
        with self.assertRaisesRegex(ValueError, "Leave-one-out"):
            gc.solve(bad)
        for p in bad["points"]:
            p["base_m"][2] = .36
        with self.assertRaisesRegex(ValueError, "spread"):
            gc.solve(bad)
        with self.assertRaisesRegex(ValueError, "at least"):
            gc.solve(dict(bad, points=bad["points"][:6]))

    def test_fk(self):
        center = gc.ball_center(gc.paddle_chain(), gc.spec.BOUNCE.DEFAULT_JOINT_POS, np.zeros(6), .8)
        np.testing.assert_allclose(center, [.44, 0., .3808], atol=.0001)
        with self.assertRaises(RuntimeError):
            gemini.read_pose(lambda: np.array([np.nan] * 6))

    def test_read_only(self):
        robot = Mock(joint_names=list(gc.spec.JOINT_NAMES), has_gripper=False, _protection=None)
        ctrl = Mock()
        motors = {name: Mock() for name in gc.spec.JOINT_NAMES}
        for i, m in enumerate(motors.values()):
            m.robstride_get_param_f32.return_value = i / 10
        robot._motor_map = motors
        robot._ctrl_map = {"controller": ctrl}
        with patch.object(read_joints, "_load_sdk_rebotarm_class", return_value=lambda config: robot):
            with read_joints.joint_reader() as read:
                np.testing.assert_allclose(read(), np.arange(6) / 10.)
        self.assertEqual([m[0] for m in robot.method_calls], ["connect"])
        ctrl.close.assert_called_once()
        for motor in motors.values():
            motor.robstride_get_param_f32.assert_called_once_with(0x7019)

    def test_rejected_confirmation_does_not_connect(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gc, "DATA", Path(tmp)), \
                patch.object(gc, "LEVEL", Path(tmp) / "level.json"), patch("builtins.input", return_value="no"), \
                patch.object(read_joints, "joint_reader") as reader:
            gc.write(gc.LEVEL, {"level_offset_deg": [0.] * 6})
            gc.write(gc.DATA / "ball.json", gc.learn(PROFILE, EMPTY, image()))
            with self.assertRaises(SystemExit):
                gemini.collect(NS(profile=PROFILE), NS(read_joints=True, face_layer_mm=.8))
            reader.assert_not_called()

    def test_saved_solve_without_camera_and_no_overwrite_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gc, "DATA", Path(tmp)), \
                patch.object(gemini, "Gemini", side_effect=AssertionError):
            gc.write(gc.DATA / "ball.json", gc.learn(PROFILE, EMPTY, image()))
            path = gc.DATA / "points.json"
            target = gc.DATA / "calibration.json"
            gc.write(path, samples())
            with patch.object(sys, "argv", ["gemini.py", "calibrate", "--from-saved", str(path)]):
                gemini.main()
                good = target.read_bytes()
                gc.write(path, dict(samples(), points=[]))
                with self.assertRaises(ValueError):
                    gemini.main()
                self.assertEqual(good, target.read_bytes())


class TestGeminiDemo(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.enter_patches()
        self.ball = gc.learn(PROFILE, EMPTY, image())
        gc.write(gc.DATA / "ball.json", self.ball)
        gc.write(gc.LEVEL, {"level_offset_deg": [0.]*6})
        (self.data / "ref.png").write_bytes(b"test")
        self.session = dict(samples(), boxes=self.ball["boxes"], reference="ref.png", level_deg=[0.]*6)
        # A camera that covers the demo, but not +70 cm.
        for row in self.session["points"]:
            row["camera_m"][1] -= .085
        self.cal = gc.solve(gc.demo_samples(self.session, []))

    def enter_patches(self):
        for key, path in (("DATA", self.data), ("LEVEL", self.data / "level.json")):
            replacement = patch.object(gc, key, path)
            replacement.start()
            self.addCleanup(replacement.stop)

    def test_explicit_saved_review_no_io_or_overwrite(self):
        from deploy_bounce import load_demo

        self.session["points"][2]["camera_m"][0] += .15
        path = self.data / "points.json"
        gc.write(path, self.session)
        gc.write(gc.calibration_path(), {"full": True})
        argv = ["gemini.py", "calibrate", "--from-saved", str(path), "--demo"]
        with patch.object(gemini, "Gemini", side_effect=AssertionError), \
                patch.object(read_joints, "joint_reader", side_effect=AssertionError):
            with patch.object(sys, "argv", argv + ["--exclude", "3"]):
                gemini.main()
            cal = load_demo()
            self.assertEqual(cal["excluded"], [3])
            self.assertEqual(cal["point_ids"][:3], [1, 2, 4])
            self.assertEqual(len(cal["points"]), 17)
            self.assertEqual(gc.read(path), self.session)
            self.assertEqual(gc.read(gc.calibration_path()), {"full": True})
            saved = gc.calibration_path(True).read_bytes()
            for reject in ([], ["0"], ["19"], ["3", "3"], list(map(str, range(1, 9)))):
                with patch.object(sys, "argv", argv + (["--exclude", *reject] if reject else [])), \
                        self.assertRaises(ValueError):
                    gemini.main()
            self.assertEqual(gc.calibration_path(True).read_bytes(), saved)
            with patch.object(sys, "argv", ["gemini.py", "calibrate", "--demo"]), self.assertRaises(SystemExit):
                gemini.main()
            with patch.object(sys, "argv", argv[:-1]+["--exclude", "3"]), self.assertRaises(SystemExit):
                gemini.main()
        gc.write(gc.LEVEL, {"level_offset_deg": [1.]*6})
        with self.assertRaisesRegex(ValueError, "leveling"):
            load_demo()

    def test_volume_is_explicit_and_checks_more_than_centre(self):
        full = gc.solve(self.session)
        with self.assertRaisesRegex(ValueError, "70 cm"):
            gc.check_view(full)
        for cal, flag in ((full, True), (self.cal, False)):
            with self.assertRaises(ValueError):
                bs.gemini_locator(cal, self.ball, PROFILE, demo=flag)
        # Centre line fits at +50 cm, but the near, upper corners do not.
        with self.assertRaisesRegex(ValueError, "越界"):
            gc.check_view(dict(self.cal, t_cam_from_base=[-.44, .51, .76]), demo=True)
        loc = bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True)
        loc.set_empty(*EMPTY)
        self.assertEqual(len(loc.locate(*image())[0]), 1)
        self.assertEqual(len(loc.locate(*image((185, 295)))[0]), 2)
        for offset in ((0, 0, .51), (0, 0, -.051), (.125, 0, .2), (0, -.13, .2)):
            self.assertFalse(loc.inside(loc.c0 + offset))
        self.assertTrue(loc.inside(loc.c0 + [.11, .11, .49]))
        self.assertEqual(len(loc._corners()), 8)
        self.assertEqual(len(loc.locate(*image((90,)))[0]), 0)
        with self.assertRaisesRegex(ValueError, "参考图"):
            (self.data / "ref.png").unlink()
            bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True)

    def test_demo_udp_is_separate(self):
        loc = bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True)
        udp = Mock()
        udp.recvfrom.side_effect = BlockingIOError()
        cam = Mock(B=.095)
        cam.grab.side_effect = [(0., 0, *EMPTY), (4., 1, *image()),
                                (4., 2, *image((185, 295))), (4., 3, *image((90,))), KeyboardInterrupt]
        a = NS(camera="gemini", no_udp=False, volume="bounce", show=False, box_src="mock")
        with patch.object(bs, "time", NS(time=Mock(side_effect=[0., 1.] + [4.] * 50), perf_counter=lambda: 0.)), \
                patch.object(bs.threading, "Thread"), patch.object(bs.cv2, "imread", return_value=EMPTY[0]), \
                patch.object(bs, "check_demo_pose") as check:
            bs.run_stream(a, cam, loc, np.asarray(PROFILE["K"]), self.cal, udp, Mock(is_set=lambda: False))
        check.assert_called_once()
        udp.sendto.assert_called_once()
        self.assertEqual(udp.sendto.call_args.args[1], ("127.0.0.1", 9874))

    def test_drop_guide_requires_live_demo_without_udp(self):
        for args in (["--camera", "gemini", "--demo"], ["--camera", "gemini", "--no-udp"],
                     ["--demo", "--no-udp"], ["--camera", "gemini", "--demo", "--no-udp", "--replay", "test"]):
            with self.subTest(args=args), patch.object(sys, "argv", ["ball_stream.py", "--drop-guide", *args]), \
                    patch.object(bs, "live", side_effect=AssertionError), \
                    patch.object(bs, "replay_gemini", side_effect=AssertionError), self.assertRaises(SystemExit):
                bs.main()
        loc = bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True)
        a = NS(camera="gemini", drop_guide=True, no_udp=True)
        with self.assertRaisesRegex(ValueError, "without UDP"):
            bs.run_stream(a, Mock(), loc, None, self.cal, Mock(), Mock())

    def test_drop_guide_stops_before_preview_on_failed_pose_check(self):
        cam = Mock(profile=PROFILE, B=.095, matrix=np.asarray(PROFILE["K"]))
        cam.grab.side_effect = [(0., 0, *EMPTY)]
        a = NS(camera="gemini", demo=True, drop_guide=True, no_udp=True)
        with patch.object(bs, "Gemini", return_value=cam), patch.object(cv2, "imread", return_value=EMPTY[0]), \
                patch.object(bs, "time", NS(time=Mock(side_effect=[0., 1., 4.]))), \
                patch.object(bs, "check_demo_pose", side_effect=RuntimeError("pose failed")), \
                patch.object(cv2, "imshow") as show, self.assertRaisesRegex(RuntimeError, "pose failed"):
            bs.live(a, self.cal, self.ball)
        show.assert_not_called()
        cam.close.assert_called_once()

    def test_drop_guide_live_processes_a_drop_between_preview_frames(self):
        gc.write(gc.calibration_path(True), self.cal)
        argv = ["ball_stream.py", "--camera", "gemini", "--demo", "--no-udp", "--drop-guide"]
        cam = Mock(profile=PROFILE, B=.095, matrix=np.asarray(PROFILE["K"]))
        falling = [(4. + i/90., i, *image((260 + 5*i,))) for i in range(8)]
        cam.grab.side_effect = [(0., 0, *EMPTY), *falling, (4. + 8/90., 8, *EMPTY)]
        clock = NS(time=Mock(side_effect=[0., 1.] + [4.1] * 50), perf_counter=lambda: 0.)
        with patch.object(sys, "argv", argv), patch.object(bs, "Gemini", return_value=cam), \
                patch.object(bs.socket, "socket") as sock, patch.object(bs.threading, "Thread"), \
                patch.object(bs, "time", clock), patch.object(cv2, "imread", return_value=EMPTY[0]), \
                patch.object(bs, "check_demo_pose") as check, patch.object(cv2, "imshow") as show, \
                patch.object(cv2, "waitKey", return_value=ord("q")), patch("builtins.print") as output:
            bs.main()
        check.assert_called_once()
        sock.assert_not_called()
        show.assert_called_once()
        self.assertEqual(show.call_args.args[0], gd.WINDOW)
        preview = show.call_args.args[1]
        self.assertTrue(np.all(preview == gd.AMBER, axis=2).any())
        self.assertEqual(sum("上次下落（8 帧）" in str(c) for c in output.call_args_list), 1)
        cam.close.assert_called_once()

    def test_drop_guide_projects_one_target_and_preserves_input(self):
        loc = bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True)
        guide = gd.DropGuide(loc)
        uv, radius = guide.project(guide.target)
        np.testing.assert_allclose(guide.target, [.44, 0., .60], atol=.0001)
        np.testing.assert_allclose(uv, [[320, 240], [270, 240]], atol=.1)
        self.assertAlmostEqual(radius, 400 * .02 / .76, places=2)
        frames = image()
        frames.flags.writeable = False
        canvas = guide.render(*frames)
        np.testing.assert_array_equal(frames, image())
        for view in (canvas[:, :gd.WIDTH], canvas[:, -gd.WIDTH:]):
            self.assertTrue(np.all(view[48:48+gd.HEIGHT] == gd.CYAN, axis=2).any())

    def test_drop_guide_reports_median_once_then_expires(self):
        guide = gd.DropGuide(bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True))
        for i in range(8):
            # One lateral outlier should not change the suggested release.
            point = guide.target + [-.056 if i != 2 else .08, -.021, -.01*i]
            self.assertIsNone(guide.update(i/90., i, [(point,)]))
        msg = guide.update(8/90., 8, [])
        self.assertIn("远离底座 5.6 cm", msg)
        self.assertIn("向左 2.1 cm", msg)
        self.assertIsNone(guide.update(4., 360, []))
        np.testing.assert_allclose(guide.last.shift_cm, [5.6, 2.1])
        self.assertIsNone(guide.update(5.1, 459, []))
        self.assertIsNone(guide.last)
        self.assertEqual(gd.directions([-1., -2.], chinese=True), ["靠近底座 1.0 cm", "向右 2.0 cm"])
        self.assertEqual(gd.directions([.1, -.1]), ["< 0.5 cm", "< 0.5 cm"])

    def test_drop_guide_rejects_broken_stationary_and_rising_tracks(self):
        loc = bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True)
        for case in ("blank", "ambiguous", "skipped", "delay", "stationary", "rising"):
            guide = gd.DropGuide(loc)
            for i in range(6):
                dz = {"stationary": 0., "rising": .01}.get(case, -.01)
                pts = [(guide.target + [0., 0., dz*i],)]
                if i == 3 and case in ("blank", "ambiguous"):
                    pts = [] if case == "blank" else pts * 2
                n = i + int(i >= 3 and case == "skipped")
                t = i/90. + (.05 if i >= 3 and case == "delay" else 0.)
                self.assertIsNone(guide.update(t, n, pts), case)
                self.assertIsNone(guide.last, case)

    def test_reference_set_uses_original_numbers(self):
        cal = gc.solve(gc.demo_samples(self.session, [2, 6]))
        gc.write(self.data / "points.json", self.session)
        for i in cal["point_ids"]:
            pair = np.hstack((np.full_like(EMPTY[0], i), EMPTY[1]))
            self.assertTrue(cv2.imwrite(str(self.data / f"{i:02d}.png"), pair))
        self.assertEqual([x[0, 0] for x in gc.demo_references(cal)], cal["point_ids"])
        with self.assertRaisesRegex(ValueError, "point_ids"):
            gc.demo_references(dict(cal, point_ids=cal["point_ids"][::-1]))
        (self.data / "03.png").write_bytes((self.data / "01.png").read_bytes())
        with self.assertRaisesRegex(ValueError, "重复"):
            gc.demo_references(cal)
        (self.data / "03.png").unlink()
        with self.assertRaisesRegex(ValueError, "03.png"):
            gc.demo_references(cal)
        (self.data / "points.json").unlink()
        with self.assertRaisesRegex(ValueError, "points.json"):
            gc.demo_references(cal)

    def test_consensus_counts_each_tile_once_and_rejects_ties(self):
        shifts = [[(120, 80, dx, 0., 1.), (200, 80, dy, 0., 1.)]
                  for dx, dy in zip([0., .1, 4., 4.1, 3.9, 4.2], [0., 0., 0., 5., 5., 5.])]
        with patch.object(cam_motion, "tile_shifts", side_effect=shifts):
            votes = cam_motion.consensus_shifts(range(len(shifts)), None)
        self.assertEqual(len(votes), 1)
        self.assertEqual(votes[0][-1], 4)
        self.assertAlmostEqual(votes[0][2], 4.05)

    def test_stereo_pose_validation_with_moving_foreground(self):
        rng = np.random.default_rng(42)
        left = rng.integers(10, 240, EMPTY[0].shape, dtype=np.uint8)
        right = np.roll(left, -50, axis=1)  # a textured plane at 0.76 m
        refs = [left.copy() for _ in range(5)]
        for ref in refs:
            ref[:, :140] = rng.integers(5, 230, (480, 140), dtype=np.uint8)
        loc = bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True)
        pose = loc.pose
        args = loc, np.asarray(PROFILE["K"]), PROFILE["baseline_m"], self.cal
        with patch.object(gc, "demo_references", return_value=refs):
            loc.set_empty(left, right)
            bs.check_demo_pose(*args, save=True)
            dest, = self.data.glob("pose_*")
            report = gc.read(dest / "pose.json")
            self.assertIs(report["passed"], True)
            self.assertLess(report["change_mm"], 1.)
            np.testing.assert_array_equal(cv2.imread(str(dest / "empty.png"), 0), np.hstack((left, right)))
            # A consistent five-pixel movement corresponds to 9.5 mm here.
            loc.set_empty(np.roll(left, 5, axis=1), np.roll(right, 5, axis=1))
            with self.assertRaisesRegex(RuntimeError, "5 mm"):
                bs.check_demo_pose(*args)
            # Even perfect agreement on a distant wall is not sufficient.
            loc.set_empty(left, np.roll(left, -8, axis=1))
            with self.assertRaisesRegex(RuntimeError, "near-field"):
                bs.check_demo_pose(*args)
        self.assertIs(loc.pose, pose)

    def test_two_spread_near_tiles_trigger_one_independent_grid(self):
        rng = np.random.default_rng(42)
        left = rng.integers(10, 240, EMPTY[0].shape, dtype=np.uint8)
        loc = bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True)
        loc.set_empty(left, left)
        args = loc, np.asarray(PROFILE["K"]), PROFILE["baseline_m"], self.cal

        def disparity(l, r, u, v, half):
            # A foreground patch covers two column centres on 6x8, three on 6x9.
            return 50. if 230 < u < 400 and v > 380 else 8.

        with patch.object(gc, "demo_references", return_value=[left]*3), \
                patch.object(cam_motion, "tile_disparity", disparity):
            bs.check_demo_pose(*args, save=True)
        report = gc.read(next(self.data.glob("pose_*/pose.json")))
        self.assertEqual((report["first_grid"]["grid"], report["first_grid"]["near"]), ([6, 8], 2))
        self.assertEqual((report["grid"], report["near"]), ([6, 9], 3))
        self.assertLess(report["grid_delta_mm"], .1)
        self.assertTrue(report["passed"])

    def test_second_grid_cannot_clear_a_shift_or_pool_weak_matches(self):
        loc = bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True)
        loc.set_empty(*EMPTY)
        args = loc, np.asarray(PROFILE["K"]), PROFILE["baseline_m"], self.cal

        def estimate(mm, near):
            return dict(ok=near >= 3, retry_grid=near == 2, grid=(6, 8), inliers=12, tiles=12,
                        near=near, reason="insufficient near matches" if near < 3 else "",
                        R=np.eye(3), t=np.array([mm / 1000., 0., 0.]), rms_px=.2, deg=0.)

        for first, second, calls in (
                (estimate(0., 2), estimate(0., 2), 2),    # 2 + 2 never qualifies
                (estimate(1., 2), estimate(-1.5, 4), 2),  # small norms but disagree in direction
                (estimate(4.5, 2), estimate(5.5, 4), 2),  # second estimate exceeds limit
                (estimate(6., 2), estimate(0., 4), 1),    # even a marginal warning blocks retry
                (estimate(6., 4), estimate(0., 4), 1),    # no retry for measured movement
                (estimate(0., 1), estimate(0., 4), 1)):   # too little depth
            with self.subTest(first=first, second=second), patch.object(gc, "demo_references", return_value=[EMPTY[0]]*3), \
                    patch.object(cam_motion, "calibration_motion", side_effect=[first, second]) as fit:
                with self.assertRaises(RuntimeError):
                    bs.check_demo_pose(*args)
                self.assertEqual(fit.call_count, calls)

    def test_demo_pose_failure_before_streaming(self):
        loc = bs.gemini_locator(self.cal, self.ball, PROFILE, demo=True)
        cam = Mock(B=.095)
        cam.grab.return_value = (0., 0, *EMPTY)
        a = NS(camera="gemini", no_udp=False, volume="bounce", show=False, box_src="mock")
        for ok, message in [(False, "不足"), (True, "5 mm")]:
            result = dict(ok=ok, reason="unverified", R=np.eye(3), t=np.zeros(3), tiles=12,
                          inliers=12, near=5, deg=0., rms_px=.1)
            udp = Mock()
            with patch.object(bs, "time", NS(time=Mock(side_effect=[0., 1., 4.]))), \
                    patch.object(bs.cv2, "imread", return_value=EMPTY[0]), \
                    patch.object(gc, "demo_references", return_value=[EMPTY[0]]*3), \
                    patch.object(cam_motion, "calibration_motion", return_value=result), \
                    patch.object(loc, "pose_change_mm", return_value=5.), \
                    patch.object(bs.threading, "Thread") as thread, self.assertRaisesRegex(RuntimeError, message):
                bs.run_stream(a, cam, loc, np.asarray(PROFILE["K"]), self.cal, udp, Mock())
            udp.sendto.assert_not_called()
            thread.assert_not_called()

    def test_saving_pose_only_in_live_diagnostics(self):
        argv = ["ball_stream.py", "--camera", "gemini", "--demo", "--save-pose"]
        for extra in ([], ["--no-udp", "--replay", "test"]):
            with patch.object(sys, "argv", argv+extra), patch.object(bs, "live") as live, \
                    self.assertRaises(SystemExit):
                bs.main()
            live.assert_not_called()

    def test_demo_controller_cli_without_hardware(self):
        from deploy_bounce import parse_args

        args = ["--backend", "real", "--policy", "test.npz"]
        normal = parse_args(args)
        self.assertEqual((normal.mode, normal.episodes, normal.max_s, normal.udp_port), ("run", 5, 30, 9870))
        demo = parse_args(args + ["--demo"])
        self.assertEqual((demo.mode, demo.episodes, demo.max_s, demo.udp_port), ("shadow", 1, 5, 9874))
        self.assertTrue(demo.no_wrist)
        for bad in (["--yes"], ["--no-blacklist"], ["--mode", "relay"], ["--sim-truth-ball"],
                    ["--max-joint-speed", "6.1"], ["--zero-tol", ".16"], ["--max-s", "6"], ["--episodes", "2"]):
            with self.assertRaises(SystemExit):
                parse_args(args + ["--demo"] + bad)

    def test_long_test_requires_explicit_single_bounded_run(self):
        from deploy_bounce import parse_args

        base = ["--backend", "real", "--policy", "test.npz"]
        run = ["--demo", "--mode", "run", "--long-test"]
        for seconds in ("10", "20", "30"):
            a = parse_args(base + run + ["--max-s", seconds])
            self.assertEqual((a.episodes, a.max_s, a.udp_port, a.start), (1, float(seconds), 9874, "drop"))
            self.assertTrue(a.no_wrist)
        invalid = [
            ["--mode", "run", "--long-test", "--max-s", "10"],
            ["--demo", "--long-test", "--max-s", "10"],
            ["--demo", "--mode", "shadow", "--long-test", "--max-s", "10"],
            ["--demo", "--mode", "run", "--max-s", "10"],
            ["--demo", "--mode", "run", "--long", "--max-s", "10"],
            run,
        ]
        invalid.extend(run + ["--max-s", s] for s in ("0", "5", "30.01", "inf", "nan"))
        for flags in (["--episodes", "2"], ["--yes"], ["--max-joint-speed", "6.1"], ["--zero-tol", ".16"],
                      ["--cams", "tracker"], ["--no-blacklist"], ["--sim-truth-ball"]):
            invalid.append(run + ["--max-s", "10"] + flags)
        with patch.object(sys, "stderr"):
            for args in invalid:
                with self.subTest(args=args), self.assertRaises(SystemExit):
                    parse_args(base + args)

    def test_long_test_still_checks_every_tick_after_five_seconds(self):
        import deploy_bounce as db

        model = db.Model()
        home, _ = model.paddle(db.HOME)
        args = db.parse_args(["--backend", "real", "--demo", "--policy", "test.npz", "--mode", "run",
                              "--long-test", "--max-s", "10", "--ekf-gravity", "9.59"])
        cal = dict(yaw_deg=0., t=[0., 0., 0.], level_offset_deg=[0.]*6)
        for reason in ("time", "ball lost (camera)", "ball outside demo volume"):
            with self.subTest(reason=reason):
                arm = Mock(_target=db.HOME.copy())
                policy = Mock(return_value=np.zeros(6))
                # The camera clock steps back at 6 s. The duration limit must not move.
                def elapsed():
                    return (arm.tick.call_count - 1) / 50.

                def now():
                    return 100. + elapsed() - (1. if elapsed() >= 6. else 0.)

                obj = db.Bouncer(arm, Mock(), now, policy, model, cal, args)
                obj.state_q = lambda: (db.HOME, np.zeros(6))

                def sense(t, pad, q):
                    obj.recent = [t]*4
                    obj.last_meas = t - (.11 if elapsed() >= 6. and reason == "ball lost (camera)" else .01)
                    x = .13 if elapsed() >= 6. and reason == "ball outside demo volume" else 0.
                    return home + [x, 0., .18], np.array([0., 0., -.6])

                obj.sense = sense
                with patch.object(db, "time", NS(monotonic=elapsed)):
                    result = obj.episode(args.max_s, False, args.wait_s)
                expected = 10 if reason == "time" else 6
                self.assertEqual((result["reason"], result["seconds"]), (reason, expected))
                self.assertEqual(policy.call_count, 50 * expected)
                np.testing.assert_allclose(arm.command.call_args.args[0], db.HOME)

    def test_demo_replay_requires_explicit_mode(self):
        d = self.data
        gc.write(d / "record.json", dict(calibration=self.cal, appearance=self.ball, profile=PROFILE,
                                         frames=[[1., 1, 0., 0], [2., 2, 0., 0]]))
        np.save(d / "empty.npy", EMPTY)
        np.array([image(), image((90,))]).tofile(d / "pairs.y8")
        with self.assertRaises(ValueError):
            bs.replay_gemini(d)
        self.assertEqual(bs.replay_gemini(d, demo=True), (1, 0))

    def test_controller_stops_before_policy_if_lost_or_outside(self):
        from deploy_bounce import Bouncer, HOME, Model

        model = Model()
        home, _ = model.paddle(HOME)
        for lost, reason in ((True, "ball lost"), (False, "outside demo")):
            arm = Mock(_target=HOME.copy())
            a = NS(demo=True, ekf_restitution=.82, ekf_gravity=9.81, meas_sigma_mm=4.)
            cal = dict(yaw_deg=0., t=[0., 0., 0.], level_offset_deg=[0.]*6)
            policy = Mock(side_effect=AssertionError)
            obj = Bouncer(arm, Mock(), lambda: 10., policy, model, cal, a)
            obj.state_q = lambda: (HOME, np.zeros(6))

            def sense(now, pad, q):
                obj.recent = [now]*4
                obj.last_meas = now - (.11 if obj.phase == "run" and lost else .01)
                height = .51 if obj.phase == "run" and not lost else .18
                return home + [0., 0., height], np.array([0., 0., -.6])

            obj.sense = sense
            result = obj.episode(2., False, 1.)
            self.assertIn(reason, result["reason"])
            policy.assert_not_called()
            for call in arm.command.call_args_list:
                np.testing.assert_allclose(call.args[0], HOME)


class TestStereo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cal = gc.solve(samples())
        cls.appearance = gc.learn(PROFILE, EMPTY, image())

    def test_inconsistent_profiles_refused(self):
        for field, value in (("serial", "OTHER"), ("width", 848), ("gain", 16), ("baseline_m", .096),
                             ("K", np.eye(3).tolist()), ("fps", 60)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bs.gemini_locator(self.cal, self.appearance, dict(PROFILE, **{field: value}))
        for bad in (dict(self.cal, passed=False), dict(self.cal, t_cam_from_base=[0, 0, 0]),
                    {"d435": {"ir1": {}}}):
            with self.assertRaises(ValueError):
                bs.gemini_locator(bad, self.appearance, PROFILE)

    def test_learn_measure_and_locate(self):
        boxes = self.appearance["boxes"]
        self.assertNotEqual(boxes[0], boxes[1])
        finders = [gc.GrayFinder(**b) for b in boxes]
        measured = gc.measure(stereo(PROFILE), finders, [image()] * 5)
        np.testing.assert_allclose(measured, [0, 0, .76], atol=1e-6)
        loc = bs.gemini_locator(self.cal, self.appearance, PROFILE)
        loc.set_empty(*EMPTY)
        one, _, _ = loc.locate(*image())
        self.assertEqual(len(one), 1)
        np.testing.assert_allclose(one[0][0], [.44, 0, .685], atol=1e-6)
        for pair in (EMPTY, image()[::-1], [image()[0], image((244,))[1]], [image()[0], EMPTY[1]]):
            self.assertEqual(loc.locate(*pair)[0], [])
        self.assertEqual(len(loc.locate(*image((200, 300)))[0]), 2)
        with self.assertRaises(ValueError):
            gc.learn(PROFILE, EMPTY, EMPTY)
        with self.assertRaises(ValueError):
            gc.measure(stereo(PROFILE), finders, [EMPTY] * 5)

    def test_projected_images_through_calibration(self):
        session = samples()
        camera = stereo(PROFILE)
        finders = [gc.GrayFinder(**box) for box in self.appearance["boxes"]]
        for row in session["points"]:
            pc = row["camera_m"]
            u, v, ur, _ = camera.project(pc)
            radius = camera.radius_px(pc, .020)
            images = EMPTY.copy()
            for im, x, gray in zip(images, (u, ur), (210, 110)):
                cv2.circle(im, (round(x*256), round(v*256)), round(radius*256), gray, -1, cv2.LINE_AA, 8)
            row["camera_m"] = gc.measure(camera, finders, [images]).tolist()
        cal = gc.solve(session)
        loc = bs.gemini_locator(cal, self.appearance, PROFILE)
        loc.set_empty(*EMPTY)
        pt = loc.locate(*image())[0][0][0]
        self.assertLess(np.linalg.norm(pt - [.44, 0, .685]), .005)

    def test_relearn_empty_command_and_controller(self):
        from deploy_bounce import Bouncer

        loc = bs.gemini_locator(self.cal, self.appearance, PROFILE)
        cam = Mock(B=.095)
        cam.grab.side_effect = [(0., 0, *EMPTY)] + [(4., i, *image()) for i in range(1, 7)] + [KeyboardInterrupt]
        udp = Mock()
        on, off = [(json.dumps(dict(cmd="learn_empty", on=x)).encode(), None) for x in (True, False)]
        udp.recvfrom.side_effect = [on] + [BlockingIOError()] * 5 + [off, BlockingIOError()]
        a = NS(camera="gemini", no_udp=False, volume="bounce", show=False, box_src="mock")
        with patch.object(bs, "time", NS(time=Mock(side_effect=[0., 1.] + [4.] * 50), perf_counter=lambda: 0.)), \
                patch.object(bs.threading, "Thread"):
            bs.run_stream(a, cam, loc, np.asarray(PROFILE["K"]), self.cal, udp, Mock(is_set=lambda: False))
        np.testing.assert_equal(loc.empty_L, image()[0])
        self.assertEqual(udp.sendto.call_count, 5)
        packet = json.loads(udp.sendto.call_args.args[0])
        pos, ray = Bouncer.to_base(None, packet)
        np.testing.assert_allclose(pos, [.44, 0., .685])
        np.testing.assert_allclose(ray, [0., 1., 0.])

    def test_stale_level_and_moved_camera(self):
        with patch.object(gc, "level_deg", return_value=np.ones(6)), self.assertRaisesRegex(ValueError, "leveling"):
            bs.gemini_locator(dict(self.cal, level_deg=[0.] * 6), self.appearance, PROFILE)
        cam = Mock(profile=PROFILE, matrix=np.asarray(PROFILE["K"]), B=.095, domain="global")
        cam.grab.return_value = (0., 0, *EMPTY)
        a = NS(camera="gemini", no_udp=True, gain=None)
        shift = dict(ok=True, R=np.eye(3), t=np.array([0., .02, 0.]))
        with patch.object(bs, "Gemini", return_value=cam), patch.object(bs.cv2, "imread", return_value=EMPTY[0]), \
                patch("cam_motion.camera_motion", return_value=shift), \
                patch.object(bs, "time", NS(time=Mock(side_effect=[0., 1., 4.]))), self.assertRaises(RuntimeError):
            bs.live(a, dict(self.cal, reference="ref.png"), self.appearance)
        cam.close.assert_called_once()

    def test_record_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(gc, "DATA", Path(tmp)), \
                patch("builtins.input", return_value=""), patch.object(gemini, "snapshot", return_value=EMPTY):
            gc.write(gc.DATA / "ball.json", self.appearance)
            gc.write(gc.DATA / "calibration.json", self.cal)
            cam = Mock(profile=PROFILE, domain="global", fps=90, skew_us=2, rejected=0, shape=(480, 640))
            cam.grab.side_effect = [(10., 1, *image()), (11., 2, *EMPTY), (12., 3, *image((200, 300)))]
            clock = Mock(monotonic=Mock(side_effect=[0, .01, .02, .03, 1, 1]), time=lambda: 12.,
                         strftime=lambda fmt: "mock")
            with patch.object(gemini, "time", clock):
                gemini.record(cam, NS(seconds=.1, show=False))
            dest = gc.DATA / "mock"
            with patch.object(bs.socket, "socket", side_effect=AssertionError):
                self.assertEqual(bs.replay_gemini(dest), (1, 1))
            row = json.loads((dest / "track.jsonl").read_text())
            self.assertEqual(set(row), {"t", "n", "ball_base", "ray"})
            self.assertEqual(row["n"], 1)
            self.assertEqual(row["t"], 10.)
            np.testing.assert_allclose(row["ray"], [0, 1, 0])
            np.testing.assert_allclose(row["ball_base"], [.44, 0., .685])
            (dest / "pairs.y8").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "truncated"):
                bs.replay_gemini(dest)

    def test_stream_unique_and_no_udp(self):
        for dry in (True, False):
            cam = Mock(profile=PROFILE, matrix=np.asarray(PROFILE["K"]), B=.095, domain="global")
            cam.grab.side_effect = [(0., 0, *EMPTY), (4., 1, *image()), (4., 2, *image((200, 300))), KeyboardInterrupt]
            a = NS(camera="gemini", no_udp=dry, volume="bounce", show=False, box_src="mock", gain=None)
            with patch.object(bs, "Gemini", return_value=cam), patch.object(bs.socket, "socket") as sock, \
                    patch.object(bs, "time", NS(time=Mock(side_effect=[0., 1., 4.] + [4.] * 20), perf_counter=lambda: 0.)):
                udp = sock.return_value.__enter__.return_value
                udp.recvfrom.side_effect = BlockingIOError()
                bs.live(a, self.cal, self.appearance)
                self.assertEqual((a.laser, a.exposure, a.gain), ("off", 1000, 20))
                if dry:
                    sock.assert_not_called()
                else:
                    udp.bind.assert_called_once_with(("127.0.0.1", 9871))
                    udp.sendto.assert_called_once()
                    packet, target = udp.sendto.call_args.args
                    self.assertEqual(target, ("127.0.0.1", 9870))
                    self.assertEqual(json.loads(packet)["n"], 1)
            cam.close.assert_called_once()

    def test_d435_locator_still_works(self):
        cal = dict(d435={"ir1": dict(R_cam_from_base=R, t_cam_from_base=T)}, points=[dict(P=[.44, 0, .38])])
        loc = bs.IrBallLocator(cal, dict(g_lo=90, g_hi=255, r_ref=10), 400, 400, 320, 240, .095)
        loc.set_empty(*EMPTY)
        np.testing.assert_allclose(loc.locate(*image())[0][0][0], [.44, 0., .685], atol=1e-6)
