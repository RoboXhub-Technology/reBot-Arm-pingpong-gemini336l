"""Synthetic SDK frames and calibration tables, no import of a physical camera backend."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab.perception.orbbec import Gemini, camera_settings, stereo_geometry


def video_profile(translation=-95., fx=400):
    return NS(get_intrinsic=lambda: NS(fx=fx, fy=400., cx=320., cy=240.),
              get_extrinsic_to=lambda other: NS(rot=np.eye(3), transform=[translation, 0, 0]),
              get_distortion=lambda: NS(model=NS(name="NONE")),
              get_width=lambda: 640, get_height=lambda: 480, get_fps=lambda: 90, get_format=lambda: "Y8")


def fake_sdk():
    keys = ["OB_PROP_" + k for k in ("LASER_BOOL", "IR_AUTO_EXPOSURE_BOOL", "IR_EXPOSURE_INT", "IR_GAIN_INT",
                                     "IR_RECTIFY_BOOL")]
    settings = dict(enumerate([True, True, 3000, 20, True]))
    device = NS(get_device_info=lambda: NS(get_name=lambda: "Gemini 336L", get_serial_number=lambda: "test",
                                            get_firmware_version=lambda: "mock"),
                is_global_timestamp_supported=lambda: True, enable_global_timestamp=Mock(),
                get_int_property_range=lambda key: NS(min=1, max=6000), is_property_supported=lambda *a: True,
                get_int_property=settings.get, get_bool_property=settings.get, set_int_property=settings.__setitem__,
                set_bool_property=settings.__setitem__)
    video = video_profile()
    modes = NS(get_count=lambda: 1, get_stream_profile_by_index=lambda i: NS(as_video_stream_profile=lambda: video),
               get_video_stream_profile=lambda *params: video)
    pipe = NS(get_device=lambda: device, get_stream_profile_list=lambda s: modes, enable_frame_sync=Mock(),
              start=Mock(), stop=Mock(), wait_for_frames=Mock())
    sdk = NS(Pipeline=lambda: pipe, Config=Mock(), OBSensorType=NS(LEFT_IR_SENSOR=1, RIGHT_IR_SENSOR=2),
             OBFormat=NS(Y8="Y8"), OBFrameAggregateOutputMode=NS(FULL_FRAME_REQUIRE=1),
             OBPropertyID=NS(**dict(zip(keys, settings))), OBPermissionType=NS(PERMISSION_READ=1, PERMISSION_WRITE=2))
    return sdk, pipe, settings


def pair(index, skew=0, delay=.012, laser=None):
    def frame(right):
        return NS(get_timestamp_us=lambda: index * 11111 + (skew if right else 0),
                  get_global_timestamp_us=lambda: round((100 - delay) * 1e6),
                  get_index=lambda: index, get_data=lambda: np.full(640*480, 2 if right else 1, np.uint8),
                  has_metadata=lambda k: laser is not None, get_metadata_value=lambda k: laser)
    return NS(get_left_ir_frame=lambda: frame(False), get_right_ir_frame=lambda: frame(True))


class TestOrbbec(unittest.TestCase):
    def setUp(self):
        self.a = NS(width=640, height=480, fps=90, exposure=1000, gain=30, latency_ms=None)
        self.sdk, self.pipe, self.settings = fake_sdk()
        self.original = self.settings.copy()
        self.pipe.wait_for_frames.side_effect = [pair(i) for i in range(1, 37)]
        for change in (patch.dict(sys.modules, {"pyorbbecsdk": self.sdk}),
                       patch("rebot_lab.perception.orbbec.time.time", return_value=100.)):
            change.start()
            self.addCleanup(change.stop)

    def test_global_frames_and_cleanup(self):
        self.a.laser = "off"  # Boolean-only firmware
        cam = Gemini(self.a)
        self.assertIs(cam.profile["laser"], False)
        self.assertEqual(cam.profile["baseline_m"], .095)
        self.assertEqual(list(self.settings.values()), [False, False, 1000, 30, True])
        self.pipe.enable_frame_sync.assert_called_once()
        self.assertEqual(self.sdk.Config.return_value.enable_stream.call_count, 2)
        self.pipe.get_device().enable_global_timestamp.assert_called_once_with(True)
        self.pipe.wait_for_frames.side_effect = [
            None, pair(37, 2000), pair(34, delay=.010), pair(38, delay=.2), pair(39, delay=-.002),
            pair(40, delay=.013), pair(41, 200, .009)]
        t, n, left, right = cam.grab()
        self.assertAlmostEqual(t, 99.991)
        self.assertEqual(n, 41)
        self.assertEqual(cam.skew_us, 200)
        self.assertEqual(cam.rejected, 6)
        self.assertEqual(left.shape, (480, 640))
        self.assertTrue((left == 1).all() and (right == 2).all())
        cam.close()
        cam.close()
        self.pipe.stop.assert_called_once()
        self.assertEqual(self.settings, self.original)

    def test_default_integer_control_and_auto_restore(self):
        self.sdk.OBPropertyID.OB_PROP_LASER_CONTROL_INT = 5
        self.settings[5] = 2
        self.sdk.OBFrameMetadataType = NS(LASER_STATUS=30)
        self.pipe.wait_for_frames.side_effect = [pair(i, laser=1) for i in range(1, 37)] + [pair(37, delay=.009, laser=0)]
        self.a.gain = None
        cam = Gemini(self.a)
        self.assertEqual(self.settings[5], 1)
        self.assertIs(cam.profile["laser"], True)
        self.assertEqual(cam.profile["gain"], 64)
        self.assertEqual(cam.laser_status, 1)
        with self.assertRaisesRegex(RuntimeError, "LASER_STATUS"):
            cam.grab()
        cam.close()
        self.assertEqual(self.settings, {**self.original, 5: 2})

    def test_laser_frame_mismatch_at_start_cleans_up(self):
        self.sdk.OBFrameMetadataType = NS(LASER_STATUS=30)
        self.pipe.wait_for_frames.side_effect = [pair(i, laser=0) for i in range(1, 37)]
        with self.assertRaisesRegex(RuntimeError, "LASER_STATUS"):
            Gemini(self.a)
        self.pipe.stop.assert_called_once()
        self.assertEqual(self.settings, self.original)

    def test_integer_property_refused(self):
        self.sdk.OBPropertyID.OB_PROP_LASER_CONTROL_INT = 5
        self.settings[5] = 2
        dev = self.pipe.get_device()
        dev.set_int_property = lambda k, v: None if k == 5 else self.settings.__setitem__(k, v)
        with self.assertRaisesRegex(RuntimeError, "read back"):
            Gemini(self.a)
        self.pipe.stop.assert_called_once()
        self.assertEqual(self.settings, {**self.original, 5: 2})

    def test_unsupported_laser_is_not_silently_accepted(self):
        self.pipe.get_device().is_property_supported = lambda k, p: k != 0
        with self.assertRaisesRegex(RuntimeError, "LASER_CONTROL_INT"):
            Gemini(self.a)
        self.pipe.stop.assert_called_once()
        self.assertEqual(self.settings, self.original)

    def test_inherit_camera_settings_or_reject_before_start(self):
        profile = dict(width=640, height=360, fps=60, exposure=800, gain=48, laser=False)
        opts = NS()
        camera_settings(opts, profile)
        self.assertEqual(vars(opts), dict(profile, laser="off"))
        for k, value in (("gain", 64), ("exposure", 1000), ("laser", "on"), ("fps", 90)):
            with self.assertRaisesRegex(ValueError, "conflicts"):
                camera_settings(NS(**{k: value}), profile)
        with self.assertRaisesRegex(ValueError, "Unknown saved laser"):
            camera_settings(NS(), dict(profile, laser=None))

    def test_device_clock_fallback_only_when_explicit(self):
        self.pipe.get_device().is_global_timestamp_supported = lambda: False
        with self.assertRaisesRegex(RuntimeError, "Global clock"):
            Gemini(self.a)
        self.pipe.start.assert_not_called()
        self.a.latency_ms = 20
        cam = Gemini(self.a)
        self.assertAlmostEqual(cam.last_t, 100 - .020 + .011111)
        self.assertEqual(cam.domain, "estimated")
        cam.close()

    def test_invalid_gain_restores_properties(self):
        self.a.gain = 9000
        with self.assertRaisesRegex(ValueError, "outside"):
            Gemini(self.a)
        self.pipe.stop.assert_called_once()
        self.assertEqual(self.settings, self.original)

    def test_bad_mode_rejected(self):
        self.a.width = 848
        with self.assertRaisesRegex(ValueError, "Available"):
            Gemini(self.a)
        self.pipe.start.assert_not_called()

    def test_baseline_and_rectification(self):
        for t in (95, -.095, -50, np.nan):
            with self.assertRaises(ValueError):
                stereo_geometry(video_profile(t), video_profile(), (640, 480), True)
        with self.assertRaises(ValueError):
            stereo_geometry(video_profile(), video_profile(fx=390), (640, 480), True)
        K, B, maps = stereo_geometry(video_profile(), video_profile(fx=390), (640, 480), False)
        self.assertAlmostEqual(B, .095)
        self.assertGreater(K[0, 0], 0.)
        self.assertEqual(maps[0][0].shape[:2], (480, 640))
