"""Gemini 336L stereo IR. SDK imports and all device I/O are confined to live capture."""
from __future__ import annotations

import time
from contextlib import ExitStack

import cv2
import numpy as np

from .camera import StereoCamera


def check_profile(saved, actual):
    """Do not mix calibration, ball appearance or recordings from different sessions/settings."""
    for key in ("model", "serial", "firmware", "width", "height", "fps", "rectification", "exposure", "gain", "laser"):
        if key not in saved or saved[key] != actual[key]:
            raise ValueError(f"Gemini {key} changed ({saved.get(key)} -> {actual[key]}). Check settings and recalibrate.")
    if (not np.allclose(saved["K"], actual["K"], atol=1e-3)
            or not np.isclose(saved["baseline_m"], actual["baseline_m"], atol=1e-6, rtol=0)):
        raise ValueError("Gemini intrinsics or baseline changed. Recalibrate.")


def stereo(profile):
    K = np.asarray(profile["K"], float)
    if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0
            or not 0.085 < profile["baseline_m"] < 0.105 or "336L" not in profile["model"].upper()
            or not profile["serial"]):
        raise ValueError("Invalid Gemini 336L profile")
    return StereoCamera(profile["width"], profile["height"], K[0, 0], K[1, 1], K[0, 2], K[1, 2],
                        profile["baseline_m"])


def match(camera, left, right):
    """Rectified candidates (u, v, radius) -> plausible 40 mm balls in left-camera coordinates."""
    for u, v, r in left:
        for ur, vr, rr in right:
            if abs(v - vr) >= 3 or u - ur <= 2:
                continue
            pc = camera.triangulate(u, v, ur, vr)
            expected = camera.fx * 0.020 / pc[2]
            if all(0.55 * expected < radius < 1.45 * expected for radius in (r, rr)):
                yield pc, u, v, r


def _intrinsics(p):
    k = p.get_intrinsic()
    K = np.array([[k.fx, 0, k.cx], [0, k.fy, k.cy], [0, 0, 1]], float)
    if not np.isfinite(K).all() or min(k.fx, k.fy) <= 0:
        raise ValueError("Invalid IR intrinsics")
    return K


def _distortion(p):
    d = p.get_distortion()
    if d.model.name == "NONE":
        return np.zeros(5)
    if d.model.name not in ("BROWN_CONRADY", "BROWN_CONRADY_K6"):
        raise ValueError(f"Unsupported raw IR distortion {d.model}. Use rectified IR in Orbbec Viewer.")
    coeff = [d.k1, d.k2, d.p1, d.p2, d.k3]
    if d.model.name == "BROWN_CONRADY_K6":
        coeff.extend([d.k4, d.k5, d.k6])
    return np.array(coeff, float)


def stereo_geometry(left, right, size, rectified):
    """Return shared pinhole K, positive baseline in metres and optional OpenCV remap tables."""
    ext = left.get_extrinsic_to(right)
    t = np.asarray(ext.transform, float).reshape(3) * 1e-3  # Orbbec gives mm
    R = np.asarray(ext.rot, float).reshape(3, 3)
    if (not 0.085 < -t[0] < 0.105 or not np.isfinite(t).all() or np.linalg.norm(t[1:]) > 0.005
            or not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or np.linalg.det(R) < 0):
        raise ValueError(f"Unexpected 336L left→right transform (m) {t}. Check device, stream order and units.")
    Kl, Kr = _intrinsics(left), _intrinsics(right)
    if rectified:
        # Applying the factory distortion AGAIN to rectified images corrupts disparity.
        if not np.allclose(Kl, Kr, atol=0.1):
            raise ValueError("Rectified IR profiles have different intrinsics. Check device calibration.")
        return Kl, float(np.linalg.norm(t)), None
    dl, dr = _distortion(left), _distortion(right)
    if (rectified is None and not np.any(dl) and not np.any(dr) and np.allclose(Kl, Kr)
            and np.allclose(R, np.eye(3), atol=1e-5) and np.linalg.norm(t[1:]) < 1e-5):
        return Kl, float(-t[0]), None
    r1, r2, p1, p2, *_ = cv2.stereoRectify(Kl, dl, Kr, dr, size, R, t.reshape(3, 1),
                                           flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    K = p1[:, :3].copy()
    B = float(-p2[0, 3] / K[0, 0])
    if not 0.085 < B < 0.105:
        raise ValueError("Invalid rectified baseline")
    maps = [cv2.initUndistortRectifyMap(k, d, r, K, size, cv2.CV_16SC2)
            for k, d, r in ((Kl, dl, r1), (Kr, dr, r2))]
    return K, B, maps


DEFAULTS = dict(width=640, height=480, fps=90, exposure=1000, gain=64, laser="on")


def add_camera_args(parser):
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--fps", type=int)
    parser.add_argument("--exposure", type=int, help="manual IR exposure (device units)")
    parser.add_argument("--gain", type=int, help="manual IR gain")
    parser.add_argument("--laser", choices=("on", "off"), help="Gemini IR projector (check/learn: on, otherwise saved)")
    parser.add_argument("--latency-ms", type=float, help="only for devices without reliable global time: measured "
                        "minimum capture→receive latency, for explicitly estimating host time from the device clock")


def camera_settings(args, saved=None):
    """Resolve unset Gemini options before opening a camera. Reject accidental overrides."""
    for key, default in DEFAULTS.items():
        value = default if saved is None else saved[key]
        if key == "laser" and saved is not None:
            if not isinstance(value, bool):
                raise ValueError("Unknown saved laser state. Repeat python tools/gemini.py learn --laser on --gray 20 128.")
            value = "on" if value else "off"
        requested = getattr(args, key, None)
        if requested is None:
            setattr(args, key, value)
        elif saved is not None and requested != value:
            raise ValueError(f"--{key} {requested} conflicts with ball.json ({value}). Repeat learn and calibrate.")


def _laser(stack, device, sdk, enabled):
    """Prefer the 336L integer switch. Preserve the original mode, including Auto (2)."""
    perm = sdk.OBPermissionType
    for name, kind in (("LASER_CONTROL_INT", "int"), ("LASER_BOOL", "bool")):
        key = getattr(sdk.OBPropertyID, "OB_PROP_" + name, None)
        if key is None or not device.is_property_supported(key, perm.PERMISSION_READ):
            continue
        get = getattr(device, f"get_{kind}_property")
        old = get(key)
        wanted = int(enabled) if kind == "int" else enabled
        if old != wanted and not device.is_property_supported(key, perm.PERMISSION_WRITE):
            continue

        def verify(value):
            actual = get(key)
            if actual != value:
                raise RuntimeError(f"{name}: expected {value}, read back {actual}. Check laser settings in Viewer.")

        if old != wanted:
            put = getattr(device, f"set_{kind}_property")

            def change(value):
                put(key, value)
                time.sleep(.12)
                verify(value)

            stack.callback(change, old)
            change(wanted)
        return name, lambda: verify(wanted)
    raise RuntimeError("Cannot set and verify Gemini laser. Check LASER_CONTROL_INT / LASER_BOOL in SDK and firmware.")


def _change(stack, device, sdk, name, kind, value):
    """Change supported settings only for this session. Never silently fall back to auto exposure."""
    key = getattr(sdk.OBPropertyID, 'OB_PROP_' + name)
    if not device.is_property_supported(key, sdk.OBPermissionType.PERMISSION_READ):
        raise RuntimeError(f"Camera does not expose {name}. Check firmware and SDK.")
    get, set_ = getattr(device, f"get_{kind}_property"), getattr(device, f"set_{kind}_property")
    old = get(key)
    if value is not None and old != value:
        if kind == "int":
            bounds = device.get_int_property_range(key)
            if not bounds.min <= value <= bounds.max:
                raise ValueError(f"{name}={value} outside [{bounds.min}, {bounds.max}]")
        stack.callback(set_, key, old)
        set_(key, value)
        if get(key) != value:
            raise RuntimeError(f"Device did not apply {name}={value}")
    return get(key)


class Gemini:
    """A pair has the same interface as IrPair.grab(): (host seconds, frame, left Y8, right Y8)."""

    def __init__(self, args):
        camera_settings(args)
        try:
            import pyorbbecsdk as sdk
        except ImportError as error:
            raise RuntimeError("Cannot import pyorbbecsdk. Install requirements-gemini.txt and check SDK libraries.") from error
        self.stack = ExitStack()
        try:
            self._start(sdk, args)
        except BaseException:
            self.close()
            raise

    def _start(self, sdk, a):
        self.pipe = sdk.Pipeline()
        dev = self.pipe.get_device()
        info = dev.get_device_info()
        name, serial = info.get_name(), info.get_serial_number()
        if "336L" not in name.upper() or not serial:
            raise ValueError(f"Expected a Gemini 336L with serial number, got {name!r}")
        self.shape = (a.height, a.width)
        self.fps = a.fps
        cfg = sdk.Config()
        streams = []
        for sensor in (sdk.OBSensorType.LEFT_IR_SENSOR, sdk.OBSensorType.RIGHT_IR_SENSOR):
            profiles = self.pipe.get_stream_profile_list(sensor)
            modes = []
            for i in range(profiles.get_count()):
                p = profiles.get_stream_profile_by_index(i).as_video_stream_profile()
                if p.get_format() == sdk.OBFormat.Y8:
                    modes.append((p.get_width(), p.get_height(), p.get_fps()))
            if getattr(a, "command", None) == "check":
                print(f"{sensor} Y8 (width, height, fps): {sorted(set(modes))}")
            if (a.width, a.height, a.fps) not in modes:
                raise ValueError(f"{sensor}: no requested Y8 profile. Available (w,h,fps): {modes}. Check USB 3.")
            profile = profiles.get_video_stream_profile(a.width, a.height, sdk.OBFormat.Y8, a.fps)
            cfg.enable_stream(profile)
            streams.append(profile)
        cfg.set_frame_aggregate_output_mode(sdk.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
        self.pipe.enable_frame_sync()
        self.latency = a.latency_ms
        if self.latency is None:
            if not dev.is_global_timestamp_supported():
                raise RuntimeError("Global clock unavailable. Measure latency before specifying --latency-ms.")
            dev.enable_global_timestamp(True)
        elif not 0 < self.latency < 100:
            raise ValueError("--latency-ms must be between 0 and 100")
        self.pipe.start(cfg)
        self.stack.callback(self.pipe.stop)
        _change(self.stack, dev, sdk, "IR_AUTO_EXPOSURE_BOOL", "bool", False)
        exposure = _change(self.stack, dev, sdk, "IR_EXPOSURE_INT", "int", a.exposure)
        gain = _change(self.stack, dev, sdk, "IR_GAIN_INT", "int", a.gain)
        laser = a.laser == "on"
        switch, verify_laser = _laser(self.stack, dev, sdk, laser)
        self.laser_key = getattr(getattr(sdk, "OBFrameMetadataType", None), "LASER_STATUS", None)
        self.laser_status = None
        flag = sdk.OBPropertyID.OB_PROP_IR_RECTIFY_BOOL
        rect = dev.get_bool_property(flag) if dev.is_property_supported(flag, sdk.OBPermissionType.PERMISSION_READ) else None
        self.matrix, self.B, self.maps = stereo_geometry(*streams, (a.width, a.height), rect)
        self.profile = dict(serial=serial, model=name, firmware=info.get_firmware_version(), width=a.width,
                            height=a.height, fps=a.fps, K=self.matrix.tolist(), baseline_m=self.B,
                            rectification="opencv" if self.maps else "device", exposure=exposure, gain=gain, laser=laser)
        stereo(self.profile)
        self.domain = "global" if self.latency is None else "estimated"
        self.offset, self.last_t, self.last_hw, self.rejected = None, 0., -1, 0
        # Estimate a device→host offset from the shortest delay, never stamp queued frames as 'now'.
        offsets = []
        for _ in range(35):
            l, _, now = self._pair()
            offsets.append(now - l.get_timestamp_us() * 1e-6)
        if self.latency is not None:
            self.offset = min(offsets) - self.latency * 1e-3
        self.grab(timeout=5)
        verify_laser()
        props = sdk.OBPropertyID
        if (dev.get_bool_property(props.OB_PROP_IR_AUTO_EXPOSURE_BOOL)
                or dev.get_int_property(props.OB_PROP_IR_EXPOSURE_INT) != exposure
                or dev.get_int_property(props.OB_PROP_IR_GAIN_INT) != gain):
            raise RuntimeError("IR exposure/gain changed after laser setup. Check the device settings.")
        status = self.laser_status if self.laser_status is not None else "unavailable (property verified)"
        print(f"{name} {a.width}x{a.height}@{a.fps} Y8, baseline {self.B*1000:.2f} mm, "
              f"exposure {exposure}, gain {gain}, clock {self.domain}, rectification {self.profile['rectification']}, "
              f"laser {a.laser} ({switch}), LASER_STATUS={status}")

    def _pair(self):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            fs = self.pipe.wait_for_frames(200)
            if fs is not None:
                l, r = fs.get_left_ir_frame(), fs.get_right_ir_frame()
                if l is not None and r is not None and abs(l.get_timestamp_us() - r.get_timestamp_us()) <= 1000:
                    return l, r, time.time()
            self.rejected += 1
        raise RuntimeError("No synchronized IR pair (max skew 1 ms). Check USB 3, profiles and frame sync.")

    def grab(self, timeout=1.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            l, r, now = self._pair()
            hw = l.get_timestamp_us()
            stamp = l.get_global_timestamp_us() * 1e-6 if self.offset is None else hw * 1e-6 + self.offset
            if hw <= self.last_hw or stamp <= self.last_t or not 0 <= now - stamp < 0.15:
                self.rejected += 1
                continue
            self.last_hw, self.last_t = hw, stamp
            self.skew_us = abs(hw - r.get_timestamp_us())
            if self.laser_key is not None and l.has_metadata(self.laser_key):
                self.laser_status = int(l.get_metadata_value(self.laser_key))
                if self.laser_status != int(self.profile["laser"]):
                    raise RuntimeError(f"Unexpected LASER_STATUS={self.laser_status}. Check Gemini projector.")
            frames = [np.frombuffer(f.get_data(), np.uint8).reshape(self.shape) for f in (l, r)]
            if self.maps is not None:
                frames = [cv2.remap(im, *m, cv2.INTER_LINEAR) for im, m in zip(frames, self.maps)]
            else:
                frames = [im.copy() for im in frames]
            return stamp, int(l.get_index()), *frames
        raise RuntimeError("No fresh IR frame. Check global timestamp, USB latency and host clock.")

    def close(self):
        self.stack.close()
