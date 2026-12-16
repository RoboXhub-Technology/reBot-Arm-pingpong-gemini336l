#!/usr/bin/env python3
"""Live ball position for the bounce controller: D435i or Gemini 336L infrared stereo -> ROBOT BASE frame
(D435i: logs/calib/cams_to_base.json, Gemini: logs/gemini/calibration.json) -> UDP to real/deploy_bounce.py --cams calib.

    python tools/ball_stream.py            # live, sends to 127.0.0.1:9870
    python tools/ball_stream.py --show     # + a window (left infrared, candidates)
    python tools/ball_stream.py --camera gemini --no-udp --show  # Gemini setup: docs/gemini_336l.md
    python tools/ball_stream.py --camera gemini --demo --no-udp --drop-guide  # unpowered practice drops
    python tools/ball_stream.py --replay logs/camera/two_cam/20261206_213724
                                                                          # offline check on a recording

The rule is the same as in the drop recordings (tools/two_camera_capture.py + tools/drop_analysis.py), nothing else:
  1. each infrared image: pixels in the ball's grey-level window AND changed vs the EMPTY scene (no ball, arm at
     home) -> blobs of the ball's size and roundness = candidates
  2. every left x right candidate pair on the same image row -> 3D point (disparity) -> robot base frame
  3. exactly ONE such point inside the work volume above the paddle (+-20 cm around it, -5 ... +70 cm above the
     face) = the ball -> sent; none or several -> nothing is sent for that frame (never a guess)
On D435i the grey-level window and ball size come from the newest recording or --box. Gemini uses tools/gemini.py
learn. The empty scene is taken at start, and again whenever real/deploy_bounce.py asks for it
({"cmd": "learn_empty"} on UDP 9871, sent while the arm holds the home pose with an empty paddle).

Message (JSON, one per frame with a ball): {"t": exposure time (s, host clock), "ball_base": [x, y, z] (m),
"ray": unit vector camera -> ball (base frame; the stereo error is along it), "n": frame number}.
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack, closing
import json
import socket
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))
from drop_analysis import COLUMN_HALF, COLUMN_Z, column, in_column  # noqa: E402  (same work volume)

# lob rally (real/deploy_return.py): the corridor from the player to the paddle, robot base frame (m)
RETURN_BOX = ((0.25, 1.15), (-0.45, 0.65), (0.05, 1.30))  # player at 1.0-1.4 m: their hand / racket stays out
from two_camera_capture import GrayFinder, changed  # noqa: E402  (same ball rule)
from rebot_lab.perception import bounce_demo  # noqa: E402
from rebot_lab.perception.orbbec import Gemini, add_camera_args, camera_settings, match, stereo  # noqa: E402
import gemini_calibration as gc  # noqa: E402

CAL = ROOT / "logs" / "calib" / "cams_to_base.json"
DEPLOY = ("127.0.0.1", 9870)
CMD_PORT = 9871
DEMO_POSE_LIMIT_MM = 5.0
DEMO_GRID_AGREEMENT_MM = 2.0


def newest_box():
    """Grey-level window + ball radius from the newest infrared recording's step 2."""
    for d in sorted((ROOT / "logs" / "camera" / "two_cam").glob("2*"), reverse=True):
        f = d / "summary.json"
        if not f.exists():
            continue
        try:
            S = json.loads(f.read_text())
        except ValueError:
            continue
        box = ((S.get("ref") or {}).get("d435") or {}).get("box")
        if S.get("d435_mode") == "ir" and box and "g_lo" in box:
            return box, d.name
    return None, None


class IrBallLocator:
    """Candidates in both infrared images -> base-frame points inside the work volume."""

    def __init__(self, cal: dict, box: dict, fx: float, fy: float, cx: float, cy: float, B: float, shape=(480, 848),
                 volume: str = "bounce", right_box=None, camera=None):
        self.camera = camera
        self.diff_threshold = gc.saved_diff_threshold(cal) if camera is not None else None
        ir = cal if camera else cal["d435"]["ir1"]
        self.R_cal, self.t_cal = np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"])
        self.fx, self.fy, self.cx, self.cy, self.B = fx, fy, cx, cy, B
        self.shape = shape
        self.fin = GrayFinder(box["g_lo"], box["g_hi"], r_ref=box.get("r_ref"))
        self.fin_right = GrayFinder(**right_box) if right_box else self.fin
        self.margin = 2.5 * (box.get("r_ref") or 20.0)
        self.c0 = np.asarray(cal["home_m"]) if camera else column(cal)
        self.volume = volume  # "bounce": +-20 cm around the paddle; "return": RETURN_BOX
        self.empty_L = self.empty_R = None
        self.set_pose(self.R_cal, self.t_cal)

    def inside(self, p) -> bool:
        if self.volume == "demo":
            return bounce_demo.inside(p, self.c0)
        if self.volume == "return":
            return all(lo < x < hi for x, (lo, hi) in zip(p, RETURN_BOX))
        return in_column(p, self.c0)

    def _corners(self):
        if self.volume == "demo":
            return list(bounce_demo.corners(self.c0))
        if self.volume == "return":
            return [np.array([x, y, z]) for x in RETURN_BOX[0] for y in RETURN_BOX[1] for z in RETURN_BOX[2]]
        return [self.c0 + np.array([sx * COLUMN_HALF, sy * COLUMN_HALF, z])
                for sx in (-1, 1) for sy in (-1, 1) for z in COLUMN_Z]

    def set_pose(self, R, t):
        """Camera pose (base -> left infrared) + the regions of interest that follow from it; swapped in one go
        (the live loop may be reading it)."""
        R, t = np.asarray(R, float), np.asarray(t, float)
        H, W = self.shape
        uvL, uvR = [], []
        for p in self._corners():  # the work volume projected into each image (+ a ball radius of margin)
            pc = R @ p + t
            if pc[2] < 0.05:  # behind / beside the camera: clip to a near plane
                pc = pc * (0.05 / max(pc[2], 1e-6)) if pc[2] > 0 else np.array([np.sign(pc[0]) * 10, pc[1], 0.05])
            u, v = self.fx * pc[0] / pc[2] + self.cx, self.fy * pc[1] / pc[2] + self.cy
            uvL.append((u, v))
            uvR.append((u - self.fx * self.B / pc[2], v))
        m = self.margin

        def roi(uv):
            uv = np.array(uv)
            x0, y0 = int(max(0, uv[:, 0].min() - m)), int(max(0, uv[:, 1].min() - m))
            x1, y1 = int(min(W, uv[:, 0].max() + m)), int(min(H, uv[:, 1].max() + m))
            return x0, y0, x1, y1

        self.pose = (R, t, -R.T @ t, roi(uvL), roi(uvR))

    def pose_change_mm(self, R, t, *, reference=None):
        """Displacement of the point 15 cm above the paddle relative to a reference or the current pose."""
        Rc, tc = self.pose[:2] if reference is None else reference
        p = self.c0 + np.array([0.0, 0.0, 0.15])
        return float(1000 * np.linalg.norm((Rc @ p + tc) - (R @ p + t)))

    def set_empty(self, L, R):
        self.empty_L, self.empty_R = L.copy(), R.copy()

    def _cands(self, img, empty, roi, finder):
        x0, y0, x1, y1 = roi
        crop = img[y0:y1, x0:x1]
        if not crop.size:
            return []
        m = finder.mask(crop)
        if empty is not None:
            m &= changed(crop, empty[y0:y1, x0:x1], thr=self.diff_threshold)
        return [(c["u"] + x0, c["v"] + y0, c["rs"])
                for c in finder.candidates(m, ellipse_center=self.camera is not None)]

    def locate(self, L, R):
        """-> (list of (p_base, uL, vL, rs) inside the work volume, n_left, n_right)."""
        Rc, tc, _, roiL, roiR = self.pose
        cl = self._cands(L, self.empty_L, roiL, self.fin)
        cr = self._cands(R, self.empty_R, roiR, self.fin_right) if cl else []
        pts = []
        if self.camera:
            for pc, u, v, rs in match(self.camera, cl, cr):
                pb = Rc.T @ (pc - tc)
                if self.inside(pb):
                    pts.append((pb, u, v, rs))
            return pts, len(cl), len(cr)
        for uL, vL, rs in cl:
            for uR, vR, _ in cr:
                disp = uL - uR
                if abs(vL - vR) < 4 and 2.0 < disp < 150:
                    Z = self.fx * self.B / disp
                    pc = np.array([(uL - self.cx) * Z / self.fx, (vL - self.cy) * Z / self.fy, Z])
                    pb = Rc.T @ (pc - tc)
                    if self.inside(pb):
                        pts.append((pb, uL, vL, rs))
        return pts, len(cl), len(cr)

    def message(self, t, p, n):
        ray = p - self.pose[2]
        return {"t": float(t), "ball_base": [round(float(x), 5) for x in p],
                "ray": [round(float(x), 4) for x in ray / np.linalg.norm(ray)], "n": int(n)}


def gemini_locator(cal, appearance, profile, live=True, *, demo=False):
    gc.validate(cal, appearance, profile, live)
    gc.check_view(cal, demo=demo)
    k = stereo(profile)
    left, right = appearance["boxes"]
    return IrBallLocator(cal, left, k.fx, k.fy, k.cx, k.cy, k.baseline, (k.height, k.width),
                         volume="demo" if demo else "bounce", right_box=right, camera=k)


def replay_gemini(d, *, demo=False):
    data = gc.read(d / "record.json")
    loc = gemini_locator(data["calibration"], data["appearance"], data["profile"], live=False, demo=demo)
    empty = np.load(d / "empty.npy", allow_pickle=False)
    if empty.shape != (2, *loc.shape) or empty.dtype != np.uint8:
        raise ValueError("Invalid empty frames")
    loc.set_empty(*empty)
    frames = data["frames"]
    raw = d / "pairs.y8"
    count = 2 * loc.shape[0] * loc.shape[1]
    if not frames or raw.stat().st_size != count * len(frames):
        raise ValueError("Empty or truncated Gemini recording")
    hits = ambiguous = 0
    ms = []
    with raw.open("rb") as stream, (d / "track.jsonl").open("w", encoding="utf-8") as output:
        for t, n, _, _ in frames:
            pair = np.frombuffer(stream.read(count), np.uint8).reshape(2, *loc.shape)
            start = time.perf_counter()
            pts, _, _ = loc.locate(*pair)
            ms.append(1000 * (time.perf_counter() - start))
            if len(pts) == 1:
                hits += 1
                print(json.dumps(loc.message(t, pts[0][0], n)), file=output)
            elif pts:
                ambiguous += 1
    print(f"{len(frames)} 帧，唯一球 {hits}，多个候选 {ambiguous}，处理 p95 {np.percentile(ms, 95):.1f} ms，"
          f"轨迹 {d / 'track.jsonl'}，未发送 UDP")
    return hits, ambiguous


# ----------------------------------------------------------------------------------------------------------------
def replay(d: Path, cal: dict, box: dict) -> None:
    """Offline: the saved frame pairs of a recording through the live code, compared with the analysis."""
    S = json.loads((d / "summary.json").read_text())
    Ki = S["d435_intrinsics"]
    loc = IrBallLocator(cal, box, Ki["fx"], Ki["fy"], Ki["ppx"], Ki["ppy"], S["baseline_m"])
    eL, eR = cv2.imread(str(d / "d435_empty.jpg"), 0), cv2.imread(str(d / "d435R_empty.jpg"), 0)
    loc.set_empty(eL, eR)
    fL = {int(f.name.split("_")[0]): f for f in (d / "d435").glob("*.jpg")}
    fR = {int(f.name.split("_")[0]): f for f in (d / "d435R").glob("*.jpg")}
    both = sorted(set(fL) & set(fR))
    from drop_analysis import stereo_points_gated

    tl = np.array(S["d435"]["t"], float)
    ref = {int(np.argmin(np.abs(tl - x[0]))): x[1] for x in stereo_points_gated(S, cal)}  # by frame index
    n1 = namb = n0 = agree = 0
    err, ms = [], []
    for i in both:
        L, R = cv2.imread(str(fL[i]), 0), cv2.imread(str(fR[i]), 0)
        t0 = time.perf_counter()
        pts, _, _ = loc.locate(L, R)
        ms.append(1000 * (time.perf_counter() - t0))
        r = ref.get(i)
        if len(pts) == 1:
            n1 += 1
            if r is not None:
                agree += 1
                err.append(np.linalg.norm(pts[0][0] - r))
        elif pts:
            namb += 1
        else:
            n0 += 1
    print(f"{d.name}: {len(both)} saved frame pairs (JPEG): exactly one ball {n1}, several {namb}, none {n0}; "
          f"the analysis had a ball in {sum(i in ref for i in both)} of them")
    if err:
        print(f"  same frames: {agree}; live vs analysis 3D difference median {1000 * np.median(err):.1f} mm, "
              f"90 % {1000 * np.percentile(err, 90):.1f} mm (JPEG vs raw frames)")
    print(f"  processing per frame pair: median {np.median(ms):.1f} ms, 95 % {np.percentile(ms, 95):.1f} ms "
          f"(budget 11.1 ms at 90 fps); ROI left {loc.pose[3]}, right {loc.pose[4]}")


# ----------------------------------------------------------------------------------------------------------------
class IrPair:
    """Both D435i infrared cameras, 848x480 @ 90, laser off, fixed exposure / gain (same as the recordings)."""

    def __init__(self, exposure: int, gain: int):
        import pyrealsense2 as rs

        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 90)
        cfg.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 90)
        prof = self.pipe.start(cfg)
        s = prof.get_device().first_depth_sensor()
        s.set_option(rs.option.emitter_enabled, 0)
        s.set_option(rs.option.enable_auto_exposure, 0)
        s.set_option(rs.option.exposure, exposure)
        s.set_option(rs.option.gain, gain)
        vp = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        vp2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        self.K = vp.get_intrinsics()
        self.B = float(abs(vp.get_extrinsics_to(vp2).translation[0]))
        for _ in range(20):
            self.pipe.wait_for_frames(2000)

    def grab(self):
        fs = self.pipe.wait_for_frames(2000)
        fl, fr = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
        self.domain = str(fl.get_frame_timestamp_domain())
        return (fl.get_timestamp() / 1000.0, fl.get_frame_number(), np.asanyarray(fl.get_data()).copy(),
                np.asanyarray(fr.get_data()).copy())

    def close(self):
        self.pipe.stop()


def live(a, cal: dict, box: dict) -> None:
    with ExitStack() as stack:
        if a.camera == "gemini":
            camera_settings(a, box["profile"])
            if a.fps != 90 and not a.no_udp:
                raise ValueError("Gemini bounce requires 90 fps. Use --no-udp for other profiles.")
            cam = stack.enter_context(closing(Gemini(a)))
            loc = gemini_locator(cal, box, cam.profile, demo=getattr(a, "demo", False))
            Kir = cam.matrix
        else:
            cam = stack.enter_context(closing(IrPair(1000 if a.exposure is None else a.exposure,
                                                     80 if a.gain is None else a.gain)))
            K = cam.K
            loc = IrBallLocator(cal, box, K.fx, K.fy, K.ppx, K.ppy, cam.B, volume=a.volume)
            Kir = np.array([[K.fx, 0, K.ppx], [0, K.fy, K.ppy], [0, 0, 1.0]])
        out = None
        if not a.no_udp:
            out = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_DGRAM))
            out.bind(("127.0.0.1", CMD_PORT))
            out.setblocking(False)
        stop = threading.Event()
        stack.callback(stop.set)
        run_stream(a, cam, loc, Kir, cal, out, stop)


def check_demo_pose(loc, K, baseline, cal, *, save=False):
    """Verify before starting detection or sending any measurement. Never rebase the extrinsics."""
    from cam_motion import calibration_motion, moved_pose

    refs = gc.demo_references(cal)
    print(f"正在用 {len(refs)} 张有效采点图核验展示机位……", flush=True)
    depth = (loc.R_cal @ loc.c0 + loc.t_cal)[2]
    r = calibration_motion(K, baseline, refs, loc.empty_L, loc.empty_R, depth)
    # A hand or the folded arm can straddle a window boundary. Resample the
    # same frame once with narrower windows. Never pool votes across grids.
    first_pose = None
    if not r["ok"] and r.get("retry_grid"):
        first_pose = moved_pose(loc.R_cal, loc.t_cal, r["R"], r["t"])
        first_mm = loc.pose_change_mm(*first_pose)
        if not np.isfinite(first_mm) or first_mm >= DEMO_POSE_LIMIT_MM:
            r["reason"] = "两块近景不足以确认机位，初估偏差无效或达到 5 mm"
        else:
            print("6×8 网格仅有 2 个分散近景图块，使用同一帧和原始采点图独立核验 6×9 网格。", flush=True)
            first = {k: r[k] for k in ("grid", "tiles", "inliers", "near", "reason")}
            r = calibration_motion(K, baseline, refs, loc.empty_L, loc.empty_R, depth, tiles=(6, 9))
            r["first_grid"] = dict(first, estimate_mm=first_mm)
    change = None
    if r["ok"]:
        pose = moved_pose(loc.R_cal, loc.t_cal, r["R"], r["t"])
        change = loc.pose_change_mm(*pose)
        if not np.isfinite(change):
            raise RuntimeError("展示机位偏差无效。")
        if first_pose is not None:
            delta = loc.pose_change_mm(*pose, reference=first_pose)
            if not np.isfinite(delta):
                raise RuntimeError("两组机位估计差值无效。")
            r["grid_delta_mm"] = delta
            print(f"两组网格在拍心上方 15 cm 处的估计相差 {delta:.2f} mm。")
            if delta >= DEMO_GRID_AGREEMENT_MM and change < DEMO_POSE_LIMIT_MM:
                r.update(ok=False, reason="两组网格估计相差达到 2 mm")
                change = None
    if save:
        dest = gc.DATA / f"pose_{time.time_ns()}"
        dest.mkdir(parents=True, exist_ok=False)
        if not cv2.imwrite(str(dest / "empty.png"), np.hstack((loc.empty_L, loc.empty_R))):
            raise OSError(f"保存机位核验图失败 {dest}")
        report = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in r.items()}
        gc.write(dest / "pose.json", dict(report, change_mm=change, reference=cal["reference"],
                                         point_ids=cal["point_ids"],
                                         passed=change is not None and change < DEMO_POSE_LIMIT_MM))
        print(f"机位诊断目录 {dest}")
    print(f"机位核验：一致图块 {r['inliers']}/{r['tiles']}，其中近景 {r.get('near', 0)}。")
    if change is None:
        raise RuntimeError(f"背景不足以核验展示机位（{r['reason']}）。保持折叠空拍，人离开画面，检查遮挡和原图。")
    print(f"拍心上方 15 cm 处估计偏差 {change:.2f} mm，旋转 {r['deg']:.3f}°，重投影 RMS {r['rms_px']:.2f} px。")
    if change >= DEMO_POSE_LIMIT_MM:
        raise RuntimeError("展示机位偏差达到 5 mm，已停止。请检查相机和底座固定，确认移位后需重新标定。")
    print("展示机位核验通过，沿用原标定。", flush=True)


def run_stream(a, cam, loc, Kir, cal, out, stop):
    from cam_motion import camera_motion, moved_pose

    gemini = a.camera == "gemini"
    demo = loc.volume == "demo"
    guide = None
    if getattr(a, "drop_guide", False):
        if not (gemini and demo and a.no_udp and out is None):
            raise ValueError("--drop-guide requires Gemini demo diagnostics without UDP")
        import gemini_drop_guide

        guide = gemini_drop_guide.DropGuide(loc)
    ref_ir = None
    if gemini and cal.get("reference"):
        path = gc.DATA / cal["reference"]
        ref_ir = cv2.imread(str(path), 0)
        if ref_ir is None or ref_ir.shape != loc.shape:
            raise ValueError(f"Missing or invalid Gemini calibration reference: {path}")
    elif not gemini and cal.get("ref_frames", {}).get("ir"):
        ref_ir = cv2.imread(cal["ref_frames"]["ir"], 0)

    def measure_motion(L, R):
        """-> (corrected pose or None, result dict). The D435i's motion since the calibration, from the background."""
        if ref_ir is None:
            return None, {"ok": False, "reason": "no calibration reference image"}
        r = camera_motion(Kir, cam.B, ref_ir, L, R)
        if not r["ok"]:
            return None, r
        return moved_pose(loc.R_cal, loc.t_cal, r["R"], r["t"]), r

    # empty scene: now, and again on {"cmd": "learn_empty"} from the deploy (arm at home, paddle empty)
    learning = None

    def take_empty(frames):
        L = np.median(np.array([f[0] for f in frames]), axis=0).astype(np.uint8)
        R = np.median(np.array([f[1] for f in frames]), axis=0).astype(np.uint8)
        loc.set_empty(L, R)

    def cmd_rx():
        nonlocal learning
        while out is not None:
            try:
                m = json.loads(out.recvfrom(4096)[0])
            except BlockingIOError:
                return
            except ValueError:
                continue
            if isinstance(m, dict) and m.get("cmd") == "learn_empty":
                if m.get("on"):
                    learning = []
                elif learning is not None:
                    if len(learning) >= 5:
                        take_empty(learning)
                        print(f"\n已重新拍无球画面（{len(learning)} 帧，机械臂在初始姿态）", flush=True)
                    learning = None

    print("开始时请确认：拍子上没有球、手不在画面里（3 秒）……", flush=True)
    fr = deque(maxlen=21)
    t_end = time.time() + 3.0
    while time.time() < t_end:
        _, _, L, R = cam.grab()
        fr.append((L, R))
    take_empty(fr)
    fr.clear()
    # Startup uses the calibration images. Gemini's ongoing monitor uses the verified empty scene.
    if not demo:
        pose, r = measure_motion(loc.empty_L, loc.empty_R)
    if demo:
        check_demo_pose(loc, Kir, cam.B, cal, save=getattr(a, "save_pose", False))
        ref_ir = loc.empty_L
    elif gemini:
        if pose is None:
            print(f"背景不足以核验 Gemini 外参（{r.get('reason')}），请确认相机和底座未移动。")
        elif loc.pose_change_mm(*pose) >= 5.0:
            raise RuntimeError("Gemini 与标定时相比偏差超过 5 mm，检查固定并重标定。")
        # Monitor subsequent shifts against the empty scene, never auto-adjust the Gemini extrinsics.
        ref_ir = loc.empty_L
    elif pose is None:
        print(f"！没能确认 D435i 和标定时是否一致（{r.get('reason')}）：按原标定运行。"
              "如果相机被大幅挪动过，要重新标定（real/calibrate_cams.py）")
    else:
        ch = loc.pose_change_mm(*pose)
        if ch < 1.5:
            print(f"D435i 和标定时一致（转 {r['deg']:.2f}°、移 {r['mm']:.1f} mm，{r['inliers']}/{r['tiles']} 块背景吻合）")
        else:
            loc.set_pose(*pose)
            print(f"D435i 和标定时相比转了 {r['deg']:.2f}°、移了 {r['mm']:.1f} mm（{r['inliers']}/{r['tiles']} 块背景吻合）："
                  f"已自动修正（拍子上方的球位置变化 {ch:.0f} mm）")
        if r["deg"] > 5.0 or r["mm"] > 60:
            print("！相机动得很多：修正可能不准，建议重新标定（real/calibrate_cams.py）")

    # every 5 s in the background: the same check on the newest frames; a new pose is taken only when two checks in a
    # row agree (a hand or the arm in front of the background must not move the calibration)
    latest = {"pair": None}
    watch = {"pending": None, "fails": 0}

    def watcher():
        while not stop.wait(5.0):
            pair = latest["pair"]
            if pair is None:
                continue
            pose, r = measure_motion(*pair)
            if pose is None:
                watch["pending"] = None
                watch["fails"] += 1
                if watch["fails"] == 3:
                    print(f"\n！连续 3 次没能确认相机的位置（{r.get('reason')}）：画面被挡住了？", flush=True)
                continue
            watch["fails"] = 0
            ch = loc.pose_change_mm(*pose)
            if ch < 3.0:
                watch["pending"] = None
                continue
            prev = watch["pending"]
            if prev is not None and float(1000 * np.linalg.norm((prev[0] @ loc.c0 + prev[1]) - (pose[0] @ loc.c0 + pose[1]))) < 2.0:
                if gemini:
                    stop.set()
                    return
                loc.set_pose(*pose)
                watch["pending"] = None
                print(f"\n！D435i 被碰了：转 {r['deg']:.2f}°、移 {r['mm']:.1f} mm（相对标定），已自动修正（球位置变化 {ch:.0f} mm）。"
                      "无球画面已过时：下次启动部署程序时会重拍", flush=True)
            else:
                watch["pending"] = pose

    threading.Thread(target=watcher, daemon=True).start()
    deploy = (DEPLOY[0], bounce_demo.PORT) if demo else DEPLOY
    max_age = bounce_demo.MAX_AGE if demo else 0.15
    half, heights = (bounce_demo.HALF, bounce_demo.Z) if demo else (COLUMN_HALF, COLUMN_Z)
    if demo and not guide:
        print("Gemini 展示模式，仅配合 deploy_bounce.py --demo 使用。")
    if guide:
        print("放球辅助：保持机械臂折叠失能，不要启动控制端。站在底座后面朝向拍心，左右以此方向为准。")
        print(f"在左右图中将白球对准青色圆环，练习目标为底座坐标 {np.round(100 * guide.target, 1)} cm。"
              "橙圈是当前球心，橙点是最近的下落轨迹。按 q 或 Esc 退出。", flush=True)
    print(f"无球画面已拍。左红外亮度 {loc.fin.g_lo}–{loc.fin.g_hi}、球半径约 {loc.fin.r_ref or 0:.1f} px（来自 {a.box_src}）；"
          + (f"工作空间（回球）：x {RETURN_BOX[0]}、y {RETURN_BOX[1]}、z {RETURN_BOX[2]} m（从人到拍子的通道）"
             if a.volume == "return" else
             f"工作空间：拍子中心 {np.round(loc.c0, 3)} 周围 ±{100 * half:.0f} cm、拍面上方 "
             f"{100 * heights[0]:.0f}…{100 * heights[1]:.0f} cm")
          + (f"\n发送到 {deploy[0]}:{deploy[1]}。" if out else "\n仅诊断，未开启 UDP。") + "Ctrl+C 结束。", flush=True)

    if not gemini and "global" not in getattr(cam, "domain", "global").lower():
        print(f"！D435i 时间戳不是主机时钟（{cam.domain}）：部署程序会把所有测量当成过期的")
    n = n1 = namb = 0
    ms, lat = deque(maxlen=200), deque(maxlen=200)
    last_print = time.time()
    last_count = 0
    last_fn = None
    gaps = 0
    show_every = 9
    try:
        while True:
            t, fn, L, R = cam.grab()
            if stop.is_set():
                raise RuntimeError("Gemini 背景连续两次提示相机移动，已停止。检查固定并重新标定。")
            if last_fn is not None and fn > last_fn + 1:
                gaps += fn - last_fn - 1
            last_fn = fn
            latest["pair"] = (L, R)
            cmd_rx()
            if learning is not None and len(learning) < 21:
                learning.append((L, R))
            t0 = time.perf_counter()
            pts, nl, nr = loc.locate(L, R)
            ms.append(1000 * (time.perf_counter() - t0))
            n += 1
            if len(pts) == 1:
                n1 += 1
                if out is not None and (not gemini or 0 <= time.time() - t < max_age):
                    out.sendto(json.dumps(loc.message(t, pts[0][0], fn)).encode(), deploy)
                lat.append(1000 * (time.time() - t))
            elif pts:
                namb += 1
            if guide:
                summary = guide.update(t, fn, pts)
                if summary:
                    print(f"\n{summary}", flush=True)
                if n % show_every == 0:
                    cv2.imshow(gemini_drop_guide.WINDOW, guide.render(L, R))
                    if cv2.waitKey(1) & 255 in (ord("q"), 27):
                        break
            elif a.show and n % show_every == 0:
                img = cv2.cvtColor(L, cv2.COLOR_GRAY2BGR)
                x0, y0, x1, y1 = loc.pose[3]
                cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (80, 80, 80), 1)
                for p, u, v, rs in pts:
                    cv2.circle(img, (int(u), int(v)), int(max(3, rs)), (0, 255, 0) if len(pts) == 1 else (0, 0, 255), 2)
                txt = (f"ball {100 * (pts[0][0][2] - loc.c0[2]):.0f} cm above the face" if len(pts) == 1
                       else ("no ball" if not pts else f"{len(pts)} candidates: not used"))
                cv2.putText(img, txt, (10, 25), 0, 0.7, (0, 255, 255), 2)
                cv2.imshow("ball_stream (left infrared)", img)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if time.time() - last_print > 2.0:
                rate = (n - last_count) / (time.time() - last_print)
                last_count = n
                last_print = time.time()
                detail = f" 拒收 {cam.rejected}" if gemini else ""
                if a.no_udp and len(pts) == 1:
                    detail += f" 球心(m) {np.round(pts[0][0], 4)}"
                print(f"\r{n} 帧 {rate:.1f} fps：恰好一个球 {100 * n1 / n:.0f}%、几个候选（不发） {100 * namb / n:.0f}%；"
                      f"处理 {np.median(ms):.1f} ms/帧（95% {np.percentile(ms, 95):.1f}）；"
                      f"端到端 {np.median(lat) if lat else float('nan'):.0f} ms；相机丢帧 {gaps}{detail}   ",
                      end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        print(f"\n结束：{n} 帧，恰好一个球 {n1}，几个候选 {namb}，相机丢帧 {gaps}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", choices=["d435", "gemini"], default="d435")
    ap.add_argument("--demo", action="store_true", help="Gemini only: restricted 50 cm view, UDP 9874")
    ap.add_argument("--save-pose", action="store_true", help="save startup empty.png and pose.json (--demo --no-udp)")
    ap.add_argument("--drop-guide", action="store_true",
                    help="live stereo drop targets and horizontal correction (--camera gemini --demo --no-udp)")
    ap.add_argument("--no-udp", action="store_true", help="diagnostics only, no sockets")
    ap.add_argument("--show", action="store_true", help="window: left infrared image with the candidates (10 Hz)")
    ap.add_argument("--box", type=Path, default=None,
                    help="JSON with g_lo, g_hi, r_ref (default: the newest infrared recording's step 2)")
    add_camera_args(ap)
    ap.add_argument("--replay", type=Path, default=None, help="offline check on a recording directory")
    ap.add_argument("--volume", choices=["bounce", "return"], default="bounce",
                    help="return: the whole corridor from the player to the paddle (real/deploy_return.py)")
    a = ap.parse_args()
    if a.save_pose and not (a.camera == "gemini" and a.demo and a.no_udp and not a.replay):
        ap.error("--save-pose requires a live --camera gemini --demo --no-udp check")
    if a.drop_guide and not (a.camera == "gemini" and a.demo and a.no_udp and not a.replay):
        ap.error("--drop-guide requires a live --camera gemini --demo --no-udp check")
    if a.camera == "gemini":
        if a.volume != "bounce" or a.box:
            ap.error("Gemini supports bounce only. Use tools/gemini.py learn instead of --box.")
        if a.replay:
            replay_gemini(a.replay, demo=a.demo)
            return
        a.box_src = "logs/gemini/ball.json"
        live(a, gc.read(gc.calibration_path(a.demo)), gc.read(gc.DATA / "ball.json"))
        return
    if a.demo:
        ap.error("--demo requires --camera gemini")
    if a.laser is not None:
        ap.error("--laser requires --camera gemini")
    if not CAL.exists():
        raise SystemExit("没有外参标定 logs/calib/cams_to_base.json：先运行 real/calibrate_cams.py")
    cal = json.loads(CAL.read_text())
    if a.box is not None:
        box, a.box_src = json.loads(a.box.read_text()), a.box.name
    elif a.replay is not None:
        box, a.box_src = json.loads((a.replay / "summary.json").read_text())["ref"]["d435"]["box"], a.replay.name
    else:
        box, a.box_src = newest_box()
        if box is None:
            raise SystemExit("找不到红外录制的认球参数：先录一次（real/goto_pose.py --backend real --record 25），或给 --box")
    if a.replay is not None:
        replay(a.replay, cal, box)
        return
    live(a, cal, box)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, KeyError, OSError) as error:
        sys.exit(f"ball_stream: {error}")
    except KeyboardInterrupt:
        sys.exit("已停止")
