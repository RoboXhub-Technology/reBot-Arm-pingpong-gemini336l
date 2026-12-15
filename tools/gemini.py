#!/usr/bin/env python3
"""Gemini 336L bounce setup. See docs/gemini_336l.md. No motor commands."""
from __future__ import annotations

import argparse
from contextlib import closing, nullcontext
from pathlib import Path
import sys
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

import gemini_calibration as gc
from rebot_lab.perception.orbbec import Gemini, add_camera_args, check_profile, stereo
from two_camera_capture import GrayFinder


def fresh(cam, count=11):
    # Discard queued frames from before the user pressed Enter.
    start = time.time()
    while cam.grab()[0] < start:
        pass
    return [cam.grab()[2:] for _ in range(count)]


def snapshot(cam):
    return np.median(fresh(cam), axis=0).astype(np.uint8)


def session_dir():
    path = gc.DATA / time.strftime("%Y%m%d_%H%M%S")
    path.mkdir(parents=True, exist_ok=False)
    return path


def check(cam, seconds, show, stream=None):
    meta = []
    begin = time.monotonic()
    while time.monotonic() - begin < seconds:
        t, n, left, right = cam.grab()
        meta.append([t, n, (time.time() - t) * 1000, cam.skew_us])
        if stream is not None:
            stream.write(left)
            stream.write(right)
        if show and len(meta) % 5 == 0:
            view = np.hstack((left, right))
            view[::40] = 128
            cv2.imshow("Gemini left | right (q / Esc)", view)
            if cv2.waitKey(1) & 255 in (ord('q'), 27):
                break
    elapsed = time.monotonic() - begin
    if not meta:
        raise ValueError("No frames captured")
    ts, idx, lat, skew = np.array(meta).T
    gaps = np.maximum(0, np.diff(idx) - 1).sum()
    print(f"{len(meta)} 对，{len(meta)/elapsed:.1f} fps，帧号缺失 {int(gaps)}，拒收 {cam.rejected}，"
          f"最大左右时差 {max(skew):.0f} µs，到达延迟 p50/p95 {np.median(lat):.1f}/{np.percentile(lat,95):.1f} ms")
    if len(ts) > 1:
        print(f"最大时间间隔 {np.diff(ts).max()*1000:.1f} ms")
    if cam.fps != 90 or len(meta)/elapsed < 88 or gaps or np.median(lat) > 20:
        print("请检查 USB、曝光和主机延迟。尚未满足颠球所需的稳定 90 fps 采集。")
    return meta


def record(cam, args):
    cal, appearance = gc.read(gc.DATA / "calibration.json"), gc.read(gc.DATA / "ball.json")
    gc.validate(cal, appearance, cam.profile)
    dest = session_dir()
    print(f"录制目录 {dest}，预计 {cam.fps * np.prod(cam.shape) * args.seconds * 2 / 1e6:.0f} MB")
    input("无球、手离开画面，回车拍空场 ")
    np.save(dest / "empty.npy", snapshot(cam))
    input("回车后开始录制，可在视野内手动抛落球 ")
    with (dest / "pairs.y8").open("wb") as stream:
        frames = check(cam, args.seconds, args.show, stream)
    gc.write(dest / "record.json", dict(profile=cam.profile, calibration=cal, appearance=appearance,
                                        frames=frames, clock=cam.domain))
    print(f"离线检查：python tools/ball_stream.py --camera gemini --replay {dest}")


def learn(cam):
    dest = session_dir()
    images = []
    for step, prompt in (("empty", "无球，手离开画面"), ("ball", "只放一颗静止球，保持背景不变，手离开画面")):
        input(prompt + "，回车采集 ")
        pair = snapshot(cam)
        cv2.imwrite(str(dest / (step + ".png")), np.hstack(pair))
        images.append(pair)
    print(f"左右图保存在 {dest}")
    result = gc.learn(cam.profile, *images)
    gc.write(gc.DATA / "ball.json", result)
    print("左右认球参数已保存。样本球心（左相机坐标，m）", np.round(result["sample_camera_m"], 4))


def read_pose(reader):
    q = reader()
    if q.shape != (6,) or not np.isfinite(q).all():
        raise RuntimeError("六轴读数不完整，停止标定。检查 CAN 和供电。")
    return q


def sample(cam, camera, finders, text, reader, chain, session):
    if reader:
        q0 = read_pose(reader)
    else:
        xyz = np.array([float(x) for x in text.replace(",", " ").split()])
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            raise ValueError("输入三个底座坐标值，单位 mm")
        base = xyz / 1000.
    pairs = fresh(cam)
    row = {}
    if reader:
        q1 = read_pose(reader)
        p0, p1 = (gc.ball_center(chain, q, session["level_deg"], session["layer_mm"]) for q in (q0, q1))
        if np.linalg.norm(p0 - p1) > 0.002:
            raise ValueError("采集时球心漂移超过 2 mm，请稳定支撑后重采")
        base = (p0 + p1) / 2.
        row["joints_rad"] = ((q0 + q1) / 2).tolist()
    pc = gc.measure(camera, finders, pairs)
    if any(np.linalg.norm(base - p["base_m"]) < 0.01 for p in session["points"]):
        raise ValueError("离已有点不足 10 mm，请换一个位置")
    return dict(row, base_m=base.tolist(), camera_m=pc.tolist()), pairs[len(pairs)//2]


def collect(cam, args):
    ball = gc.read(gc.DATA / "ball.json")
    check_profile(ball["profile"], cam.profile)
    camera = stereo(cam.profile)
    finders = [GrayFinder(**box) for box in ball["boxes"]]
    session = dict(profile=cam.profile, points=[])
    reader_context, chain = nullcontext(), None
    prompt = "输入实测球心在机械臂底座系的 x y z（mm）"
    if args.read_joints:
        from read_joints import joint_reader

        if not 0 <= args.face_layer_mm <= 5:
            raise ValueError("检查拍面附加厚度，单位 mm")
        if not gc.LEVEL.exists():
            raise ValueError("请先完成球拍调平，缺少 " + str(gc.LEVEL))
        session.update(level_deg=gc.level_deg().tolist(), layer_mm=args.face_layer_mm)
        chain = gc.paddle_chain()
        if input("将独占 can0 只读六轴，不使能电机。确认已折叠归零、支撑可靠、现场清空、手握急停，输入 yes：").strip() != "yes":
            raise SystemExit("已取消，不连接 CAN")
        reader_context = joint_reader()
        prompt = "手动摆位并稳定支撑，回车采点"
    dest = session_dir()
    print(f"至少 {gc.MIN_POINTS} 个点，前后、左右、上下都要分散。输入 undo 撤销，done 求解。保存至 {dest}")
    with reader_context as reader:
        if reader and np.any(np.abs(read_pose(reader)) > 0.15):
            raise RuntimeError("起始关节超出折叠零位 ±0.15 rad，停止读取")
        rows = session["points"]
        while True:
            text = input(f"{len(rows)+1}. {prompt}：").strip()
            if text == "done":
                break
            if text == "undo":
                if rows:
                    rows.pop()
            else:
                try:
                    row, pair = sample(cam, camera, finders, text, reader, chain, session)
                except ValueError as error:
                    print("未采纳：", error)
                    continue
                rows.append(row)
                cv2.imwrite(str(dest / f"{len(rows):02d}.png"), np.hstack(pair))
                if len(rows) == 1:
                    ref = dest / "reference_left.png"
                    if not cv2.imwrite(str(ref), pair[0]):
                        raise OSError(f"Cannot write {ref}")
                    session["reference"] = str(ref.relative_to(gc.DATA).as_posix())
                print("底座 / 相机 (mm)", *(np.round(np.array(row[k])*1000, 1) for k in ("base_m", "camera_m")))
            gc.write(dest / "points.json", session)
    return session


def calibrate(session):
    cal = gc.solve(session)
    gc.check_view(cal)
    gc.validate(cal, gc.read(gc.DATA / "ball.json"), cal["profile"])
    gc.write(gc.DATA / "calibration.json", cal)
    print(f"通过，留一验证中位数 {np.median(cal['loo_mm']):.2f} mm，最大 {max(cal['loo_mm']):.2f} mm，"
          f"已写入 {gc.DATA / 'calibration.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "learn", "calibrate", "record"):
        p = sub.add_parser(name)
        add_camera_args(p)
        if name in ("check", "record"):
            p.add_argument("--seconds", type=float, default=5 if name == "check" else 3)
            p.add_argument("--show", action="store_true")
        if name == "calibrate":
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--from-saved", type=Path, help="solve saved points.json without hardware")
            mode.add_argument("--read-joints", action="store_true", help="read-only six-axis CAN, manually supported poses")
            p.add_argument("--face-layer-mm", type=float, default=0., help="extra layer on the printed paddle (FK only)")
    a = parser.parse_args()
    if hasattr(a, "seconds") and not 0 < a.seconds < float("inf"):
        parser.error("invalid --seconds")
    if a.command == "calibrate" and a.from_saved:
        calibrate(gc.read(a.from_saved))
        return
    if a.command in ("calibrate", "record") and a.gain is None:
        a.gain = gc.read(gc.DATA / "ball.json")["profile"]["gain"]
    with closing(Gemini(a)) as cam:
        if a.command == "check":
            print("K =", cam.matrix)
            check(cam, a.seconds, a.show)
        elif a.command == "learn":
            learn(cam)
        elif a.command == "calibrate":
            calibrate(collect(cam, a))
        else:
            record(cam, a)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError, KeyError) as error:
        sys.exit(f"Gemini: {error}")
    except (KeyboardInterrupt, EOFError):
        sys.exit("已停止")
