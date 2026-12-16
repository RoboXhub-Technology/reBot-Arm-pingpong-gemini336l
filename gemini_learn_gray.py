#!/usr/bin/env python3
"""Gemini 336L 手动灰度认球。请从项目根目录运行。仅使用相机，不访问 CAN。
用 --offline 复查这个现场的左右拼接 PNG，仅 --save 允许用实拍数据更新 ball.json。
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

root = Path.cwd()
if not (root / "tools" / "gemini.py").is_file():
    raise SystemExit("请先 cd 到含 tools/gemini.py 的项目根目录。")
sys.path.insert(0, str(root / "tools"))
import gemini
import gemini_calibration as gc
from rebot_lab.perception.camera import StereoCamera
from rebot_lab.perception.orbbec import Gemini, add_camera_args, match, stereo
from two_camera_capture import GrayFinder, locate_ball


def hits(camera, finders, pair, empty=None):
    bg = (None, None) if empty is None else empty
    left, right = [gc.candidates(f, im, e) for f, im, e in zip(finders, pair, bg)]
    # 保留两个图像坐标，便于和空场差分初定位逐眼核对。
    return [(l, r, hit[0]) for l in left for r in right for hit in match(camera, [l], [r])]


def check(camera, empty, ball, gray):
    lo, hi = gray
    refs, finders = [], []
    for side, e, b in zip(("左", "右"), empty, ball):
        loc = locate_ball(e, b)
        if loc is None or not 3 <= loc["r"] <= 40:
            raise ValueError(f"{side}眼未从空场差分定位到合理大小的白球。检查球、光照和背景是否移动。")
        ref = np.array([loc["u"], loc["v"]])
        refs.append(ref)
        f = GrayFinder(lo, hi, r_ref=loc["r"])
        finders.append(f)
        px = b[loc["sel"] > 0]
        if not px.size:
            raise ValueError(f"{side}眼球体内部采样为空。")
        keep = np.mean((px >= lo) & (px <= hi))
        print(f"{side}眼差分球心 {np.round(ref, 1)} px，半径 {loc['r']:.2f} px，"
              f"球内像素保留 {keep:.1%}，空场单眼候选 {len(f.candidates(f.mask(e)))}")
        if keep < .75:
            raise ValueError(f"{side}眼灰度范围仅保留 {keep:.1%} 球内像素，请复查灰度范围和补光。")
    results = [hits(camera, finders, empty), hits(camera, finders, ball), hits(camera, finders, ball, empty)]
    counts = [len(arr) for arr in results]
    print("双目匹配数（空场 / 有球原图 / 有球差分）", *counts)
    if counts != [0, 1, 1]:
        raise ValueError("需要空场无误检，且有球原图和差分图都只匹配一个球。检查反光区域。")
    for one in results[1:]:
        left, right, xyz = one[0]
        for pos, ref, f in zip((left, right), refs, finders):
            if np.linalg.norm(pos[:2] - ref) >= max(4., .5 * f.r_ref):
                raise ValueError("双目匹配未命中差分定位的球心，请保持背景不动并移开手。")
    raw, diff = results[1][0][2], results[2][0][2]
    shift = np.linalg.norm(raw - diff) * 1000
    print(f"原图与差分定位相差 {shift:.2f} mm，差分球心（左相机坐标，m）{np.round(diff, 4)}")
    if shift > 4:
        raise ValueError("原图与差分图的球心偏差超过 4 mm。请让球的轮廓远离亮斑和遮挡。")
    return finders, diff


def offline(folder, gray):
    # 只用于复查用户这台 336L 在 640×480 模式的历史拼接图。绝不写入相机配置。
    camera = StereoCamera(640, 480, 374.40447998, 374.40447998, 327.20001221, 245.5, .09535)
    print("离线复查，使用现场日志中的 640×480 内参与 95.35 mm 基线。")
    images = []
    for name in ("empty.png", "ball.png"):
        path = folder / name
        im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if im is None or im.shape != (480, 1280) or im.dtype != np.uint8:
            raise ValueError(f"需要 1280×480 左右拼接的单通道 Y8 图像，检查 {path}")
        images.append(np.stack(np.hsplit(im, 2)))
    check(camera, *images, gray)
    print("两张静态图通过。未连接相机，未写入任何认球参数。")


def live(args):
    with closing(Gemini(args)) as cam:
        camera = stereo(cam.profile)
        dest = gemini.session_dir()
        print("原图目录", dest)
        snapshots = []
        for name, prompt in (("empty", "保留支撑物，移开球和手"), ("ball", "只放一颗静止球，手离开画面")):
            input(prompt + "，回车采集 ")
            frames = gemini.fresh(cam)
            pair = np.median(frames, axis=0).astype(np.uint8)
            if not cv2.imwrite(str(dest / (name + ".png")), np.hstack(pair)):
                raise OSError("无法保存现场图像")
            snapshots.append(pair)
        finders, xyz = check(camera, *snapshots, args.gray)
        # 使用与项目外参采点相同的无背景差分、多帧唯一性和稳定性检查。
        center = gc.measure(camera, finders, frames)
        delta = np.linalg.norm(center - xyz) * 1000
        print(f"{len(frames)} 对有球原始帧通过项目静止球检查，多帧中心与差分球心相差 {delta:.2f} mm。")
        if delta > 4:
            raise ValueError("多帧位置与差分样本不一致，请检查球是否静止、是否有其他亮块。")
        result = dict(profile=cam.profile, boxes=[f.box() for f in finders], sample_camera_m=xyz.tolist())
    if not args.save:
        print("试采通过。未更新 ball.json，重新采集时加 --save 可保存。")
        return
    path = gc.DATA / "ball.json"
    if path.exists():
        backup = dest / "ball.previous.json"
        shutil.copy2(path, backup)
        print("上一次的认球参数已备份至", backup)
    gc.write(path, result)
    print("左右认球参数已保存至", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", type=Path, metavar="DIR", help="只读复查 empty.png 和 ball.png")
    mode.add_argument("--save", action="store_true", help="实拍并验证通过后备份旧参数、写入 ball.json")
    parser.add_argument("--gray", type=int, nargs=2, default=(20, 128), metavar=("LO", "HI"),
                        help="两眼共用的 Y8 范围，默认 20 128")
    add_camera_args(parser)
    args = parser.parse_args()
    if not 0 <= args.gray[0] < args.gray[1] <= 255:
        parser.error("灰度范围应满足 0 <= LO < HI <= 255")
    print("左右眼 Y8 灰度范围", *args.gray)
    if args.offline is not None:
        offline(args.offline, args.gray)
    else:
        live(args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError, cv2.error) as exc:
        sys.exit(f"认球未通过，未更新 ball.json。{exc}")
    except (KeyboardInterrupt, EOFError):
        sys.exit("已停止。")
