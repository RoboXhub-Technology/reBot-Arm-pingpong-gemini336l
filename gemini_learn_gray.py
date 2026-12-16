#!/usr/bin/env python3
"""兼容旧命令。新采集可使用 python tools/gemini.py learn --gray 20 128。
用 --offline 复查这个现场的左右拼接 PNG，仅 --save 允许用实拍数据更新 ball.json。
"""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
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
from rebot_lab.perception.orbbec import Gemini, add_camera_args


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
    gc.fit_ball(camera, *images, gray)
    print("两张静态图通过。未连接相机，未写入任何认球参数。")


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
        with closing(Gemini(args)) as cam:
            gemini.learn(cam, args.gray, save=args.save)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, KeyError, cv2.error) as exc:
        sys.exit(f"Gemini: {exc}")
    except (KeyboardInterrupt, EOFError):
        sys.exit("已停止。")
