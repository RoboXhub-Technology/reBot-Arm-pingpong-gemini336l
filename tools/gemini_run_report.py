"""Read one single-ball Gemini run offline. No camera, motor SDK or CAN required."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from rebot_lab import spec
from rebot_lab.urdf_fk import UrdfChain


def events(vz, relative_z):
    """Match the discrete tests in deploy_bounce.Bouncer (before CSV rounding)."""
    hits = (vz[:-1] < -0.3) & (vz[1:] > 0.3) & (relative_z[1:] < 0.06)
    tops = (vz[:-1] > 0) & (vz[1:] <= 0) & (relative_z[1:] > 0.03)
    return np.flatnonzero(hits) + 1, np.flatnonzero(tops) + 1


def read_run(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(r["shadow"] != "0" for r in rows):
        raise ValueError("需要一轮单球主动颠球的非空主 CSV")
    fields = ["t", *(f"q{i}" for i in range(1, 7)), "bz", "bvz"]
    data = np.array([[float(r[k]) for k in fields] for r in rows])
    if not np.isfinite(data).all() or np.any(np.diff(data[:, 0]) <= 0):
        raise ValueError("关节、球状态和时刻须为有限数，主 CSV 时刻须递增")
    chain = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK)
    # q1...q6 already include the leveling correction. Don't add it a second time.
    face_z = np.array([chain.fk(q)[2, 3] for q in data[:, 1:7]])
    relative_z = data[:, 7] - face_z
    hits, tops = events(data[:, 8], relative_z)
    return data[:, 0] - data[0, 0], (relative_z - spec.BOUNCE.BALL_RADIUS) * 100, hits, tops


def main():
    parser = argparse.ArgumentParser(description="离线复核一轮单球主动颠球，输入主 CSV 路径")
    parser.add_argument("csv", type=Path)
    path = parser.parse_args().csv.expanduser()
    try:
        if path.stem.endswith("_meas"):
            raise ValueError("请选择主 CSV，程序自动读取同名 _meas.csv")
        t, height, hits, tops = read_run(path)
        with path.with_name(path.stem + "_meas.csv").open(newline="", encoding="utf-8-sig") as f:
            measurements = list(csv.DictReader(f))
        counts = Counter((r["phase"], r["what"]) for r in measurements)
        ts = [float(r["t_meas"]) for r in measurements if r["phase"] == "run" and r["what"] == "stereo"]
    except (OSError, KeyError, TypeError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"策略记录 {len(t)} 条，首尾跨度 {t[-1]:.4f} s")
    print(f"估计击球 {len(hits)} 次，顶点 {len(tops)} 个")
    if len(tops):
        h = height[tops]
        print(f"顶点高度 {h.mean():.1f} ± {h.std():.1f} cm（球底相对模型拍心，均值 ± 总体标准差）")
    for (phase, what), count in sorted(counts.items()):
        print(phase, what, count)
    if len(ts) >= 2 and np.isfinite(ts).all() and np.all(np.diff(ts) > 0):
        print(f"run 阶段相邻 stereo 测量最大间隔 {np.max(np.diff(ts))*1000:.1f} ms")
    else:
        print("run 阶段的 stereo 测量不足或时间异常，无法计算间隔")
    print("CSV 已舍入。首尾跨度不含最后一个控制周期，结束原因请查终端输出。")


if __name__ == "__main__":
    main()
