"""Gemini 336L bounce calibration, in metres. No camera or motor I/O."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from drop_analysis import COLUMN_Z
from rebot_lab import spec
from rebot_lab.perception import bounce_demo
from rebot_lab.perception.orbbec import check_profile, match, stereo
from rebot_lab.urdf_fk import UrdfChain
from two_camera_capture import IR_DIFF_THRESHOLD, GrayFinder, changed, locate_ball, reference

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "logs" / "gemini"
LEVEL = ROOT / "logs" / "bounce" / "camera_to_base.json"
MIN_POINTS = 12


def calibration_path(demo=False):
    return DATA / ("calibration_demo.json" if demo else "calibration.json")


def demo_samples(samples, exclude):
    """Keep the original file and its one-based row numbers for audit. No automatic pruning."""
    if "passed" in samples or "demo" in samples:
        raise ValueError("展示模式需使用原始 points.json，不要对筛选结果重复编号。")
    rows = samples["points"]
    if (len(set(exclude)) != len(exclude)
            or any(type(i) is not int or not 1 <= i <= len(rows) for i in exclude)):
        raise ValueError("--exclude 必须为不重复的原图编号，从 1 开始。")
    if not samples.get("reference") or "boxes" not in samples:
        raise ValueError("缺少原始采点参考图或认球参数。")
    keep = [i for i in range(1, len(rows) + 1) if i not in exclude]
    return dict(samples, demo=True, excluded=sorted(exclude), point_ids=keep,
                points=[rows[i-1] for i in keep])


def demo_references(cal):
    """Original left images of the accepted poses, indexed before exclusion."""
    from hashlib import sha256

    import cv2

    folder = (DATA / cal["reference"]).parent
    source = folder / "points.json"
    if not source.is_file():
        raise ValueError(f"缺少原始采点文件 {source}，请保留完整采点目录。")
    saved = demo_samples(read(source), cal["excluded"])
    for key in ("profile", "reference", "points", "point_ids"):
        if saved[key] != cal[key]:
            raise ValueError(f"展示标定与原始采点不符 ({key})，请核对采点目录。")
    h, w = cal["profile"]["height"], cal["profile"]["width"]
    refs, seen = [], set()
    for number in saved["point_ids"]:
        path = folder / f"{number:02d}.png"
        pair = cv2.imread(str(path), cv2.IMREAD_UNCHANGED) if path.is_file() else None
        if pair is None or pair.shape != (h, 2 * w) or pair.dtype != np.uint8:
            raise ValueError(f"缺少或损坏的双目采点图 {path}，请恢复原图。")
        left = pair[:, :w].copy()
        digest = sha256(left).digest()
        if digest in seen:
            raise ValueError(f"采点左图重复 {path}，请检查原图。")
        seen.add(digest)
        refs.append(left)
    return refs


def read(path):
    if not path.is_file():
        raise ValueError(f"Missing {path}. Run tools/gemini.py learn and calibrate first.")
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def level_deg():
    values = np.array(read(LEVEL)["level_offset_deg"] if LEVEL.exists() else [0.] * 6, float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError(f"Invalid level_offset_deg in {LEVEL}")
    return values


def paddle_chain():
    return UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK)


def home_center():
    # deploy_bounce commands HOME - d. In model coordinates the pose is HOME.
    return paddle_chain().fk(spec.BOUNCE.DEFAULT_JOINT_POS)[:3, 3]


def ball_center(chain, q, offsets_deg, layer_mm):
    pose = chain.fk(np.asarray(q) + np.radians(offsets_deg))
    return pose[:3, 3] + (0.020 + layer_mm / 1000.) * pose[:3, 2]


def checked_diff_threshold(value):
    """Y8 uses an absolute difference strictly greater than this integer."""
    if type(value) is not int or not 1 <= value <= 254:
        raise ValueError("--diff-threshold 必须为 1 到 254 的整数")
    return value


def saved_diff_threshold(data):
    # Earlier ball files, calibrations and recordings always used 15.
    return checked_diff_threshold(data.get("diff_threshold", IR_DIFF_THRESHOLD))


def candidates(finder, image, empty=None, *, diff_threshold=IR_DIFF_THRESHOLD):
    mask = finder.mask(image)
    if empty is not None:
        mask &= changed(image, empty, thr=diff_threshold)
    return [(b["u"], b["v"], b["rs"]) for b in finder.candidates(mask, ellipse_center=True)]


def fit_ball(camera, empty, ball, gray=None, *, diff_threshold=IR_DIFF_THRESHOLD):
    """The difference supplies the reference centres. Calibration must also work without it."""
    checked_diff_threshold(diff_threshold)
    if gray is not None and not 0 <= gray[0] < gray[1] <= 255:
        raise ValueError("灰度范围应满足 0 <= LO < HI <= 255")
    finders, refs = [], []
    for side, bg, im in zip(("left", "right"), empty, ball):
        if gray is None:
            info, finder = reference(side, bg, im, "orange", (3., 40.), ir_diff_threshold=diff_threshold)
            if not info or "box" not in info:
                raise ValueError(f"{side}: no usable gray window. Check lighting or specify --gray LO HI.")
        else:
            info = locate_ball(bg, im, ir_diff_threshold=diff_threshold)
        if not info or not 3 <= info["r"] <= 40:
            raise ValueError(f"{side}: cannot isolate the ball. 空场差分 > {diff_threshold} 未找到合适的圆形球体。"
                             "检查两张原图、对比度和支撑物。此步在 --gray 筛选之前，可用 --diff-threshold 试采。")
        refs.append(np.array([info["u"], info["v"]]))
        if gray is not None:
            lo, hi = gray
            finder = GrayFinder(lo, hi, r_ref=info["r"])
            px = im[info["sel"] > 0]
            keep = np.mean((px >= lo) & (px <= hi)) if px.size else 0.
            print(f"[{side}] 球心 {refs[-1].round(1)} px，半径 {info['r']:.2f} px，"
                  f"灰度 {lo}..{hi} 保留 {keep:.1%}，空场单眼候选 {len(finder.candidates(finder.mask(bg)))}")
            if keep < .75:
                raise ValueError(f"{side}: 灰度范围保留的球内像素不足 75%，请检查光照和 --gray。")
        finders.append(finder)

    def hits(pair, background=(None, None)):
        left, right = [candidates(f, im, bg, diff_threshold=diff_threshold)
                       for f, im, bg in zip(finders, pair, background)]
        return [(l, r, pc) for l in left for r in right for pc, *_ in match(camera, [l], [r])]

    results = hits(empty), hits(ball), hits(ball, empty)
    counts = [len(x) for x in results]
    print("双目匹配数（空场 / 有球原图 / 有球差分）", *counts)
    if counts != [0, 1, 1]:
        raise ValueError("需要空场无双目误检，有球原图和差分图各一个球。检查反光、遮挡或 --gray。")
    for hit in (results[1][0], results[2][0]):
        for pos, ref, finder in zip(hit[:2], refs, finders):
            if np.linalg.norm(pos[:2] - ref) >= max(4., .5 * finder.r_ref):
                raise ValueError("双目匹配偏离差分球心，请保持背景不动并移开手。")
    raw, diff = results[1][0][2], results[2][0][2]
    shift = np.linalg.norm(raw - diff) * 1000
    print(f"原图与差分图球心相差 {shift:.2f} mm")
    if shift > 4:
        raise ValueError("球心偏差超过 4 mm，请让球的轮廓远离亮斑和遮挡。")
    return finders, diff


def learn(profile, empty, ball, gray=None, pairs=None, *, diff_threshold=IR_DIFF_THRESHOLD):
    camera = stereo(profile)
    finders, xyz = fit_ball(camera, empty, ball, gray, diff_threshold=diff_threshold)
    if pairs is not None:
        center = measure(camera, finders, pairs)
        delta = np.linalg.norm(center - xyz) * 1000
        print(f"{len(pairs)} 对原始帧通过静止球检查，多帧中心与差分球心相差 {delta:.2f} mm。")
        if delta > 4:
            raise ValueError("多帧位置与差分样本不一致，请检查球是否静止、是否有其他亮块。")
    return dict(profile=profile, boxes=[f.box() for f in finders], sample_camera_m=xyz.tolist(),
                diff_threshold=diff_threshold)


def measure(camera, finders, pairs):
    """A stationary ball. The arm/support may have moved since learn, so no empty-scene subtraction here."""
    points = []
    for pair in pairs:
        hits = list(match(camera, *(candidates(f, im) for f, im in zip(finders, pair))))
        if len(hits) == 1:
            points.append(hits[0][0])
    if not points or len(points) < 0.75 * len(pairs):
        raise ValueError(f"Unique ball in only {len(points)}/{len(pairs)} pairs. Check background or occlusion.")
    center = np.median(points, axis=0)
    if np.median(np.linalg.norm(points - center, axis=1)) > 0.004:
        raise ValueError("Ball unstable (>4 mm). Hold still and check contrast.")
    return center


def rigid(base, cam):
    """Least-squares proper rotation and translation, p_left = R @ p_base + t. No scale fitting."""
    b, c = base.mean(axis=0), cam.mean(axis=0)
    u, _, vt = np.linalg.svd((base - b).T @ (cam - c))
    R = vt.T @ u.T
    if np.linalg.det(R) < 0:
        vt[-1] *= -1
        R = vt.T @ u.T
    return R, c - R @ b


def solve(samples):
    stereo(samples["profile"])
    rows = samples["points"]
    base = np.asarray([p["base_m"] for p in rows], float)
    cam = np.asarray([p["camera_m"] for p in rows], float)
    if (len(rows) < MIN_POINTS or base.shape != (len(rows), 3) or cam.shape != base.shape
            or not np.isfinite([base, cam]).all() or np.any(cam[:, 2] <= 0)):
        raise ValueError(f"Need at least {MIN_POINTS} valid 3D point pairs in metres")
    # A flat grid or many repetitions near HOME can hide an inaccurate rotation.
    errors = []
    for i in range(len(rows)):
        b, c = np.delete(base, i, axis=0), np.delete(cam, i, axis=0)
        if np.linalg.svd(b - b.mean(axis=0), compute_uv=False)[-1] / np.sqrt(len(b)) < 0.012:
            raise ValueError("Insufficient 3D spread. Vary x, y and height by at least 10 cm across several points.")
        R, t = rigid(b, c)
        errors.append(float(1000 * np.linalg.norm(R @ base[i] + t - cam[i])))
    R, t = rigid(base, cam)
    med, worst = float(np.median(errors)), max(errors)
    if med >= 5 or worst >= 10:
        raise ValueError(f"Leave-one-out failed: median {med:.2f}, max {worst:.2f} mm (point {np.argmax(errors)+1})")
    return dict(samples, R_cam_from_base=R.tolist(), t_cam_from_base=t.tolist(), loo_mm=errors,
                home_m=home_center().tolist(), passed=True)


def validate_appearance(appearance, profile):
    check_profile(appearance["profile"], profile)
    saved_diff_threshold(appearance)
    if len(appearance["boxes"]) != 2:
        raise ValueError("Need separate left and right ball parameters")
    for box in appearance["boxes"]:
        if not (0 <= box["g_lo"] < box["g_hi"] <= 255 and 3 <= box["r_ref"] <= 40):
            raise ValueError("Invalid IR ball parameters. Repeat learn.")


def validate(cal, appearance, profile, live=True):
    if cal.get("passed") is not True:
        raise ValueError("Missing accepted Gemini calibration")
    if cal.get("demo"):
        if "boxes" not in cal or not cal.get("reference"):
            raise ValueError("展示标定缺少认球参数或参考图。")
        if live and not (DATA / cal["reference"]).is_file():
            raise ValueError("展示标定缺少原始采点参考图，请保留采点目录。")
        if any("joints_rad" in row for row in cal["points"]) and "level_deg" not in cal:
            raise ValueError("展示标定缺少调平记录。")
    check_profile(cal["profile"], profile)
    validate_appearance(appearance, profile)
    if "boxes" in cal and cal["boxes"] != appearance["boxes"]:
        raise ValueError("Ball parameters changed since sampling. Recalibrate Gemini with the current ball.json.")
    if saved_diff_threshold(cal) != saved_diff_threshold(appearance):
        raise ValueError("Gemini diff threshold changed since sampling. Recalibrate with the current ball.json.")
    if live and "level_deg" in cal and (not LEVEL.is_file() or not np.allclose(cal["level_deg"], level_deg(), atol=1e-5)):
        raise ValueError("Joint leveling changed since FK calibration. Recalibrate Gemini.")
    fit = solve(cal)
    for field in ("R_cam_from_base", "t_cam_from_base", "home_m"):
        if not np.allclose(fit[field], cal[field], atol=1e-7):
            raise ValueError(f"Gemini calibration mismatch: {field}")


def check_view(cal, *, demo=False):
    """Full mode checks the centre line. Demo requires the entire smaller volume in both eyes."""
    if cal.get("demo", False) is not demo:
        raise ValueError("标定模式不符，请检查 --demo 和外参文件。")
    camera = stereo(cal["profile"])
    R, t = np.array(cal["R_cam_from_base"]), np.array(cal["t_cam_from_base"])
    if demo:
        # A convex frustum containing all eight corners also contains the whole box.
        # Expand in all three axes for the ball radius and the 10 mm LOO limit.
        for corner in bounce_demo.corners(cal["home_m"], spec.BOUNCE.BALL_RADIUS + 0.010):
            pc = R @ corner + t
            if pc[2] <= 0:
                raise ValueError("展示区域位于相机后方。")
            u, v, ur, _ = camera.project(pc)
            if not (0 <= ur <= u < camera.width and 0 <= v < camera.height):
                raise ValueError("展示区域越界，双目必须覆盖拍心前后左右各 12 cm、高度 -5 到 +50 cm 和球体余量。")
        return
    for z in COLUMN_Z:
        pc = R @ (np.array(cal["home_m"]) + [0, 0, z]) + t
        if pc[2] <= 0:
            raise ValueError("Bounce column behind camera. Check base coordinates and extrinsics.")
        u, v, ur, _ = camera.project(pc)
        r = max(camera.fx, camera.fy) * 0.020 / pc[2]
        if not (r <= ur <= u < camera.width - r and r <= v < camera.height - r):
            raise ValueError(f"Both eyes must see the ball {z*100:+.0f} cm from HOME. Reposition and recalibrate.")
