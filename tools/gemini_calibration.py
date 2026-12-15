"""Gemini 336L bounce calibration, in metres. No camera or motor I/O."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from drop_analysis import COLUMN_Z
from rebot_lab import spec
from rebot_lab.perception.orbbec import check_profile, match, stereo
from rebot_lab.urdf_fk import UrdfChain
from two_camera_capture import GrayFinder, changed, reference

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "logs" / "gemini"
LEVEL = ROOT / "logs" / "bounce" / "camera_to_base.json"
MIN_POINTS = 12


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


def candidates(finder, image, empty=None):
    mask = finder.mask(image)
    if empty is not None:
        mask &= changed(image, empty)
    return [(b["u"], b["v"], b["rs"]) for b in finder.candidates(mask, ellipse_center=True)]


def learn(profile, empty, ball):
    boxes = []
    for side, bg, im in zip(("left", "right"), empty, ball):
        info, finder = reference(side, bg, im, "orange", (3., 40.))  # gray path ignores colour
        if not info or not info.get("on_ball") or not 3 <= info["r"] <= 40:
            raise ValueError(f"{side}: cannot isolate the ball. Check contrast, lighting and empty scene.")
        boxes.append(finder.box())
    camera = stereo(profile)
    points = list(match(camera, *(candidates(GrayFinder(**box), im, bg)
                                  for box, im, bg in zip(boxes, ball, empty))))
    if len(points) != 1:
        raise ValueError(f"Expected one stereo ball, got {len(points)}. Check IR alignment and background.")
    return {"profile": profile, "boxes": boxes, "sample_camera_m": points[0][0].tolist()}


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


def validate(cal, appearance, profile, live=True):
    if cal.get("passed") is not True:
        raise ValueError("Missing accepted Gemini calibration")
    check_profile(cal["profile"], profile)
    check_profile(appearance["profile"], profile)
    if live and "level_deg" in cal and not np.allclose(cal["level_deg"], level_deg(), atol=1e-5):
        raise ValueError("Joint leveling changed since FK calibration. Recalibrate Gemini.")
    fit = solve(cal)
    for field in ("R_cam_from_base", "t_cam_from_base", "home_m"):
        if not np.allclose(fit[field], cal[field], atol=1e-7):
            raise ValueError(f"Gemini calibration mismatch: {field}")
    for box in appearance["boxes"]:
        if not (0 <= box["g_lo"] < box["g_hi"] <= 255 and 3 <= box["r_ref"] <= 40):
            raise ValueError("Invalid IR ball parameters. Repeat learn.")
    if len(appearance["boxes"]) != 2:
        raise ValueError("Need separate left and right ball parameters")


def check_view(cal):
    """The vertical centre line (with a ball radius on each side) must fit both images."""
    camera = stereo(cal["profile"])
    R, t = np.array(cal["R_cam_from_base"]), np.array(cal["t_cam_from_base"])
    for z in COLUMN_Z:
        pc = R @ (np.array(cal["home_m"]) + [0, 0, z]) + t
        if pc[2] <= 0:
            raise ValueError("Bounce column behind camera. Check base coordinates and extrinsics.")
        u, v, ur, _ = camera.project(pc)
        r = max(camera.fx, camera.fy) * 0.020 / pc[2]
        if not (r <= ur <= u < camera.width - r and r <= v < camera.height - r):
            raise ValueError(f"Both eyes must see the ball {z*100:+.0f} cm from HOME. Reposition and recalibrate.")
