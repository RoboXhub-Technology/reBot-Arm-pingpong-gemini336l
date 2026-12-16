"""Read-only Gemini display. Uses ball_stream's accepted observations, never a motor pose or command."""
from __future__ import annotations

from collections import deque
from typing import NamedTuple

import cv2
import numpy as np

from rebot_lab import spec
from rebot_lab.perception import bounce_demo


WINDOW = "Gemini 336L | Drop guide"
CYAN, AMBER, WHITE, MUTED = (230, 219, 66), (58, 181, 255), (250, 247, 241), (178, 160, 143)
WIDTH, HEIGHT = 500, 372  # each infrared pane


class Drop(NamedTuple):
    time: float
    shift_cm: np.ndarray
    path: np.ndarray


def directions(delta_cm, chinese=False):
    """Correction in the base frame as viewed from behind the arm."""
    names = (("远离底座", "靠近底座"), ("向左", "向右")) if chinese else (
        ("away from base", "toward base"), ("left", "right"))
    result = []
    for axis, d, (plus, minus) in zip(("前后", "左右"), delta_cm, names):
        if abs(d) < .5:
            result.append(f"{axis}偏差不足 0.5 cm" if chinese else "< 0.5 cm")
        else:
            name = plus if d > 0 else minus
            result.append(f"{name} {abs(d):.1f} cm" if chinese else f"{abs(d):.1f} cm {name}")
    return result


class DropGuide:
    """Measure every frame, including brief drops occurring entirely between preview refreshes."""

    def __init__(self, loc):
        self.loc = loc
        # Only a visual reference for an unpowered free drop. X/Y follow nominal HOME.
        self.target = loc.c0 + [0., 0., .24]
        self.bottom = loc.c0 + [0., 0., bounce_demo.Z[0]]
        self.samples = deque(maxlen=12)
        self.last: Drop | None = None
        self.falling = False
        self.current = None
        self.ambiguous = False

    def project(self, point):
        R, t = self.loc.pose[:2]
        pc = R @ point + t
        uv = np.array(self.loc.camera.project(pc)).reshape(2, 2)
        return uv, self.loc.camera.radius_px(pc, spec.BOUNCE.BALL_RADIUS)

    def update(self, t, fn, pts):
        """Return a terminal summary once per descending track. Never bridge gaps or ambiguous frames."""
        self.ambiguous = len(pts) > 1
        self.current = pts[0][0] if len(pts) == 1 else None
        if self.last is not None and not 0 <= t - self.last.time < 5.:
            self.last = None
        if self.samples:
            prev_t, prev_n, prev = self.samples[-1]
            if (self.current is None or fn != prev_n + 1 or not 0 < t - prev_t < .04
                    or self.current[2] > prev[2] + .003):
                self.samples.clear()
        was_falling = self.falling
        self.falling = False
        if self.current is not None:
            self.samples.append((t, fn, self.current))
            start, _, first = self.samples[0]
            if len(self.samples) >= 4 and first[2] - self.current[2] > .4 * (t - start):
                path = np.array([p for _, _, p in self.samples])
                shift = 100. * (self.target[:2] - np.median(path[:, :2], axis=0))
                self.last = Drop(t, shift, path)
                self.falling = True
        if was_falling and not self.falling and self.last is not None:
            dx, dy = directions(self.last.shift_cm, chinese=True)
            return f"上次下落（{len(self.last.path)} 帧），下次放球参考：{dx}，{dy}。"
        return None

    def render(self, left, right):
        """Zoom and brighten only the preview, keeping both calibrated projections in registration."""
        canvas = np.full((HEIGHT + 144, WIDTH * 2 + 2, 3), (36, 25, 16), np.uint8)

        def label(x, y, text, color=WHITE, size=.52, weight=1):
            cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, weight, cv2.LINE_AA)

        label(18, 30, "DROP GUIDE", WHITE, .65, 2)
        label(187, 29, f"Aim at cyan rings   /   ball centre Z = {100*self.target[2]:.0f} cm", CYAN)
        label(730, 29, "Camera only  /  No UDP  /  Q exit", MUTED, .43)
        aim, radius = self.project(self.target)
        bottom, _ = self.project(self.bottom)
        zoom = min(HEIGHT * .56 / max(1., np.linalg.norm(aim - bottom, axis=1).max()), 22. / radius)
        trail = [self.project(p)[0] for p in self.last.path] if self.last else []
        for eye, frame in enumerate((left, right)):
            x = eye * (WIDTH + 2)
            origin = np.array([WIDTH / 2., HEIGHT * .28]) - zoom * aim[eye]
            transform = np.column_stack((zoom * np.eye(2), origin))
            gray = cv2.warpAffine(frame, transform, (WIDTH, HEIGHT))
            view = canvas[48:48+HEIGHT, x:x+WIDTH]
            view[:] = cv2.cvtColor(cv2.convertScaleAbs(gray, alpha=3.), cv2.COLOR_GRAY2BGR)

            def pixel(uv):
                return tuple(np.rint(zoom * uv[eye] + origin).astype(int))

            cx, cy = pixel(aim)
            rad = max(3, round(radius * zoom))
            for f in np.arange(.16, 1., .07):
                cv2.line(view, pixel(aim + f * (bottom - aim)), pixel(aim + (f+.03) * (bottom - aim)),
                         CYAN, 1, cv2.LINE_AA)
            cv2.circle(view, (cx, cy), rad, CYAN, 2, cv2.LINE_AA)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                cv2.line(view, (cx + dx*(rad+4), cy + dy*(rad+4)),
                         (cx + dx*(rad+11), cy + dy*(rad+11)), CYAN, 2, cv2.LINE_AA)
            for uv in trail:
                cv2.circle(view, pixel(uv), 3, AMBER, -1, cv2.LINE_AA)
            if self.current is not None:
                uv, r = self.project(self.current)
                cv2.circle(view, pixel(uv), round(r * zoom) + 3, AMBER, 2, cv2.LINE_AA)
            label(x + 16, 75, ("LEFT IR", "RIGHT IR")[eye], WHITE, .5)

        y = 48 + HEIGHT
        if self.last:
            _, shift, path = self.last
            dx, dy = directions(shift)
            label(18, y+28, f"LAST DROP   /   {len(path)} samples   /   adjust next release", AMBER)
            label(18, y+68, f"X    {dx}", WHITE, .78, 2)
            label(510, y+68, f"Y    {dy}", WHITE, .78, 2)
        else:
            label(18, y+29, "WAITING FOR A DROP", CYAN)
            label(18, y+67, "Align the ball in both views, then let it fall freely.", WHITE, .67)
        if self.ambiguous:
            label(737, y+28, "Multiple candidates ignored", AMBER, .5)
        return canvas
