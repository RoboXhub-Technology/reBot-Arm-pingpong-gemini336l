#!/usr/bin/env python3
"""Read joint angles without enabling motors or sending motion targets.

Recent SDK versions also start temperature telemetry while connected.

    python real/read_joints.py --check-sdk   # load SDK and configuration, no CAN connection
    python real/read_joints.py               # Ctrl+C to quit
"""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

from drivers import _load_sdk_rebotarm_class  # noqa: E402

from rebot_lab import spec  # noqa: E402

TOL = 0.15  # rad, the zero-pose tolerance of goto_pose.py / balance_ball.py
ARM_ONLY_YAML = ROOT / "real" / "config" / "rebotarm_rs_arm_only.yaml"


def _configured_arm():
    """Construct the SDK's six-axis configuration. Only connect() opens the bus."""
    arm = _load_sdk_rebotarm_class(spec.SDK_ROOT)(str(ARM_ONLY_YAML))
    if tuple(arm.joint_names) != spec.JOINT_NAMES or arm.has_gripper:
        raise ValueError(f"Expected the six arm joints without a gripper in {ARM_ONLY_YAML}")
    return arm


@contextmanager
def joint_reader():
    """Only read the six axis positions. No motor enables, targets, or homing on exit."""
    r = _configured_arm()

    def read():
        q = []
        for name in spec.JOINT_NAMES:
            try:
                q.append(float(r._motor_map[name].robstride_get_param_f32(0x7019)))
            except Exception:
                q.append(np.nan)
        return np.array(q)

    try:
        r.connect()
        try:
            yield read
        finally:
            # Recent SDKs start a telemetry thread during connect(). Stop it while CAN is
            # still open. Full disconnect() would also send disable commands to the motors.
            protection = getattr(r, "_protection", None)
            if protection is not None:
                protection.close()
    finally:
        for c in r._ctrl_map.values():
            try:
                c.close()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-sdk", action="store_true", help="load SDK and arm YAML without connecting to CAN")
    if parser.parse_args().check_sdk:
        arm = _configured_arm()
        print(f"SDK_OK channel={arm._channel} joints={len(arm.joint_names)} gripper={arm.has_gripper} (CAN not opened)")
        return
    with joint_reader() as read:
        print("Reading six joints without enabling motors. Ctrl+C to quit.")
        try:
            while True:
                q = read()
                cells = [f"{n[-1]}:{np.degrees(x):+6.1f}{'' if abs(x) <= TOL else '!'}" for n, x in zip(spec.JOINT_NAMES, q)]
                ok = np.all(np.abs(q) <= TOL)
                print("\r deg  " + "  ".join(cells) + ("   -> ZERO POSE OK " if ok else "   -> not at zero  "), end="",
                      flush=True)
                time.sleep(0.1)
        except KeyboardInterrupt:
            print()


if __name__ == "__main__":
    main()
