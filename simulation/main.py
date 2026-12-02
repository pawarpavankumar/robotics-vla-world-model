"""
Physics-based two-link robot pushing demo.
Run: python main.py
The robot pushes a red block toward a blue target zone and logs a trajectory.
This is a scripted position-controlled prototype, not a trained VLA policy.
"""
from pathlib import Path
import csv
import time
import math

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "push_scene.xml"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
CSV_PATH = RESULTS_DIR / "push_trial.csv"

L1, L2 = 0.48, 0.42
BASE_X, BASE_Y = -0.35, 0.0
SIM_DT = 0.002


def inverse_kinematics(x_world: float, y_world: float):
    """Two-link planar inverse kinematics, elbow-down branch."""
    x = x_world - BASE_X
    y = y_world - BASE_Y
    r2 = x*x + y*y
    c2 = (r2 - L1*L1 - L2*L2) / (2*L1*L2)
    if not -1.0 <= c2 <= 1.0:
        raise ValueError(f"Target ({x_world:.3f}, {y_world:.3f}) is outside arm workspace")
    q2 = -math.acos(max(-1.0, min(1.0, c2)))
    q1 = math.atan2(y, x) - math.atan2(L2*math.sin(q2), L1 + L2*math.cos(q2))
    return np.array([q1, q2], dtype=float)


def body_position(model, data, name):
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return data.xpos[body_id].copy()


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    # Initial arm pose: just behind the block, ready to push it.
    initial_target = (0.065, 0.0)
    initial_q = inverse_kinematics(*initial_target)
    data.ctrl[0:2] = initial_q
    mujoco.mj_forward(model, data)

    shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder")
    elbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "elbow")
    shoulder_adr = model.jnt_qposadr[shoulder_id]
    elbow_adr = model.jnt_qposadr[elbow_id]

    rows = []
    print("Starting MuJoCo robot push demo.")
    print("The arm will approach the red block and push it toward the blue target zone.")
    print("Close the viewer window to finish.")

    with mujoco.viewer.launch_passive(model, data) as viewer:
        print("MuJoCo viewer started. Using default camera.")
        viewer.sync()

        # Let the arm settle into its starting pose.
        for _ in range(500):
            mujoco.mj_step(model, data)
            viewer.sync()

        # The pusher starts behind the block, then moves across the target.
        waypoints = [
            (0.065, 0.0, "approach"),
            (0.48, 0.0, "push"),
            (0.48, 0.0, "hold"),
        ]

        for target_x, target_y, phase in waypoints:
            target_q = inverse_kinematics(target_x, target_y)
            data.ctrl[0] = target_q[0]
            data.ctrl[1] = target_q[1]

            duration = 1.5 if phase == "push" else 0.8
            steps = int(duration / model.opt.timestep)

            for step in range(steps):
                if not viewer.is_running():
                    break

                mujoco.mj_step(model, data)

                if step % 10 == 0:
                    ee = body_position(model, data, "ee")
                    block = body_position(model, data, "block")
                    rows.append({
                        "simulation_time_s": round(float(data.time), 4),
                        "phase": phase,
                        "ee_x_m": round(float(ee[0]), 5),
                        "ee_y_m": round(float(ee[1]), 5),
                        "block_x_m": round(float(block[0]), 5),
                        "block_y_m": round(float(block[1]), 5),
                        "shoulder_rad": round(float(data.qpos[shoulder_adr]), 5),
                        "elbow_rad": round(float(data.qpos[elbow_adr]), 5),
                    })

                if step % 5 == 0:
                    viewer.sync()

            if not viewer.is_running():
                break

        # Continue showing the final state until the user closes the viewer.
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.02)

    if rows:
        with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        final_x = rows[-1]["block_x_m"]
        print(f"Saved {len(rows)} trajectory samples to: {CSV_PATH}")
        print(f"Final recorded block x-position: {final_x:.3f} m")
        print("Inspect the CSV before reporting any task success or benchmark result.")
    else:
        print("No trajectory samples recorded.")


if __name__ == "__main__":
    main()
