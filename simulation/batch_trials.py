"""
Run 10 repeatable MuJoCo pushing trials without opening the GUI.

Run from the project folder:
    python batch_trials.py

Outputs:
    results/trial_results.csv
    results/trajectory_dataset.csv
    results/experiment_summary.csv

This is a scripted position-controlled pushing benchmark, not a trained VLA policy.
Success is measured by whether the entire block footprint lies inside the target zone.
"""
from pathlib import Path
import csv
import math

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "push_scene.xml"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)

N_TRIALS = 10
RANDOM_SEED = 42
SAMPLE_EVERY = 10
TIMESTEP = 0.002

# Target zone geometry from models/push_scene.xml:
TARGET_X_MIN, TARGET_X_MAX = 0.45, 0.71
TARGET_Y_MIN, TARGET_Y_MAX = -0.17, 0.17
BLOCK_HALF_X = 0.06
BLOCK_HALF_Y = 0.06

# Two-link arm dimensions and base position from the XML model.
L1, L2 = 0.48, 0.42
BASE_X, BASE_Y = -0.35, 0.0

APPROACH_X, APPROACH_Y = 0.065, 0.0
PUSH_END_X, PUSH_END_Y = 0.525, 0.0


def inverse_kinematics(x_world: float, y_world: float) -> np.ndarray:
    """Planar two-link inverse kinematics, elbow-down solution."""
    x = x_world - BASE_X
    y = y_world - BASE_Y
    r2 = x * x + y * y
    c2 = (r2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    if c2 < -1.0 or c2 > 1.0:
        raise ValueError(
            f"Target ({x_world:.3f}, {y_world:.3f}) is outside the arm workspace."
        )
    q2 = -math.acos(float(np.clip(c2, -1.0, 1.0)))
    q1 = math.atan2(y, x) - math.atan2(
        L2 * math.sin(q2), L1 + L2 * math.cos(q2)
    )
    return np.array([q1, q2], dtype=float)


def get_body_position(model, data, body_name: str) -> np.ndarray:
    body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, body_name
    )
    return data.xpos[body_id].copy()


def is_center_in_target(x: float, y: float) -> bool:
    return (
        TARGET_X_MIN <= x <= TARGET_X_MAX
        and TARGET_Y_MIN <= y <= TARGET_Y_MAX
    )


def is_fully_contained(x: float, y: float) -> bool:
    """Require the complete rectangular block footprint inside the target."""
    return (
        x - BLOCK_HALF_X >= TARGET_X_MIN
        and x + BLOCK_HALF_X <= TARGET_X_MAX
        and y - BLOCK_HALF_Y >= TARGET_Y_MIN
        and y + BLOCK_HALF_Y <= TARGET_Y_MAX
    )


def write_csv(path: Path, rows: list, fieldnames: list):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_trial(model, rng, trial_id: int, joint_ids, block_qpos_adr):
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    # Small, reproducible variations in the starting block pose.
    start_x = float(rng.uniform(0.14, 0.20))
    start_y = float(rng.uniform(-0.015, 0.015))
    data.qpos[block_qpos_adr:block_qpos_adr + 3] = [start_x, start_y, 0.112]
    data.qpos[block_qpos_adr + 3:block_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]

    approach_q = inverse_kinematics(APPROACH_X, APPROACH_Y)
    push_q = inverse_kinematics(PUSH_END_X, PUSH_END_Y)
    data.ctrl[0:2] = approach_q
    mujoco.mj_forward(model, data)

    trajectory = []

    def step_phase(target_q, phase, duration):
        data.ctrl[0] = target_q[0]
        data.ctrl[1] = target_q[1]
        steps = int(duration / model.opt.timestep)
        for step in range(steps):
            mujoco.mj_step(model, data)
            if step % SAMPLE_EVERY == 0:
                ee = get_body_position(model, data, "ee")
                block = get_body_position(model, data, "block")
                trajectory.append({
                    "trial_id": trial_id,
                    "simulation_time_s": round(float(data.time), 4),
                    "phase": phase,
                    "ee_x_m": round(float(ee[0]), 5),
                    "ee_y_m": round(float(ee[1]), 5),
                    "block_x_m": round(float(block[0]), 5),
                    "block_y_m": round(float(block[1]), 5),
                    "shoulder_rad": round(float(data.qpos[model.jnt_qposadr[joint_ids[0]]]), 5),
                    "elbow_rad": round(float(data.qpos[model.jnt_qposadr[joint_ids[1]]]), 5),
                    "n_contacts": int(data.ncon),
                })

    # Let the arm and free block settle, then execute a scripted push.
    for _ in range(500):
        mujoco.mj_step(model, data)

    step_phase(approach_q, "approach", 0.8)
    step_phase(push_q, "push", 2.0)
    step_phase(push_q, "hold", 0.5)

    final_block = get_body_position(model, data, "block")
    final_x, final_y = float(final_block[0]), float(final_block[1])
    center_success = is_center_in_target(final_x, final_y)
    full_success = is_fully_contained(final_x, final_y)

    result = {
        "trial_id": trial_id,
        "start_block_x_m": round(start_x, 5),
        "start_block_y_m": round(start_y, 5),
        "final_block_x_m": round(final_x, 5),
        "final_block_y_m": round(final_y, 5),
        "simulation_duration_s": round(float(data.time), 4),
        "center_in_target": center_success,
        "block_fully_contained": full_success,
        "outcome": "Success" if full_success else "Failure",
        "trajectory_samples": len(trajectory),
    }
    return result, trajectory


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    model.opt.timestep = TIMESTEP

    joint_ids = [
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "shoulder"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "elbow"),
    ]
    block_joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "block_free"
    )
    block_qpos_adr = int(model.jnt_qposadr[block_joint_id])

    rng = np.random.default_rng(RANDOM_SEED)
    trial_rows = []
    trajectory_rows = []

    print(f"MuJoCo version: {mujoco.__version__}")
    print(f"Running {N_TRIALS} scripted trials (seed={RANDOM_SEED})...")

    for trial_id in range(1, N_TRIALS + 1):
        result, trajectory = run_trial(
            model, rng, trial_id, joint_ids, block_qpos_adr
        )
        trial_rows.append(result)
        trajectory_rows.extend(trajectory)
        print(
            f"Trial {trial_id:02d}: {result['outcome']} | "
            f"final block=({result['final_block_x_m']:.3f}, "
            f"{result['final_block_y_m']:.3f}) m | "
            f"fully contained={result['block_fully_contained']}"
        )

    successes = sum(r["block_fully_contained"] for r in trial_rows)
    center_hits = sum(r["center_in_target"] for r in trial_rows)
    success_rate = successes / N_TRIALS * 100.0
    mean_duration = float(np.mean([r["simulation_duration_s"] for r in trial_rows]))

    summary_rows = [{
        "trials": N_TRIALS,
        "full_containment_successes": successes,
        "center_in_target_trials": center_hits,
        "full_containment_success_rate_percent": round(success_rate, 2),
        "mean_simulation_duration_s": round(mean_duration, 4),
        "random_seed": RANDOM_SEED,
        "success_definition": "Entire block footprint inside target zone",
    }]

    write_csv(
        RESULTS_DIR / "trial_results.csv",
        trial_rows,
        list(trial_rows[0].keys()),
    )
    write_csv(
        RESULTS_DIR / "trajectory_dataset.csv",
        trajectory_rows,
        list(trajectory_rows[0].keys()),
    )
    write_csv(
        RESULTS_DIR / "experiment_summary.csv",
        summary_rows,
        list(summary_rows[0].keys()),
    )

    print("\nBatch evaluation complete.")
    print(f"Full-containment success rate: {success_rate:.1f}%")
    print(f"Block centre entered target zone: {center_hits}/{N_TRIALS} trials")
    print(f"Mean simulated duration: {mean_duration:.3f} s")
    print(f"Saved results in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
