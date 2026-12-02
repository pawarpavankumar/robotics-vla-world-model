"""
Adaptive position-aware pushing benchmark for the MuJoCo starter project.

Run from the project root:
    python adaptive_trials.py

This preserves the original baseline CSVs and writes separate adaptive outputs:
    results/adaptive_trial_results.csv
    results/adaptive_trajectory_dataset.csv
    results/adaptive_experiment_summary.csv

Controller:
- Reads each trial's initial block position.
- Computes a push direction from the block to the target centre.
- Places the pusher behind the block along that direction.
- Pushes toward a pusher endpoint that corresponds to the target centre.

This is a scripted, model-informed controller, NOT a learned policy, VLA,
or learned world model. Compare its measured results with the baseline.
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

# Geometry copied from the MuJoCo scene and baseline evaluator.
TARGET_X_MIN, TARGET_X_MAX = 0.45, 0.71
TARGET_Y_MIN, TARGET_Y_MAX = -0.17, 0.17
TARGET_X = (TARGET_X_MIN + TARGET_X_MAX) / 2.0
TARGET_Y = (TARGET_Y_MIN + TARGET_Y_MAX) / 2.0

BLOCK_HALF_X = 0.06
BLOCK_HALF_Y = 0.06
PUSHER_RADIUS = 0.047
APPROACH_CLEARANCE = 0.025

L1, L2 = 0.48, 0.42
BASE_X, BASE_Y = -0.35, 0.0

INITIAL_EE_X, INITIAL_EE_Y = 0.065, 0.0
APPROACH_DURATION = 0.8
PUSH_DURATION = 2.5
HOLD_DURATION = 0.7


def inverse_kinematics(x_world: float, y_world: float) -> np.ndarray:
    """Planar two-link inverse kinematics, elbow-down solution."""
    x = x_world - BASE_X
    y = y_world - BASE_Y
    r2 = x * x + y * y
    c2 = (r2 - L1 * L1 - L2 * L2) / (2.0 * L1 * L2)
    if c2 < -1.0 or c2 > 1.0:
        raise ValueError(
            f"Requested end-effector point ({x_world:.3f}, {y_world:.3f}) "
            "is outside the two-link arm workspace."
        )
    q2 = -math.acos(float(np.clip(c2, -1.0, 1.0)))
    q1 = math.atan2(y, x) - math.atan2(
        L2 * math.sin(q2), L1 + L2 * math.cos(q2)
    )
    return np.array([q1, q2], dtype=float)


def body_position(model, data, body_name: str) -> np.ndarray:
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


def plan_adaptive_push(start_x: float, start_y: float):
    """
    Plan a straight push from the measured initial block centre to target centre.

    For a square block, its support distance along direction d is:
        half_x*abs(dx) + half_y*abs(dy)

    The pusher centre is offset by this support distance plus its radius.
    """
    delta = np.array([TARGET_X - start_x, TARGET_Y - start_y], dtype=float)
    distance = float(np.linalg.norm(delta))
    if distance < 1e-9:
        raise ValueError("Block already starts at the target centre.")

    direction = delta / distance
    support = (
        BLOCK_HALF_X * abs(float(direction[0]))
        + BLOCK_HALF_Y * abs(float(direction[1]))
    )
    contact_offset = support + PUSHER_RADIUS

    approach = np.array([start_x, start_y]) - direction * (
        contact_offset + APPROACH_CLEARANCE
    )
    push_end = np.array([TARGET_X, TARGET_Y]) - direction * contact_offset

    return approach, push_end, direction, support


def run_phase(model, data, target_q, phase, duration, trial_id,
              joint_qpos_adrs, trajectory_rows):
    data.ctrl[0] = float(target_q[0])
    data.ctrl[1] = float(target_q[1])

    steps = int(duration / model.opt.timestep)
    for step in range(steps):
        mujoco.mj_step(model, data)

        if step % SAMPLE_EVERY == 0:
            ee = body_position(model, data, "ee")
            block = body_position(model, data, "block")
            trajectory_rows.append({
                "trial_id": trial_id,
                "simulation_time_s": round(float(data.time), 4),
                "phase": phase,
                "ee_x_m": round(float(ee[0]), 5),
                "ee_y_m": round(float(ee[1]), 5),
                "block_x_m": round(float(block[0]), 5),
                "block_y_m": round(float(block[1]), 5),
                "shoulder_rad": round(
                    float(data.qpos[joint_qpos_adrs[0]]), 5
                ),
                "elbow_rad": round(
                    float(data.qpos[joint_qpos_adrs[1]]), 5
                ),
                "n_contacts": int(data.ncon),
            })


def run_trial(model, rng, trial_id, joint_qpos_adrs, block_qpos_adr):
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    # Same seed and start-position ranges as the baseline for paired comparison.
    start_x = float(rng.uniform(0.14, 0.20))
    start_y = float(rng.uniform(-0.015, 0.015))
    data.qpos[block_qpos_adr:block_qpos_adr + 3] = [
        start_x, start_y, 0.112
    ]
    data.qpos[block_qpos_adr + 3:block_qpos_adr + 7] = [
        1.0, 0.0, 0.0, 0.0
    ]

    approach_xy, push_end_xy, direction, support = plan_adaptive_push(
        start_x, start_y
    )
    initial_q = inverse_kinematics(INITIAL_EE_X, INITIAL_EE_Y)
    approach_q = inverse_kinematics(
        float(approach_xy[0]), float(approach_xy[1])
    )
    push_q = inverse_kinematics(
        float(push_end_xy[0]), float(push_end_xy[1])
    )

    # Start the arm at its known safe initial pose.
    data.ctrl[0:2] = initial_q
    mujoco.mj_forward(model, data)

    # Settle the arm and block before the measured approach/push phases.
    for _ in range(500):
        mujoco.mj_step(model, data)

    trajectory = []
    run_phase(
        model, data, approach_q, "adaptive_approach",
        APPROACH_DURATION, trial_id, joint_qpos_adrs, trajectory
    )
    run_phase(
        model, data, push_q, "adaptive_push",
        PUSH_DURATION, trial_id, joint_qpos_adrs, trajectory
    )
    run_phase(
        model, data, push_q, "hold",
        HOLD_DURATION, trial_id, joint_qpos_adrs, trajectory
    )

    final_block = body_position(model, data, "block")
    final_x, final_y = float(final_block[0]), float(final_block[1])
    center_success = is_center_in_target(final_x, final_y)
    full_success = is_fully_contained(final_x, final_y)

    result = {
        "trial_id": trial_id,
        "start_block_x_m": round(start_x, 5),
        "start_block_y_m": round(start_y, 5),
        "planned_push_dx": round(float(direction[0]), 5),
        "planned_push_dy": round(float(direction[1]), 5),
        "planned_approach_x_m": round(float(approach_xy[0]), 5),
        "planned_approach_y_m": round(float(approach_xy[1]), 5),
        "planned_push_end_x_m": round(float(push_end_xy[0]), 5),
        "planned_push_end_y_m": round(float(push_end_xy[1]), 5),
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
    joint_qpos_adrs = [
        int(model.jnt_qposadr[joint_ids[0]]),
        int(model.jnt_qposadr[joint_ids[1]]),
    ]
    block_joint_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_JOINT, "block_free"
    )
    block_qpos_adr = int(model.jnt_qposadr[block_joint_id])

    rng = np.random.default_rng(RANDOM_SEED)
    trial_rows = []
    trajectory_rows = []

    print(f"MuJoCo version: {mujoco.__version__}")
    print(
        f"Running {N_TRIALS} adaptive trials "
        f"(seed={RANDOM_SEED})..."
    )
    print(
        f"Target centre: ({TARGET_X:.3f}, {TARGET_Y:.3f}) m"
    )

    for trial_id in range(1, N_TRIALS + 1):
        result, trajectory = run_trial(
            model, rng, trial_id, joint_qpos_adrs, block_qpos_adr
        )
        trial_rows.append(result)
        trajectory_rows.extend(trajectory)
        print(
            f"Trial {trial_id:02d}: {result['outcome']} | "
            f"final=({result['final_block_x_m']:.3f}, "
            f"{result['final_block_y_m']:.3f}) m | "
            f"full containment={result['block_fully_contained']}"
        )

    successes = sum(r["block_fully_contained"] for r in trial_rows)
    center_hits = sum(r["center_in_target"] for r in trial_rows)
    success_rate = successes / N_TRIALS * 100.0
    mean_duration = float(np.mean([
        r["simulation_duration_s"] for r in trial_rows
    ]))

    summary_rows = [{
        "controller": "adaptive_position_aware_scripted_baseline",
        "trials": N_TRIALS,
        "full_containment_successes": successes,
        "center_in_target_trials": center_hits,
        "full_containment_success_rate_percent": round(success_rate, 2),
        "mean_simulation_duration_s": round(mean_duration, 4),
        "random_seed": RANDOM_SEED,
        "success_definition": "Entire block footprint inside target zone",
        "policy_note": (
            "Model-informed scripted push; not a learned policy or VLA"
        ),
    }]

    write_csv(
        RESULTS_DIR / "adaptive_trial_results.csv",
        trial_rows,
        list(trial_rows[0].keys()),
    )
    write_csv(
        RESULTS_DIR / "adaptive_trajectory_dataset.csv",
        trajectory_rows,
        list(trajectory_rows[0].keys()),
    )
    write_csv(
        RESULTS_DIR / "adaptive_experiment_summary.csv",
        summary_rows,
        list(summary_rows[0].keys()),
    )

    print("\nAdaptive batch evaluation complete.")
    print(f"Full-containment success rate: {success_rate:.1f}%")
    print(f"Block centre entered target: {center_hits}/{N_TRIALS}")
    print(f"Mean simulated duration: {mean_duration:.3f} s")
    print(f"Saved adaptive results in: {RESULTS_DIR}")
    print(
        "\nCompare adaptive_trial_results.csv with the original "
        "trial_results.csv. Do not assume improvement until measured."
    )


if __name__ == "__main__":
    main()
