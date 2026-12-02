"""
Paired, reproducible MuJoCo pushing benchmark.

Run from the project root:
    python run_experiments.py

Runs baseline and position-aware scripted controllers on IDENTICAL randomized
block starts. Initializes robot joint positions and actuator targets consistently,
checks for block drift during settling, and saves initialization + trajectory data.

This is a scripted benchmark, not a trained VLA or learned world model.
"""
from pathlib import Path
import csv
import math

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "push_scene.xml"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

N_TRIALS = 10
SEED = 42
DT = 0.002
SAMPLE_EVERY = 10
SETTLE_STEPS = 500

# Geometry from models/push_scene.xml
TX_MIN, TX_MAX = 0.45, 0.71
TY_MIN, TY_MAX = -0.17, 0.17
TARGET = np.array([(TX_MIN + TX_MAX) / 2, (TY_MIN + TY_MAX) / 2])
BLOCK_HALF = 0.06
PUSHER_RADIUS = 0.047
CLEARANCE = 0.025

L1, L2 = 0.48, 0.42
BASE = np.array([-0.35, 0.0])
INITIAL_EE = (-0.15, 0.0)  # Safe pose, clear of the randomized block starts


def ik(x, y):
    x, y = np.array([x, y], dtype=float) - BASE
    c2 = (x*x + y*y - L1*L1 - L2*L2) / (2*L1*L2)
    if not -1 <= c2 <= 1:
        raise ValueError(f"IK target outside workspace: ({x+BASE[0]:.3f}, {y:.3f})")
    q2 = -math.acos(float(np.clip(c2, -1, 1)))
    q1 = math.atan2(y, x) - math.atan2(L2*math.sin(q2), L1 + L2*math.cos(q2))
    return np.array([q1, q2])


def body_pos(model, data, name):
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    return data.xpos[bid].copy()


def inside(x, y):
    return TX_MIN <= x <= TX_MAX and TY_MIN <= y <= TY_MAX


def contained(x, y):
    return (x-BLOCK_HALF >= TX_MIN and x+BLOCK_HALF <= TX_MAX
            and y-BLOCK_HALF >= TY_MIN and y+BLOCK_HALF <= TY_MAX)


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def push_plan(sx, sy):
    delta = TARGET - np.array([sx, sy])
    direction = delta / np.linalg.norm(delta)
    support = BLOCK_HALF * (abs(direction[0]) + abs(direction[1]))
    offset = support + PUSHER_RADIUS
    approach = np.array([sx, sy]) - direction * (offset + CLEARANCE)
    endpoint = TARGET - direction * offset
    return approach, endpoint, direction


def run_one(model, trial, sx, sy, controller, joint_adr, block_adr):
    data = mujoco.MjData(model)
    mujoco.mj_resetData(model, data)

    # Explicitly initialize robot generalized coordinates AND actuator targets.
    q_initial = ik(*INITIAL_EE)
    data.qpos[joint_adr[0]] = q_initial[0]
    data.qpos[joint_adr[1]] = q_initial[1]
    data.ctrl[0:2] = q_initial

    # Set free block pose before the first forward dynamics update.
    data.qpos[block_adr:block_adr+3] = [sx, sy, 0.112]
    data.qpos[block_adr+3:block_adr+7] = [1, 0, 0, 0]
    mujoco.mj_forward(model, data)

    initial_block = body_pos(model, data, "block")
    for _ in range(SETTLE_STEPS):
        mujoco.mj_step(model, data)
    settled_block = body_pos(model, data, "block")
    settle_drift = float(np.linalg.norm(settled_block[:2] - initial_block[:2]))

    rows = []
    def record(phase):
        ee = body_pos(model, data, "ee")
        block = body_pos(model, data, "block")
        rows.append({
            "trial_id": trial, "controller": controller,
            "simulation_time_s": round(float(data.time), 4),
            "phase": phase,
            "ee_x_m": round(float(ee[0]), 5), "ee_y_m": round(float(ee[1]), 5),
            "block_x_m": round(float(block[0]), 5), "block_y_m": round(float(block[1]), 5),
            "shoulder_rad": round(float(data.qpos[joint_adr[0]]), 5),
            "elbow_rad": round(float(data.qpos[joint_adr[1]]), 5),
            "n_contacts": int(data.ncon),
        })

    record("post_settle")
    if settle_drift > 0.01:
        raise RuntimeError(
            f"{controller} trial {trial}: block drifted {settle_drift:.4f} m "
            "during settling; inspect contacts/model before trusting results."
        )

    if controller == "baseline":
        approach_xy = np.array([0.065, 0.0], dtype=float)
        endpoint_xy = np.array([0.525, 0.0])
        phases = [("approach", approach_xy, 0.8),
                  ("push", endpoint_xy, 2.0),
                  ("hold", endpoint_xy, 0.5)]
    else:
        approach_xy, endpoint_xy, _ = push_plan(sx, sy)
        phases = [("adaptive_approach", approach_xy, 0.8),
                  ("adaptive_push", endpoint_xy, 2.5),
                  ("hold", endpoint_xy, 0.7)]

    for phase, xy, duration in phases:
        q = ik(float(xy[0]), float(xy[1]))
        data.ctrl[0:2] = q
        for step in range(int(duration / DT)):
            mujoco.mj_step(model, data)
            if step % SAMPLE_EVERY == 0:
                record(phase)

    final = body_pos(model, data, "block")
    fx, fy = float(final[0]), float(final[1])
    result = {
        "trial_id": trial, "controller": controller,
        "start_block_x_m": round(sx, 5), "start_block_y_m": round(sy, 5),
        "post_settle_block_x_m": round(float(settled_block[0]), 5),
        "post_settle_block_y_m": round(float(settled_block[1]), 5),
        "settle_drift_m": round(settle_drift, 6),
        "final_block_x_m": round(fx, 5), "final_block_y_m": round(fy, 5),
        "center_in_target": inside(fx, fy),
        "block_fully_contained": contained(fx, fy),
        "outcome": "Success" if contained(fx, fy) else "Failure",
        "simulation_duration_s": round(float(data.time), 4),
        "trajectory_samples": len(rows),
    }
    return result, rows


def main():
    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    model.opt.timestep = DT
    jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
            for n in ("shoulder", "elbow")]
    joint_adr = [int(model.jnt_qposadr[j]) for j in jids]
    block_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "block_free")
    block_adr = int(model.jnt_qposadr[block_jid])

    rng = np.random.default_rng(SEED)
    results, trajectories = [], []
    print(f"MuJoCo {mujoco.__version__} | paired trials={N_TRIALS} | seed={SEED}")
    print(f"Safe initial end-effector pose: {INITIAL_EE}")
    for trial in range(1, N_TRIALS + 1):
        sx, sy = float(rng.uniform(0.14, 0.20)), float(rng.uniform(-0.015, 0.015))
        for controller in ("baseline", "adaptive"):
            result, rows = run_one(model, trial, sx, sy, controller, joint_adr, block_adr)
            results.append(result)
            trajectories.extend(rows)
            print(f"{controller:8s} trial {trial:02d}: {result['outcome']} "
                  f"final=({result['final_block_x_m']:.3f},"
                  f"{result['final_block_y_m']:.3f}) drift={result['settle_drift_m']:.5f}m")

    save_csv(OUT / "paired_trial_results.csv", results)
    save_csv(OUT / "paired_trajectory_dataset.csv", trajectories)

    summary = []
    for controller in ("baseline", "adaptive"):
        group = [r for r in results if r["controller"] == controller]
        successes = sum(r["block_fully_contained"] for r in group)
        centers = sum(r["center_in_target"] for r in group)
        summary.append({
            "controller": controller, "trials": len(group),
            "full_containment_successes": successes,
            "center_in_target_trials": centers,
            "full_containment_success_rate_percent": round(100*successes/len(group), 2),
            "mean_settle_drift_m": round(float(np.mean([r["settle_drift_m"] for r in group])), 6),
            "success_definition": "Entire 0.12 m x 0.12 m block footprint inside target zone",
            "seed": SEED,
        })
    save_csv(OUT / "paired_experiment_summary.csv", summary)
    print("\nSUMMARY")
    for s in summary:
        print(f"{s['controller']}: {s['full_containment_successes']}/{s['trials']} "
              f"({s['full_containment_success_rate_percent']:.1f}%), "
              f"centre hits={s['center_in_target_trials']}/{s['trials']}, "
              f"mean settle drift={s['mean_settle_drift_m']:.6f}m")
    print(f"\nSaved paired results to: {OUT}")


if __name__ == "__main__":
    main()
