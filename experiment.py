"""Compare one high-resolution camera with two low-resolution cameras on SO100."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

# Both setups process 81,600 pixels per observation; each low view has 40,800.
HIGH = (240, 340)
LOW = (170, 240)
FRONT = "angle"
SIDE = "right_pillar"


def visible_centroid(renderer, data, camera):
    renderer.update_scene(data, camera=camera)
    rgb = renderer.render().astype(float)
    r, g, b = np.moveaxis(rgb, -1, 0)
    yy, xx = np.where((r > 50) & (r > 1.6 * g) & (r > 1.6 * b))
    if xx.size < 4:
        return None, int(xx.size)
    return (xx.mean() + 0.5, yy.mean() + 0.5), int(xx.size)


def estimate(renderer, model, data, camera, target_z, centroid):
    if centroid is None:
        return None
    u, v = centroid
    height, width = renderer.height, renderer.width
    cid = model.camera(camera).id
    focal = height / (2 * np.tan(np.radians(model.cam_fovy[cid]) / 2))
    ray_camera = np.array([(u - width / 2) / focal, (height / 2 - v) / focal, -1])
    ray = data.cam_xmat[cid].reshape(3, 3) @ ray_camera
    origin = data.cam_xpos[cid]
    if abs(ray[2]) < 1e-6:
        return None
    distance = (target_z - origin[2]) / ray[2]
    return origin + distance * ray if distance > 0 else None


def move(model, data, destination, seconds):
    origin = data.mocap_pos[0].copy()
    steps = max(1, round(seconds / model.opt.timestep))
    for i in range(steps):
        data.mocap_pos[0] = origin + ((i + 1) / steps) * (destination - origin)
        mujoco.mj_step(model, data)


def trial(model, high, low, scene):
    results = {}
    for label, views in (("front_high", [(high, FRONT)]),
                         ("front_and_side_low", [(low, FRONT), (low, SIDE)])):
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, model.key("student_start").id)
        address = int(model.joint("red_box_joint").qposadr[0])
        data.qpos[address:address + 2] += scene[:2]
        jaw = model.actuator("Jaw").id
        jaw_min, jaw_max = model.actuator_ctrlrange[jaw]
        data.ctrl[jaw] = jaw_max
        mujoco.mj_forward(model, data)
        site = model.site("ee_site").id
        data.mocap_pos[0] = data.site_xpos[site]
        mujoco.mju_mat2Quat(data.mocap_quat[0], data.site_xmat[site])
        # Position the open fingers above the undisplaced target at an assigned height.
        nominal = np.array([-0.230001, 0.400001, 0.0199958])
        move(model, data, nominal + [0.0, 0.0, scene[2]], 0.65)
        truth = data.qpos[address:address + 3].copy()
        observations = []
        counts = {}
        for renderer, camera in views:
            center, count = visible_centroid(renderer, data, camera)
            counts[camera] = count
            point = estimate(renderer, model, data, camera, nominal[2], center)
            if point is not None:
                observations.append(point)
        error, lifted = None, False
        if observations:
            goal = np.mean(observations, axis=0)
            error = float(np.linalg.norm((goal - truth)[:2]))
            move(model, data, goal + [0, 0, .075], .30)
            move(model, data, goal, .45)
            data.ctrl[jaw] = jaw_min
            move(model, data, goal, .35)
            move(model, data, goal + [0, 0, .10], .60)
            lifted = bool(data.qpos[address + 2] - truth[2] > .05)
        results[label] = {"localization_error_m": error, "grasp_lift_success": lifted,
                          "visible_red_pixels_by_camera": counts}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene_xml", type=Path)
    parser.add_argument("--trials", type=int, default=60)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    if args.trials < 1 or args.seed < 0:
        parser.error("trials must be positive and seed nonnegative")
    assert np.prod(HIGH) == 2 * np.prod(LOW)
    model = mujoco.MjModel.from_xml_path(str(args.scene_xml.resolve()))
    rng = np.random.default_rng(args.seed)
    scenes = np.c_[rng.uniform(-.018, .018, size=(args.trials, 2)),
                   rng.choice([.024, .045, .070], size=args.trials)]
    with (mujoco.Renderer(model, height=HIGH[0], width=HIGH[1]) as high,
          mujoco.Renderer(model, height=LOW[0], width=LOW[1]) as low):
        rows = [{"offset_x_y_m_and_camera_capture_gripper_height_m": scene.tolist(),
                 **trial(model, high, low, scene)} for scene in scenes]
    summary = {}
    for setup in ("front_high", "front_and_side_low"):
        outcomes = [row[setup] for row in rows]
        errors = [row["localization_error_m"] for row in outcomes if row["localization_error_m"] is not None]
        summary[setup] = {
            "detection_rate": len(errors) / len(outcomes),
            "median_error_m_if_detected": float(np.median(errors)) if errors else None,
            "lift_success_rate": float(np.mean([row["grasp_lift_success"] for row in outcomes])),
        }
    args.out.write_text(json.dumps({"seed": args.seed, "summary": summary, "trials": rows}, indent=2),
                        encoding="utf-8")


if __name__ == "__main__":
    main()
