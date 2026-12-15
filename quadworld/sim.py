"""Run the fixed rl_sar A1 actor in the Menagerie MuJoCo model."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from .labels import Boundary, classify

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "assets/a1_policy"
SCENE = ROOT / "assets/unitree_a1/scene.xml"
WEIGHT_SHA256 = "b0045ccca07d13fec36e4dc4981df1d7e4495dd81d0c6b9c4909699520ec0cf6"
FEET = ("FL", "FR", "RL", "RR")
EFFECT_BITS = {"push": 1, "low_friction": 2, "torque_bias": 4}


def effect_schedule(case, steps, dt):
    """Schedule single disturbances and held-out combinations on the same control grid."""
    effects = case.get("effects")
    if effects is None:
        effects = [] if case["kind"] == "none" else [case]
    mask = np.zeros(steps, np.uint8)
    wrenches = np.zeros((steps, 6))
    biases = np.zeros((steps, 12))
    friction = np.full(steps, np.nan)
    for effect in effects:
        kind = effect["kind"]
        start = round(effect["start_s"] / dt)
        stop = start + round(effect["duration_s"] / dt)
        if not 0 <= start < stop <= steps:
            raise ValueError(f"Invalid disturbance interval {start}:{stop}, episode length {steps}")
        if np.any(mask[start:stop] & EFFECT_BITS[kind]):
            raise ValueError(f"Overlapping effects of the same kind: {kind}")
        mask[start:stop] |= EFFECT_BITS[kind]
        if kind == "push":
            wrenches[start:stop, :3] = effect["force_world_n"]
        elif kind == "torque_bias":
            biases[start:stop] = effect["bias_nm"]
        elif kind == "low_friction":
            friction[start:stop] = effect["sliding_mu"]
    return mask, wrenches, biases, friction


class A1:
    def __init__(self):
        base = yaml.safe_load((POLICY / "base.yaml").read_text())["a1"]
        cfg = yaml.safe_load((POLICY / "config.yaml").read_text())["a1/legged_gym"]
        self.cfg = cfg
        self.physics_dt = base["dt"]
        self.decimation = base["decimation"]
        self.control_dt = self.physics_dt * self.decimation
        self.model = mj.MjModel.from_xml_path(str(SCENE))
        m = self.model
        m.opt.timestep = self.physics_dt
        self.data = mj.MjData(m)
        self.trunk = m.body("trunk").id
        self.floor = m.geom("floor").id
        self.names = [base["joint_names"][i] for i in cfg["joint_mapping"]]
        joint_ids = [m.joint(name).id for name in self.names]
        self.qadr = m.jnt_qposadr[joint_ids]
        self.vadr = m.jnt_dofadr[joint_ids]
        self.act = np.array([m.actuator(name.removesuffix("_joint")).id for name in self.names])
        if not np.array_equal(m.actuator_trnid[self.act, 0], joint_ids):
            raise ValueError("Actuator and joint names disagree")
        if not np.all(m.actuator_gear[self.act, 0] == 1):
            raise ValueError("Expected unit actuator gear")
        self.default = np.asarray(cfg["default_dof_pos"])
        self.limit = np.asarray(cfg["torque_limits"])
        # Override the Menagerie position servo so the sampled PD output can be logged and perturbed.
        m.actuator_gaintype[self.act] = mj.mjtGain.mjGAIN_FIXED
        m.actuator_gainprm[self.act] = 0
        m.actuator_gainprm[self.act, 0] = 1
        m.actuator_biastype[self.act] = mj.mjtBias.mjBIAS_NONE
        m.actuator_biasprm[self.act] = 0
        m.actuator_ctrllimited[self.act] = True
        m.actuator_ctrlrange[self.act] = np.c_[-self.limit, self.limit]
        m.actuator_forcelimited[self.act] = True
        m.actuator_forcerange[self.act] = np.c_[-self.limit, self.limit]
        self.original_friction = m.geom_friction.copy()
        self.colliders = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        self.foot_geoms = {}
        for leg in FEET:
            foot = np.flatnonzero(
                (m.geom_bodyid == m.body(f"{leg}_calf").id)
                & self.colliders & (m.geom_type == mj.mjtGeom.mjGEOM_SPHERE)
            )
            if len(foot) != 1:
                raise ValueError(f"Expected one foot sphere for {leg}: {foot}")
            self.foot_geoms[int(foot[0])] = FEET.index(leg)
        self.trunk_geoms = set(np.flatnonzero((m.geom_bodyid == self.trunk) & self.colliders))
        weight = POLICY / cfg["model_name"]
        model_bytes = weight.read_bytes()
        if sha256(model_bytes).hexdigest() != WEIGHT_SHA256:
            raise ValueError("Unexpected A1 weight hash")
        torch.set_num_threads(1)
        self.actor = torch.jit.load(BytesIO(model_bytes), map_location="cpu").eval()
        self.history = np.zeros((max(cfg["observations_history"]) + 1, 45), np.float32)
        self.history_indices = -1 - np.asarray(cfg["observations_history"])
        self.last_action = np.zeros(12, np.float32)
        self.velocity = np.zeros(6)

    def reset(self, seed, joint_jitter_rad):
        m, d = self.model, self.data
        m.geom_friction[:] = self.original_friction
        mj.mj_resetDataKeyframe(m, d, m.key("home").id)
        d.ctrl[:] = 0
        d.xfrc_applied[:] = 0
        self.history.fill(0)
        self.last_action.fill(0)
        d.qpos[self.qadr] = self.default + np.random.default_rng(seed).uniform(
            -joint_jitter_rad, joint_jitter_rad, 12
        )
        mj.mj_kinematics(m, d)
        feet = list(self.foot_geoms)
        lowest = np.min(d.geom_xpos[feet, 2] - m.geom_size[feet, 0])
        d.qpos[2] += 0.002 - lowest
        mj.mj_forward(m, d)

    def contact(self):
        feet = np.zeros(4, bool)
        sliding = np.full(4, np.nan)
        trunk = False
        for c in self.data.contact:
            if c.efc_address < 0 or self.floor not in c.geom:
                continue
            other = int(c.geom[1] if c.geom[0] == self.floor else c.geom[0])
            if other in self.trunk_geoms:
                trunk |= bool(c.dist <= 0)
            if other in self.foot_geoms:
                leg = self.foot_geoms[other]
                feet[leg] = True
                sliding[leg] = c.friction[0]
        return trunk, feet, sliding

    def pose(self):
        d = self.data
        rotation = d.xmat[self.trunk].reshape(3, 3)
        gravity = -rotation[2]
        roll_pitch = np.rad2deg([
            np.arctan2(rotation[2, 1], rotation[2, 2]),
            np.arctan2(-rotation[2, 0], np.hypot(rotation[2, 1], rotation[2, 2])),
        ])
        return gravity, roll_pitch

    def observe(self, command, contact, pose):
        d = self.data
        gravity, roll_pitch = pose
        # Angular then translational velocity in trunk coordinates, at the body frame origin.
        mj.mj_objectVelocity(self.model, d, mj.mjtObj.mjOBJ_XBODY, self.trunk, self.velocity, 1)
        angular = self.velocity[:3]
        q, v = d.qpos[self.qadr], d.qvel[self.vadr]
        x = np.concatenate([gravity, angular, q, v, self.last_action, command])
        return dict(time_s=d.time, input_45=x.astype(np.float32), qpos=d.qpos.copy(),
                    qvel=d.qvel.copy(), height_m=d.xpos[self.trunk, 2],
                    roll_pitch_deg=roll_pitch, trunk_contact=contact[0],
                    foot_contact=contact[1], body_linear_mps=self.velocity[3:].copy())

    def infer(self, x):
        cfg = self.cfg
        fields = {
            "ang_vel": x[3:6] * cfg["ang_vel_scale"],
            "gravity_vec": x[:3],
            "commands": x[42:45] * cfg["commands_scale"],
            "dof_pos": (x[6:18] - self.default) * cfg["dof_pos_scale"],
            "dof_vel": x[18:30] * cfg["dof_vel_scale"],
            "actions": x[30:42],
        }
        frame = np.concatenate([fields[name] for name in cfg["observations"]])
        self.history[:-1] = self.history[1:]
        self.history[-1] = np.clip(frame, -cfg["clip_obs"], cfg["clip_obs"])
        obs = self.history[self.history_indices].reshape(1, -1)
        with torch.inference_mode():
            raw = self.actor(torch.from_numpy(obs)).numpy().reshape(-1)
        if raw.shape != (12,) or not np.isfinite(raw).all():
            raise FloatingPointError("Invalid actor output")
        action = np.clip(raw, cfg["clip_actions_lower"], cfg["clip_actions_upper"]).astype(np.float32)
        self.last_action[:] = action
        return obs[0], raw, action, self.default + action * cfg["action_scale"]

    def run(self, case, settings, reference_height):
        m, d = self.model, self.data
        self.reset(case["seed"], settings["joint_jitter_rad"])
        command = np.asarray(case["command"])
        ticks = round(settings["episode_s"] / self.control_dt)
        effects, wrenches, biases, friction = effect_schedule(case, ticks, self.control_dt)
        b = settings["boundary"]
        boundary = Boundary(b["angle_deg"], b["height_fraction"] * reference_height, b["duration_s"])
        frames, actions, physics = [], [], []
        contact = self.contact()
        pose = self.pose()
        boundary.update(d.time, d.xpos[self.trunk, 2], pose[1], contact[0])
        steps = 0
        reason = "normal_timeout"
        bad_warnings = np.array([mj.mjtWarning.mjWARN_BADQPOS, mj.mjtWarning.mjWARN_BADQVEL,
                                 mj.mjtWarning.mjWARN_BADQACC, mj.mjtWarning.mjWARN_BADCTRL], dtype=int)
        kp, kd = np.asarray(self.cfg["rl_kp"]), np.asarray(self.cfg["rl_kd"])
        for tick in range(ticks):
            if boundary.onset is not None:
                reason = "physical_instability"
                break
            row = self.observe(command, contact, pose)
            frames.append(row)
            try:
                policy_obs, raw, action, target = self.infer(row["input_45"])
            except FloatingPointError:
                reason = "system_anomaly"
                break
            effect = effects[tick]
            bias = biases[tick]
            m.geom_friction[:] = self.original_friction
            if effect & EFFECT_BITS["low_friction"]:
                m.geom_friction[self.colliders, 0] = friction[tick]
            d.xfrc_applied[self.trunk] = wrenches[tick]
            valid_substeps = 0
            for substep in range(self.decimation):
                nominal = kp * (target - d.qpos[self.qadr])
                nominal -= kd * d.qvel[self.vadr]
                nominal = np.clip(nominal, -self.limit, self.limit)
                applied = np.clip(nominal + bias, -self.limit, self.limit)
                time_before = d.time
                warn_before = d.warning.number[bad_warnings].copy()
                mj.mj_step1(m, d)
                used_contact = self.contact()
                d.ctrl[self.act] = applied
                mj.mj_step2(m, d)
                finite = all(np.isfinite(s).all() for s in (d.qpos, d.qvel, d.qacc))
                if (not finite or abs(d.time - time_before - self.physics_dt) > 1e-8
                        or np.any(d.warning.number[bad_warnings] > warn_before)):
                    reason = "system_anomaly"
                    break
                actual = d.qfrc_actuator[self.vadr].copy()
                mj.mj_forward(m, d)
                contact = self.contact()
                pose = self.pose()
                height = d.xpos[self.trunk, 2]
                boundary.update(d.time, height, pose[1], contact[0])
                valid_substeps += 1
                physics.append(dict(control_index=tick, substep=substep, start_s=time_before,
                                    end_s=d.time, disturbance_active=bool(effect), effect_mask=effect,
                                    wrench_world=d.xfrc_applied[self.trunk].copy(),
                                    floor_mu=m.geom_friction[self.floor, 0],
                                    foot_contact_mu=used_contact[2],
                                    nominal_nm=nominal, ctrl_nm=d.ctrl[self.act].copy(), actual_nm=actual,
                                    height_m=height, roll_pitch_deg=pose[1], trunk_contact=contact[0],
                                    foot_contact=contact[1]))
                if boundary.onset is not None:
                    reason = "physical_instability"
                    break
            if valid_substeps:
                steps += 1
                actions.append(dict(policy_input_270=policy_obs, policy_raw_12=raw,
                                    action_12=action, target_rad=target, substeps=valid_substeps))
            if reason != "normal_timeout":
                break
        if reason != "system_anomaly":
            frames.append(self.observe(command, contact, pose))
        else:
            # Keep only complete observations from before the numerical failure.
            actions = actions[: max(0, len(frames) - 1)]
            physics = [row for row in physics if row["control_index"] < len(actions)]
            steps = len(actions)
            boundary = Boundary(b["angle_deg"], b["height_fraction"] * reference_height, b["duration_s"])
            for row in physics:
                boundary.update(row["end_s"], row["height_m"], row["roll_pitch_deg"], row["trunk_contact"])
        states = stack(frames)
        time = states["time_s"]
        on_grid = np.abs(time - np.rint(time / self.control_dt) * self.control_dt) < 1e-8
        label, mask, eligible, future, state_mask = classify(
            time, on_grid, states["input_45"][:, :30], boundary,
            settings["horizons_s"], settings["history_frames"]
        )
        arrays = dict(states, on_control_grid=on_grid, label=label, label_valid=mask,
                      history_eligible=eligible, future_state_30=future, future_state_valid=state_mask)
        arrays.update({f"act_{key}": value for key, value in stack(actions).items()})
        arrays.update({f"sim_{key}": value for key, value in stack(physics).items()})
        return arrays, boundary, reason, steps


def stack(rows):
    return {key: np.asarray([row[key] for row in rows]) for key in rows[0]} if rows else {}
