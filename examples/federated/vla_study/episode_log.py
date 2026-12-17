"""Log every LIBERO episode of an evaluation: one JSON line of raw quantities, plus a per-step trace.

`eval_run.py --episode-log` uses it. It only observes: the environment, the policy and the random numbers
are the same with and without it. Nothing here judges an episode. Stages, failure labels and their
thresholds are in episode_report.py, so they can change without new rollouts.

Files, in the evaluation's folder:

  episodes.jsonl                 one line per episode
  traces/<suite>_<task>_<state>.npz   the same quantities at every step
  videos/<suite>_<task>_<state>.mp4   both cameras, with --episode-videos

Conventions: lengths are in cm; step 0 is the state the policy first sees, step t the state after its
t-th action. "Object" is the goal's first argument and "target" the second, e.g. On(bowl, plate). For goals
on a part of a fixture (a drawer, the stove's knob) the object is that part. LIBERO ends an episode at
its first success, so the final state of a success is the moment LIBERO accepted it, possibly with the
object still held (`final.held`).
"""

import contextlib
import functools
import json
import math
import time
from pathlib import Path

import numpy as np

# Spacing of the points that stand for the fingers' surface (metres). Surface distances can be too long by
# about half of it, never too short.
FINGER_SPACING_M = 0.003
VIDEO_FPS = 20  # LIBERO's control frequency, so videos play at real speed

# What a geom belongs to. Other movable objects are numbered from OTHERS.
NOTHING, FINGER, GRIPPER, OBJECT, TARGET, OTHERS = 0, 1, 2, 3, 4, 10


def _cm(metres: float) -> float:
    return round(100 * float(metres), 4)


def _first(mask: np.ndarray) -> int | None:
    return int(np.argmax(mask)) if mask.any() else None


def _surface_points(mujoco, model, geom: int) -> np.ndarray:
    """Points on the surface of a box or mesh geom, in the geom's frame, FINGER_SPACING_M apart or closer."""
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX:
        corners = (
            np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * model.geom_size[geom]
        )
        quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
        triangles = corners[[t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]]
    elif model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        v, f = model.mesh_vertadr[mesh], model.mesh_faceadr[mesh]
        vertices = model.mesh_vert[v : v + model.mesh_vertnum[mesh]]
        triangles = vertices[model.mesh_face[f : f + model.mesh_facenum[mesh]]]
    else:
        raise NotImplementedError(f"finger geom of type {model.geom_type[geom]}")
    points = []
    for a, b, c in triangles:
        n = max(1, math.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - a)) / FINGER_SPACING_M))
        points += [a + (b - a) * i / n + (c - a) * j / n for i in range(n + 1) for j in range(n + 1 - i)]
    # Small triangles share points: keep one per quarter of the spacing.
    points = np.array(points, dtype=float)
    _, keep = np.unique(np.round(points / (FINGER_SPACING_M / 4)), axis=0, return_index=True)
    return points[keep]


class EpisodeRecorder:
    """Follows one episode. Created after the reset; `step` is called after every action."""

    def __init__(self, env, init_state: int, seed: int | None):
        import mujoco

        self.mj, self.env, self.sim_env = mujoco, env, env._env.env
        self.model, self.data = self.sim_env.sim.model._model, self.sim_env.sim.data._data
        self.init_state, self.seed = init_state, seed
        self.goals = self.sim_env.parsed_problem["goal_state"]
        goal = self.goals[0]
        self.predicate, self.object_name = goal[0].lower(), goal[1]
        self.target_name = goal[2] if len(goal) > 2 else None
        self.object_state = self.sim_env.object_states_dict[self.object_name]
        self.target_state = self.sim_env.object_states_dict[self.target_name] if self.target_name else None
        self.robot = self.sim_env.robots[0]
        self._label_geoms()
        self.rows, self.frames, self.success = [], [], False
        self._observe(command=-1.0)  # LIBERO's settling steps before the episode command "open"

    # -- who is who ----------------------------------------------------------------------------
    def _geom_ids(self, names) -> list[int]:
        return [self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_GEOM, n) for n in names]

    def _part_geoms(self) -> list[int]:
        """Collision geoms of the goal's object: all of a movable object, or the part that has to move."""
        m = self.model
        if self.object_name in self.sim_env.objects_dict:
            return self._geom_ids(self.sim_env.get_object(self.object_name).contact_geoms)
        if self.object_name in self.sim_env.object_sites_dict:  # e.g. one drawer of the cabinet
            bodies = {int(m.site_bodyid[self.mj.mj_name2id(m, self.mj.mjtObj.mjOBJ_SITE, self.object_name)])}
        else:  # a fixture, e.g. the stove: whatever is on a joint (its knob)
            bodies = {
                int(m.jnt_bodyid[i]) for i in range(m.njnt) if m.joint(i).name.startswith(self.object_name)
            }
        return [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies and m.geom_contype[g]]

    def _label_geoms(self) -> None:
        owner = np.full(self.model.ngeom, NOTHING)
        # The entity that carries the target: the plate itself, or the basket around the region in it.
        self.target_body = None
        if self.target_state is not None:
            name = getattr(self.target_state, "parent_name", None) or self.target_name
            if name in self.sim_env.obj_body_id:
                self.target_body = name
                owner[self._geom_ids(self.sim_env.get_object(name).contact_geoms)] = TARGET
        self.others = [n for n in self.sim_env.objects_dict if n not in (self.object_name, self.target_body)]
        for i, name in enumerate(self.others):
            owner[self._geom_ids(self.sim_env.get_object(name).contact_geoms)] = OTHERS + i
        gripper = self.robot.gripper
        owner[self._geom_ids(gripper.contact_geoms)] = GRIPPER
        self.fingers = self._geom_ids(
            gripper.important_geoms["left_finger"] + gripper.important_geoms["right_finger"]
        )
        owner[self.fingers] = FINGER
        self.object_geoms = self._part_geoms()
        owner[self.object_geoms] = OBJECT
        self.owner = owner
        if any(self.model.geom_type[g] != self.mj.mjtGeom.mjGEOM_BOX for g in self.object_geoms):
            raise NotImplementedError(f"{self.object_name} has collision geoms that are not boxes")
        self.finger_points = {g: _surface_points(self.mj, self.model, g) for g in self.fingers}

    # -- every step ----------------------------------------------------------------------------
    def _position(self, name: str) -> np.ndarray:
        return np.array(self.data.xpos[self.sim_env.obj_body_id[name]])

    def _surface_distance(self) -> float:
        """Smallest distance between the fingers' surface and the object's collision boxes (0: touching).

        Not `mj_geomDistance`: between a finger's mesh and a box it sometimes returns 0 for geoms that
        are 30 cm apart (MuJoCo 3.8.1).
        """
        d, m = self.data, self.model
        points = np.concatenate(
            [p @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, p in self.finger_points.items()]
        )
        boxes = self.object_geoms
        # Every point in every box's own frame: how far it is outside along each axis.
        offset = points[:, None, :] - d.geom_xpos[boxes][None]
        local = np.einsum("pbi,bij->pbj", offset, d.geom_xmat[boxes].reshape(-1, 3, 3))
        outside = np.maximum(np.abs(local) - m.geom_size[boxes][None], 0.0)
        return float(np.sqrt((outside**2).sum(axis=2).min()))

    def _observe(self, command: float) -> None:
        pairs = self.owner[np.array(self.data.contact.geom[: self.data.ncon], dtype=int).reshape(-1, 2)]
        pairs = pairs[(pairs != NOTHING).any(axis=1)]

        def touching(a: int) -> set[int]:
            return set(pairs[pairs[:, 0] == a, 1]) | set(pairs[pairs[:, 1] == a, 0])

        by_object, by_finger = touching(OBJECT), touching(FINGER)
        eef = np.array(self.data.site_xpos[self.robot.eef_site_id])
        obj = np.array(self.object_state.get_geom_state()["pos"])
        target = (
            np.array(self.target_state.get_geom_state()["pos"]) if self.target_state else np.full(3, np.nan)
        )
        fingers = self.data.qpos[self.robot._ref_gripper_joint_pos_indexes]
        self.rows.append(
            {
                "object_pos": obj,
                "target_pos": target,
                "eef_pos": eef,
                "surface_distance": self._surface_distance(),
                "finger_contact": FINGER in by_object,
                "target_contact": TARGET in by_object,
                # Touching anything but the gripper: the object is not (fully) held.
                "supported": bool(by_object - {FINGER, GRIPPER, OBJECT}),
                "gripper_width": float(fingers[0] - fingers[1]),
                "gripper_command": command,
                "others_contact": np.array([OTHERS + i in by_finger for i in range(len(self.others))]),
                "others_z": np.array([self._position(n)[2] for n in self.others]),
            }
        )

    def step(self, action: np.ndarray, success: bool) -> None:
        """Record the state after one action. `success` is LIBERO's own check."""
        self._observe(command=float(action[-1]))
        self.success = self.success or success

    # -- the end -------------------------------------------------------------------------------
    def trace(self) -> dict[str, np.ndarray]:
        """Every recorded quantity, one array each, with the step as the first axis (metres)."""
        return {k: np.array([r[k] for r in self.rows]) for k in self.rows[0]}

    def summary(self) -> dict:
        """The episode's raw quantities, ready for JSON."""
        t = self.trace()
        steps, limit = len(self.rows) - 1, int(self.env._max_episode_steps)
        lift = t["object_pos"][:, 2] - t["object_pos"][0, 2]
        horizontal = np.linalg.norm(t["object_pos"][:, :2] - t["target_pos"][:, :2], axis=1)
        centre = np.linalg.norm(t["object_pos"] - t["eef_pos"], axis=1)
        contact = t["finger_contact"]
        lost = np.flatnonzero(contact[:-1] & ~contact[1:]) + 1
        # The gripper only uses the sign of its command: -1 opens, 1 closes, 0 keeps going as before.
        sign = np.sign(t["gripper_command"])
        for i in range(1, len(sign)):
            sign[i] = sign[i] or sign[i - 1]
        events = [
            {
                "step": int(i),
                "command": "close" if sign[i] > 0 else "open",
                "width": _cm(t["gripper_width"][i]),
            }
            for i in np.flatnonzero(sign[1:] != sign[:-1]) + 1
        ]
        others = {}
        for i, name in enumerate(self.others):
            touched = t["others_contact"][:, i]
            if touched.any():
                rise = t["others_z"][:, i] - t["others_z"][0, i]
                others[name] = {
                    "first_contact_step": _first(touched),
                    "contact_steps": int(touched.sum()),
                    "max_lift_in_contact": _cm(rise[touched].max()),
                }
        has_target = self.target_state is not None
        above = None
        if self.target_body is not None:
            above = _cm(t["object_pos"][-1, 2] - self._position(self.target_body)[2])
        return {
            "task_id": self.env.task_id,
            "task": self.env.task,
            "instruction": self.env.task_description,
            "init_state": self.init_state,
            "episode_seed": self.seed,
            "goal": [list(g) for g in self.goals],
            "object": self.object_name,
            "target": self.target_name,
            # The target itself, or what carries the target region (the basket, the stove). None: the table.
            "target_body": self.target_body,
            "success": self.success,
            "steps": steps,
            "max_steps": limit,
            "timed_out": not self.success and steps >= limit,
            "start": {
                "object_pos": [_cm(x) for x in t["object_pos"][0]],
                "target_pos": [_cm(x) for x in t["target_pos"][0]] if has_target else None,
                "horizontal_distance": _cm(horizontal[0]) if has_target else None,
            },
            "final": {
                "horizontal_distance": _cm(horizontal[-1]) if has_target else None,
                "vertical_offset": _cm(t["object_pos"][-1, 2] - t["target_pos"][-1, 2])
                if has_target
                else None,
                # For a region (in the basket, on the stove) the body is what carries it.
                "above_target_body": above,
                "target_contact": bool(t["target_contact"][-1]) if self.target_body else None,
                "libero_on_top": bool(self.target_state.check_ontop(self.object_state))
                if has_target
                else None,
                "held": bool(contact[-1]),
                "supported": bool(t["supported"][-1]),
            },
            "reach": {
                "min_surface_distance": _cm(t["surface_distance"].min()),
                "min_surface_step": int(t["surface_distance"].argmin()),
                "min_centre_distance": _cm(centre.min()),
                "min_centre_step": int(centre.argmin()),
            },
            "finger_contact": {
                "first_step": _first(contact),
                "steps": int(contact.sum()),
                "lost_steps": [int(i) for i in lost],
            },
            "lift": {
                "max": _cm(lift.max()),
                "max_step": int(lift.argmax()),
                "max_in_finger_contact": _cm(lift[contact].max()) if contact.any() else None,
            },
            "gripper_events": events,
            "other_objects_touched": others,
        }


@contextlib.contextmanager
def log_episodes(out: Path, *, identity: dict, videos: bool = False, seed_per_episode: bool = False):
    """Within this context, every LIBERO episode of this process is written to `out`.

    Only for environments stepped in this process, one at a time. With `seed_per_episode`, every reset
    also seeds all random numbers with the episode's seed. Episode k then has the same sampling noise
    for every model and whichever episodes ran before it, as in part_swap.py. That changes the outcomes
    compared with an evaluation that draws one random stream for all episodes.
    """
    from lerobot.sim.integrations.libero import LiberoEnv
    from lerobot.utils.io_utils import write_video
    from lerobot.utils.random_utils import set_seed

    out = Path(out)
    path = out / "episodes.jsonl"
    (out / "traces").mkdir(parents=True, exist_ok=True)
    if path.exists():  # of an evaluation that was cut short: keep it, under another name
        path.rename(out / f"episodes.until-{time.strftime('%Y%m%d-%H%M%S')}.jsonl")
    reset, step = LiberoEnv.reset, LiberoEnv.step
    active: dict[int, EpisodeRecorder] = {}

    def frame(observation: dict) -> np.ndarray:
        return np.concatenate([np.asarray(v)[::-1, ::-1] for v in observation["pixels"].values()], axis=1)

    def finish(env) -> None:
        recorder = active.pop(id(env), None)
        if recorder is None or len(recorder.rows) < 2:
            return  # reset, but never stepped
        row = {**identity, **recorder.summary()}
        name = f"{identity['suite']}_{row['task_id']}_{row['init_state']:02d}"
        trace = {k: v.astype(np.float32) if v.dtype == float else v for k, v in recorder.trace().items()}
        np.savez_compressed(out / "traces" / f"{name}.npz", others=np.array(recorder.others), **trace)
        row["trace"] = f"traces/{name}.npz"
        row["video"] = None
        if videos:
            (out / "videos").mkdir(exist_ok=True)
            write_video(str(out / "videos" / f"{name}.mp4"), np.stack(recorder.frames), VIDEO_FPS)
            row["video"] = f"videos/{name}.mp4"
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    @functools.wraps(reset)
    def logged_reset(self, seed=None, **kwargs):
        finish(self)
        if seed_per_episode:
            if seed is None:
                raise ValueError("seed_per_episode needs a seed for every reset")
            set_seed(seed)
        state = self.init_state_id % len(self._init_states)
        observation, info = reset(self, seed=seed, **kwargs)
        active[id(self)] = recorder = EpisodeRecorder(self, state, seed)
        if videos:
            recorder.frames.append(frame(observation))
        return observation, info

    @functools.wraps(step)
    def logged_step(self, action):
        result = step(self, action)
        recorder = active.get(id(self))
        if recorder is not None:
            recorder.step(action, bool(result[4]["is_success"]))
            if videos:
                recorder.frames.append(frame(result[0]))
            if result[2] or len(recorder.rows) > self._max_episode_steps:
                finish(self)
        return result

    LiberoEnv.reset, LiberoEnv.step = logged_reset, logged_step
    try:
        yield path
    finally:
        LiberoEnv.reset, LiberoEnv.step = reset, step


def read_episodes(path: Path) -> list[dict]:
    """Episodes of one `episodes.jsonl`, each with the folder its trace and video are in."""
    rows = []
    for line in Path(path).read_text().splitlines():
        with contextlib.suppress(json.JSONDecodeError):  # a line cut short by an abort
            rows.append({**json.loads(line), "folder": str(Path(path).parent)})
    return rows


def read_trace(row: dict) -> dict[str, np.ndarray]:
    """The per-step trace of one episode returned by `read_episodes`."""
    with np.load(Path(row["folder"]) / row["trace"]) as z:
        return dict(z)
