"""A floating two-finger gripper, driven directly by 8-D pose targets.

Poke-Aurora emits absolute flange poses, not joint commands, so a robot arm and
an inverse-kinematics solver would both be dead weight here. Instead the hand
is a free body welded to a mocap target: write a pose into the mocap body and
the hand follows it, with contact and gravity still doing their work on
whatever it touches.

Two conversions sit between the API and MuJoCo, and both are easy to get
silently wrong:

* **Quaternion order.** Poke-Aurora uses ``xyzw``; MuJoCo uses ``wxyz``. Mixing
  them up produces a rotation that looks plausible and is wrong.
* **Frame.** The API's poses live in its own calibrated task frame, which we do
  not know. Treating them as absolute world poses would command the hand to
  somewhere arbitrary. See :class:`~jetlag.backends.adapters.RebaseToState`
  for the fix: keep the chunk's *shape* and anchor it to where the robot is.

Needs ``mujoco``. Rendering additionally needs a GL context — on a headless
Linux host set ``MUJOCO_GL=egl``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..types import Observation
from .env import ChunkEnv

__all__ = [
    "FloatingGripperEnv",
    "pick_path",
    "PICK_PLAN",
    "quat_xyzw_to_wxyz",
    "quat_wxyz_to_xyzw",
    "GRIPPER_SCENE_XML",
]

#: Finger travel at full opening, metres.
MAX_OPENING = 0.03


def quat_xyzw_to_wxyz(q: np.ndarray) -> np.ndarray:
    """``[x, y, z, w]`` (PokeBot, scipy) to ``[w, x, y, z]`` (MuJoCo)."""
    q = np.asarray(q, dtype=float)
    if q.shape[-1] != 4:
        raise ValueError(f"expected 4 quaternion components, got {q.shape}")
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    """``[w, x, y, z]`` (MuJoCo) to ``[x, y, z, w]`` (PokeBot, scipy)."""
    q = np.asarray(q, dtype=float)
    if q.shape[-1] != 4:
        raise ValueError(f"expected 4 quaternion components, got {q.shape}")
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


#: Waypoints of the reference pick, as ``(tick, height, gripper)``. Heights are
#: metres in world z; the hand starts at 0.45 and the cube sits at 0.22.
PICK_PLAN: tuple[tuple[int, float, float], ...] = (
    (0, 0.45, 1.0),    # start, open
    (20, 0.34, 1.0),   # above the cube
    (45, 0.283, 1.0),  # descended around it
    (75, 0.283, 0.0),  # closed
    (135, 0.40, 0.0),  # lifted
    (200, 0.40, 0.0),  # held
)


def pick_path(cube_x: float, cube_y: float, plan=PICK_PLAN):
    """A reference grasp-and-lift as a function of tick, in PokeBot's layout.

    Returns ``ticks -> (N, 8)``, suitable as a :class:`ScriptedBackend` path.
    The hand holds a fixed orientation and moves over the cube, down, closes,
    and lifts, with the segments interpolated linearly in time.

    The orientation is constant and the gripper is a step schedule on purpose:
    the quantity under study is how an executor joins *disagreeing chunks*, so
    every other source of variation is held still.
    """
    ticks_ref = np.array([p[0] for p in plan], dtype=float)
    heights = np.array([p[1] for p in plan], dtype=float)
    grips = np.array([p[2] for p in plan], dtype=float)

    def path(ticks: np.ndarray) -> np.ndarray:
        t = np.clip(np.asarray(ticks, dtype=float), ticks_ref[0], ticks_ref[-1])
        out = np.zeros((len(t), 8))
        out[:, 0] = cube_x
        out[:, 1] = cube_y
        out[:, 2] = np.interp(t, ticks_ref, heights)
        out[:, 6] = 1.0  # identity quaternion, xyzw
        # Gripper steps rather than interpolates: a half-closed command while
        # descending would graze the cube and shove it away.
        out[:, 7] = grips[np.searchsorted(ticks_ref, t, side="right") - 1]
        return out

    return path


GRIPPER_SCENE_XML = f"""
<mujoco model="floating_gripper">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual><global offwidth="640" offheight="480"/></visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.15 0.2 0.25"
             rgb2="0.2 0.25 0.3" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="6 6" reflectance="0.1"/>
    <material name="table_mat" rgba="0.55 0.45 0.35 1"/>
    <material name="cube_mat" rgba="0.85 0.3 0.2 1"/>
    <material name="hand_mat" rgba="0.22 0.24 0.3 1"/>
  </asset>

  <worldbody>
    <light pos="0 0 1.6" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <light pos="0.5 -0.5 1.2" dir="-0.4 0.4 -1" diffuse="0.4 0.4 0.4"/>
    <geom name="floor" type="plane" size="1.5 1.5 0.05" material="grid"/>

    <body name="table" pos="0 0 0.1">
      <geom name="table_top" type="box" size="0.25 0.25 0.1" material="table_mat"/>
    </body>

    <body name="cube" pos="0.0 0.0 0.22">
      <freejoint name="cube_free"/>
      <geom name="cube" type="box" size="0.02 0.02 0.02" material="cube_mat"
            mass="0.05" friction="1.2 0.02 0.001"/>
    </body>

    <!-- The hand is dynamic: it collides, and can fail to reach a target. -->
    <body name="hand" pos="0 0 0.45">
      <freejoint name="hand_free"/>
      <geom name="palm" type="box" size="0.035 0.03 0.02" material="hand_mat" mass="0.6"/>
      <!-- Wrist view, looking down the hand's -z at the fingers. -->
      <camera name="wrist" pos="0 0 0.02" quat="1 0 0 0" fovy="90"/>
      <body name="left_finger" pos="0 0.012 -0.045">
        <joint name="left_slide" type="slide" axis="0 1 0" range="0 {MAX_OPENING}"
               damping="2"/>
        <geom name="left_pad" type="box" size="0.006 0.006 0.028" material="hand_mat"
              mass="0.03" friction="1.5 0.02 0.001"/>
      </body>
      <body name="right_finger" pos="0 -0.012 -0.045">
        <joint name="right_slide" type="slide" axis="0 -1 0" range="0 {MAX_OPENING}"
               damping="2"/>
        <geom name="right_pad" type="box" size="0.006 0.006 0.028" material="hand_mat"
              mass="0.03" friction="1.5 0.02 0.001"/>
      </body>
    </body>

    <body name="target" mocap="true" pos="0 0 0.45"/>
  </worldbody>

  <!-- The weld is what makes the hand "floating": it tracks the mocap target
       stiffly but not infinitely, so contact forces are still felt. -->
  <equality>
    <weld body1="target" body2="hand" solref="0.01 1" solimp="0.9 0.95 0.001"/>
  </equality>

  <actuator>
    <position name="left_act" joint="left_slide" kp="80" ctrlrange="0 {MAX_OPENING}"/>
    <position name="right_act" joint="right_slide" kp="80" ctrlrange="0 {MAX_OPENING}"/>
  </actuator>
</mujoco>
"""


class FloatingGripperEnv(ChunkEnv):
    """A gripper that goes where the pose says, with physics for everything else.

    Actions are Poke-Aurora's layout: ``[x, y, z, qx, qy, qz, qw, gripper]``,
    position in metres, quaternion ``xyzw``, gripper 0 closed and 1 open.

    The task is to lift the cube off the table. Poke-Aurora is **not** expected
    to achieve it: it wants a real fisheye wrist camera in a UMI rig, and this
    is a rendered toy scene. The task exists so that success is defined at all,
    and so the seam metrics have a plausible trajectory to run on. What this
    environment is really for is measuring how a production API's chunks join
    together under real network latency.

    Args:
        rate_hz: Control rate. 30 matches Poke-Aurora's dispatch rate.
        max_steps: Episode cap in control ticks.
        render_size: ``(height, width)`` for the wrist camera.
        render_obs: Render a frame for every observation. Needed for any image
            policy; off by default because it is the expensive part.
        lift_height: Metres above its resting height the cube must rise.
        hold_ticks: Consecutive ticks the cube must stay above ``lift_height``.
            Without this, a cube flicked into the air by a closing finger
            counts as a successful lift — which it did, on the first run of
            this scene. A held object is the thing worth measuring.
        seed: Default episode seed.
    """

    def __init__(
        self,
        rate_hz: float = 30.0,
        max_steps: int = 120,
        render_size: tuple[int, int] = (240, 320),
        render_obs: bool = False,
        lift_height: float = 0.05,
        hold_ticks: int = 10,
        seed: int = 0,
    ):
        import mujoco  # noqa: PLC0415 — deliberately lazy

        self.mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_string(GRIPPER_SCENE_XML)
        self.data = mujoco.MjData(self.model)

        self.rate_hz = float(rate_hz)
        self.max_steps = int(max_steps)
        self.action_dim = 8
        self.render_size = render_size
        self.render_obs = bool(render_obs)
        self.lift_height = float(lift_height)
        self.hold_ticks = int(hold_ticks)
        self.seed = int(seed)

        self.n_substeps = max(1, int(round((1.0 / self.rate_hz) / self.model.opt.timestep)))
        self._renderer: Any = None
        self._render_failed = False

        self._hand_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._cube_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self._cube_qpos = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
        ]
        self._left_qpos = self.model.jnt_qposadr[
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "left_slide")
        ]

        self._tick = 0
        self._cube_rest_z = 0.0
        self._best_lift = 0.0
        self._held = 0
        self._success = False

    # -- state ---------------------------------------------------------------

    def hand_pose(self) -> np.ndarray:
        """Current hand pose in the environment's own frame, PokeBot layout."""
        pos = np.asarray(self.data.xpos[self._hand_id], dtype=float)
        quat = quat_wxyz_to_xyzw(np.asarray(self.data.xquat[self._hand_id], dtype=float))
        opening = float(self.data.qpos[self._left_qpos]) / MAX_OPENING
        return np.concatenate([pos, quat, [np.clip(opening, 0.0, 1.0)]])

    @property
    def cube_height(self) -> float:
        return float(self.data.qpos[self._cube_qpos + 2])

    @property
    def lift(self) -> float:
        """How far the cube has risen above where it started."""
        return self.cube_height - self._cube_rest_z

    @property
    def success(self) -> bool:
        """The cube has been held clear of the table, not merely knocked upward."""
        return self._success

    # -- gym-ish API ---------------------------------------------------------

    def reset(self, seed: int | None = None) -> Observation:
        mujoco = self.mujoco
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        mujoco.mj_resetData(self.model, self.data)

        # Jitter the cube so episodes differ, but keep it on the table.
        self.data.qpos[self._cube_qpos + 0] += float(rng.uniform(-0.04, 0.04))
        self.data.qpos[self._cube_qpos + 1] += float(rng.uniform(-0.04, 0.04))

        # mj_resetData restores qpos but leaves the derived Cartesian poses
        # stale, so xpos/xquat must be recomputed before they are read. Without
        # this the mocap target is set to the origin and the weld drags the
        # hand to the floor at the start of every episode.
        mujoco.mj_forward(self.model, self.data)

        # Settle, so the cube rests on the table before anything is measured.
        self.data.mocap_pos[0] = self.data.xpos[self._hand_id].copy()
        self.data.mocap_quat[0] = self.data.xquat[self._hand_id].copy()
        self.data.ctrl[:] = MAX_OPENING
        for _ in range(100):
            mujoco.mj_step(self.model, self.data)

        self._cube_rest_z = self.cube_height
        self._best_lift = 0.0
        self._held = 0
        self._success = False
        self._tick = 0
        return self._observation()

    def step(self, action: np.ndarray) -> tuple[Observation, bool, dict[str, Any]]:
        action = np.asarray(action, dtype=float).ravel()
        if action.shape != (8,):
            raise ValueError(
                f"expected an 8-D pose [x,y,z,qx,qy,qz,qw,gripper], got shape {action.shape}"
            )

        quat = np.asarray(action[3:7], dtype=float)
        norm = float(np.linalg.norm(quat))
        if norm < 1e-8:
            raise ValueError("action quaternion has zero norm")

        self.data.mocap_pos[0] = action[0:3]
        self.data.mocap_quat[0] = quat_xyzw_to_wxyz(quat / norm)
        self.data.ctrl[:] = float(np.clip(action[7], 0.0, 1.0)) * MAX_OPENING

        for _ in range(self.n_substeps):
            self.mujoco.mj_step(self.model, self.data)

        self._tick += 1
        self._best_lift = max(self._best_lift, self.lift)
        if self.lift >= self.lift_height:
            self._held += 1
            if self._held >= self.hold_ticks:
                self._success = True
        else:
            self._held = 0

        done = self._tick >= self.max_steps
        info = {
            "lift": self.lift,
            "best_lift": self._best_lift,
            "held": self._held,
            "success": self._success,
        }
        return self._observation(), done, info

    def _observation(self) -> Observation:
        image = self.render() if self.render_obs else None
        return Observation(tick=self._tick, state=self.hand_pose(), image=image)

    # -- rendering -----------------------------------------------------------

    def render(self) -> np.ndarray | None:
        """Wrist-camera frame, or None where no GL context is available.

        Returning None rather than raising is deliberate: the dynamics are
        useful on their own, and a laptop without a GL context should still be
        able to run and test everything except the image path.
        """
        if self._render_failed:
            return None
        try:
            if self._renderer is None:
                height, width = self.render_size
                self._renderer = self.mujoco.Renderer(self.model, height=height, width=width)
            self._renderer.update_scene(self.data, camera="wrist")
            return self._renderer.render()
        except Exception:
            self._render_failed = True
            self._renderer = None
            return None

    def close(self) -> None:
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
