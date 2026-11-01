"""MuJoCo backend: a Franka Panda on a table, driven by scripted motion primitives.

Design choices (see README):
  * Motion: Cartesian straight-line waypoints, each solved with damped least-squares IK.
    The whole path is solved *before* the arm moves, so an unreachable target fails cleanly.
  * Grasping: once the fingers close on an object, a weld constraint holds it. Friction-only
    grasps make the sim flaky and add nothing to the agent-harness story.
  * Observation: what each object rests on is inferred from physics poses, never from
    what was commanded. So a toppled stack shows up as a toppled stack.
"""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import numpy.typing as npt

from tabletop.core.png import encode_png
from tabletop.core.types import (
    TABLE,
    ErrorCode,
    GripperState,
    ObjectState,
    Scene,
    SimError,
    Vec3,
)
from tabletop.sim import geometry as g
from tabletop.sim.scenes import SceneSpec, build_objects, default_spec
from tabletop.sim.symbolic import FaultConfig

Array = npt.NDArray[np.float64]

ASSETS_ENV = "TABLETOP_ASSETS"
DEFAULT_PANDA = Path(__file__).resolve().parents[3] / "assets" / "franka_emika_panda" / "panda.xml"

ARM_JOINTS = 7
HOME_Q = np.array([0.0, 0.0, 0.0, -1.57079, 0.0, 1.57079, -0.7853])
TCP_OFFSET = 0.1034  # hand frame -> centre of the finger pads
GRIPPER_OPEN, GRIPPER_CLOSED = 255.0, 0.0
MIN_FINGER_WIDTH = 0.004  # fully closed on nothing => missed grasp
WAYPOINT_STEP = 0.01
SUPPORT_TOL = 0.012
SETTLE_S = 0.4
PRE_GRASP_CLEARANCE = 0.10
RELEASE_GAP = 0.004

RGBA: dict[str, list[float]] = {
    "red": [0.85, 0.15, 0.15, 1],
    "green": [0.15, 0.7, 0.2, 1],
    "blue": [0.15, 0.3, 0.85, 1],
    "yellow": [0.95, 0.85, 0.1, 1],
    "orange": [0.95, 0.5, 0.1, 1],
    "purple": [0.55, 0.2, 0.75, 1],
    "white": [0.92, 0.92, 0.92, 1],
    "black": [0.12, 0.12, 0.12, 1],
    "gray": [0.5, 0.5, 0.5, 1],
}


# Fixed cameras: (position, look-at target). "overview" is a 3/4 view from in front of the robot,
# so stacks and bowl contents are visible; "top" looks straight down.
CAMERAS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "overview": ((1.25, -0.45, 0.70), (0.45, 0.0, 0.02)),
    "top": ((0.45, 0.0, 1.35), (0.45, 0.0001, 0.0)),
}
CAMERA_FOVY = 45.0
RENDER_W, RENDER_H = 640, 480  # MuJoCo's default offscreen buffer size


def _look_at(pos: tuple[float, float, float], target: tuple[float, float, float]) -> list[float]:
    """Quaternion for a camera at pos looking at target (MuJoCo cameras look along their -z)."""
    p, t = np.array(pos), np.array(target)
    z = (p - t) / np.linalg.norm(p - t)
    up = np.array([0.0, 0.0, 1.0])
    x = np.cross(up, z)
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([0.0, 1.0, 0.0])
    y = np.cross(z, x)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack([x, y, z]).flatten())
    return [float(v) for v in quat]


def panda_path() -> Path:
    path = Path(os.environ.get(ASSETS_ENV, DEFAULT_PANDA))
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run `python scripts/fetch_assets.py` first")
    return path


class MujocoBackend:
    name = "mujoco"

    def __init__(
        self,
        spec: SceneSpec | None = None,
        faults: FaultConfig | None = None,
        viewer: bool = False,
        realtime: float | None = None,
        view_camera: str | None = None,
    ) -> None:
        """realtime: play motion at this multiple of real time (1.0 = real time); None = full speed."""
        if realtime is not None and realtime <= 0:
            raise ValueError("realtime must be positive")
        self.faults = faults or FaultConfig()
        self.realtime = realtime
        self._viewer_requested = viewer
        if view_camera is not None and view_camera not in CAMERAS:
            raise ValueError(f"unknown camera {view_camera!r}; available: {', '.join(CAMERAS)}")
        self._view_camera = view_camera
        self._viewer: Any = None
        self._anchor: tuple[float, float] | None = None
        self.reset(spec or default_spec())

    # ------------------------------------------------------------------ build
    def reset(self, spec: SceneSpec) -> None:
        self.spec = spec
        self._rng = random.Random(self.faults.seed)
        self._objects = {o.id: o for o in build_objects(spec)}
        self.model = self._build_model()
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self._frame = 0
        self._tcp = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self._hand = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "hand")
        self._welds = {
            oid: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, f"grasp_{oid}")
            for oid, o in self._objects.items()
            if o.graspable
        }
        self._holding: str | None = None
        self._gripper_open = True
        self._renderer: Any = None  # created on the first render(); tied to this model

        self.data.qpos[:ARM_JOINTS] = HOME_Q
        mujoco.mj_forward(self.model, self.data)
        self._down = self.data.site_xmat[self._tcp].reshape(3, 3).copy()  # fixed tool orientation
        q_home = self._solve_ik(np.array([g.HOME.x, g.HOME.y, g.HOME.z]), HOME_Q)
        if q_home is None:
            raise RuntimeError("home pose is not reachable; check HOME and the robot model")
        self.data.qpos[:ARM_JOINTS] = q_home
        self.data.ctrl[:ARM_JOINTS] = q_home
        self.data.ctrl[7] = GRIPPER_OPEN
        mujoco.mj_forward(self.model, self.data)
        self._settle(SETTLE_S)
        if self._viewer is not None:  # a reset builds a new model, so the old window is stale
            self.close()
        if self._viewer_requested:
            from mujoco import viewer as mj_viewer

            self._viewer = mj_viewer.launch_passive(self.model, self.data)
            if self._view_camera is not None:  # start from the same view the vision check uses
                with self._viewer.lock():
                    self._viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
                    self._viewer.cam.fixedcamid = mujoco.mj_name2id(
                        self.model, mujoco.mjtObj.mjOBJ_CAMERA, self._view_camera
                    )
        self._anchor = None

    def _build_model(self) -> mujoco.MjModel:
        spec = mujoco.MjSpec.from_file(str(panda_path()))
        for key in list(spec.keys):
            spec.delete(key)  # adding free joints would invalidate the stored keyframe
        spec.option.timestep = 0.002
        spec.body("hand").add_site(name="tcp", pos=[0, 0, TCP_OFFSET])
        wb = spec.worldbody
        wb.add_light(pos=[0.4, 0, 1.5], dir=[0, 0, -1])
        wb.add_light(pos=[1.3, -0.6, 1.0], dir=[-0.7, 0.4, -0.6], diffuse=[0.4, 0.4, 0.4])
        for name, (pos, target) in CAMERAS.items():
            wb.add_camera(name=name, pos=pos, quat=_look_at(pos, target), fovy=CAMERA_FOVY)
        wb.add_geom(
            name="table",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.55, 0.7, 0.02],
            pos=[0.45, 0, -0.02],
            rgba=[0.75, 0.62, 0.45, 1],
        )
        for o in self._objects.values():
            rgba = RGBA.get(o.color, [0.6, 0.6, 0.6, 1])
            p = o.position
            if o.kind == "bowl":
                self._add_bowl(wb, o, rgba)
                continue
            body = wb.add_body(name=o.id, pos=[p.x, p.y, p.z])
            body.add_freejoint()
            half = o.size_m / 2
            if o.kind == "cube":
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_BOX,
                    size=[half, half, half],
                    rgba=rgba,
                    mass=0.05,
                    friction=[1.2, 0.01, 0.001],
                )
            else:
                body.add_geom(
                    type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[half, 0, 0],
                    rgba=rgba,
                    mass=0.04,
                    condim=6,
                    friction=[1.2, 0.02, 0.02],  # rolling friction so spheres stay put
                )
            spec.add_equality(
                type=mujoco.mjtEq.mjEQ_WELD,
                name=f"grasp_{o.id}",
                name1="hand",
                name2=o.id,
                objtype=mujoco.mjtObj.mjOBJ_BODY,
                active=False,
            )
        return spec.compile()

    @staticmethod
    def _add_bowl(wb: Any, o: ObjectState, rgba: list[float]) -> None:
        body = wb.add_body(name=o.id, pos=[o.position.x, o.position.y, 0])
        radius = o.size_m / 2
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[radius, g.BOWL_FLOOR / 2, 0],
            pos=[0, 0, g.BOWL_FLOOR / 2],
            rgba=rgba,
        )
        n_walls, wall_t = 16, 0.006
        seg = 2 * radius * np.sin(np.pi / n_walls) + 0.002
        for i in range(n_walls):
            a = 2 * np.pi * i / n_walls
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[wall_t / 2, seg / 2, g.BOWL_HEIGHT / 2],
                pos=[(radius - wall_t / 2) * np.cos(a), (radius - wall_t / 2) * np.sin(a), g.BOWL_HEIGHT / 2],
                euler=[0, 0, a],
                rgba=rgba,
            )

    # -------------------------------------------------------------- physics
    def _step(self, n: int) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)
            self._frame += 1
            if self._frame % 8 == 0:
                self._show()

    def _show(self) -> None:
        """Update the viewer and, if pacing is on, wait so motion plays at the chosen speed."""
        if self._viewer is not None:
            if self._viewer.is_running():
                self._viewer.sync()
            else:
                self._viewer = None  # the user closed the window: carry on headless
        if self.realtime is None:
            return
        now = time.perf_counter()
        if self._anchor is None:
            self._anchor = (now, float(self.data.time))
            return
        wall0, sim0 = self._anchor
        delay = wall0 + (float(self.data.time) - sim0) / self.realtime - now
        if delay > 0:
            time.sleep(delay)
        elif delay < -0.1:
            # Behind schedule, e.g. the sim sat idle while the model was thinking: re-anchor
            # instead of fast-forwarding to catch up.
            self._anchor = (now, float(self.data.time))

    def _settle(self, seconds: float) -> None:
        self._step(int(seconds / self.model.opt.timestep))

    def _tcp_pos(self) -> Array:
        return np.array(self.data.site_xpos[self._tcp], dtype=np.float64)

    def _body_pos(self, name: str) -> Array:
        return np.array(self.data.body(name).xpos, dtype=np.float64)

    # ------------------------------------------------------------------- IK
    def _solve_ik(self, target: Array, q0: Array, iters: int = 300) -> Array | None:
        m, d = self.model, self._ik_data
        d.qpos[:] = self.data.qpos
        d.qpos[:ARM_JOINTS] = q0
        jacp = np.zeros((3, m.nv))
        jacr = np.zeros((3, m.nv))
        target_quat = np.zeros(4)
        mujoco.mju_mat2Quat(target_quat, self._down.flatten())
        cur_quat = np.zeros(4)
        cur_inv = np.zeros(4)
        err_quat = np.zeros(4)
        rot_err = np.zeros(3)
        lo = m.jnt_range[:ARM_JOINTS, 0]
        hi = m.jnt_range[:ARM_JOINTS, 1]
        for _ in range(iters):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            pos_err = target - d.site_xpos[self._tcp]
            mujoco.mju_mat2Quat(cur_quat, d.site_xmat[self._tcp])
            # World-frame orientation error (the Jacobian is in the world frame too).
            mujoco.mju_negQuat(cur_inv, cur_quat)
            mujoco.mju_mulQuat(err_quat, target_quat, cur_inv)
            mujoco.mju_quat2Vel(rot_err, err_quat, 1.0)
            if np.linalg.norm(pos_err) < 1e-3 and np.linalg.norm(rot_err) < 1e-2:
                return np.array(d.qpos[:ARM_JOINTS], dtype=np.float64)
            mujoco.mj_jacSite(m, d, jacp, jacr, self._tcp)
            jac = np.vstack([jacp[:, :ARM_JOINTS], jacr[:, :ARM_JOINTS]])
            err = np.concatenate([pos_err, rot_err])
            dq = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(6), err)
            d.qpos[:ARM_JOINTS] = np.clip(d.qpos[:ARM_JOINTS] + dq, lo, hi)
        return None

    def _plan_path(self, target: Array) -> list[Array]:
        start = self._tcp_pos()
        dist = float(np.linalg.norm(target - start))
        n = max(1, int(np.ceil(dist / WAYPOINT_STEP)))
        q = self.data.qpos[:ARM_JOINTS].copy()
        path: list[Array] = []
        for i in range(1, n + 1):
            wp = start + (target - start) * i / n
            q_next = self._solve_ik(wp, q)
            if q_next is None:
                raise SimError(
                    ErrorCode.UNREACHABLE, f"no IK solution near ({wp[0]:.2f}, {wp[1]:.2f}, {wp[2]:.2f})"
                )
            path.append(q_next)
            q = q_next
        return path

    def _move_tcp(self, target: Array, speed: float) -> None:
        if not g.reachable(float(target[0]), float(target[1])):
            raise SimError(
                ErrorCode.UNREACHABLE, f"({target[0]:.2f}, {target[1]:.2f}) is outside the arm's reach"
            )
        for area in self.faults.unreachable_areas:
            if area.contains(float(target[0]), float(target[1])):
                raise SimError(ErrorCode.UNREACHABLE, "target is blocked (no IK solution)")
        path = self._plan_path(target)
        seg_steps = max(1, int(WAYPOINT_STEP / speed / self.model.opt.timestep))
        q_prev = self.data.ctrl[:ARM_JOINTS].copy()
        for q in path:
            for k in range(1, seg_steps + 1):
                self.data.ctrl[:ARM_JOINTS] = q_prev + (q - q_prev) * k / seg_steps
                self._step(1)
            q_prev = q
        self._settle(0.25)
        err = float(np.linalg.norm(self._tcp_pos() - target))
        if err > 0.015:
            raise SimError(ErrorCode.COLLISION, f"arm stopped {err * 100:.1f} cm short of its target")

    def _set_fingers(self, open_: bool) -> None:
        self.data.ctrl[7] = GRIPPER_OPEN if open_ else GRIPPER_CLOSED
        self._settle(SETTLE_S)
        self._gripper_open = open_

    def _finger_width(self) -> float:
        return float(self.data.joint("finger_joint1").qpos[0] + self.data.joint("finger_joint2").qpos[0])

    def _attach(self, object_id: str) -> None:
        eq = self._welds[object_id]
        hand_pos, hand_quat = self.data.xpos[self._hand], self.data.xquat[self._hand]
        obj = self.data.body(object_id)
        neg = np.zeros(4)
        mujoco.mju_negQuat(neg, hand_quat)
        relpos = np.zeros(3)
        mujoco.mju_rotVecQuat(relpos, obj.xpos - hand_pos, neg)
        relquat = np.zeros(4)
        mujoco.mju_mulQuat(relquat, neg, obj.xquat)
        self.model.eq_data[eq, :3] = 0.0  # anchor
        self.model.eq_data[eq, 3:6] = relpos
        self.model.eq_data[eq, 6:10] = relquat
        self.model.eq_data[eq, 10] = 1.0  # torquescale
        self.data.eq_active[eq] = 1
        self._holding = object_id

    def _detach(self) -> None:
        if self._holding is not None:
            self.data.eq_active[self._welds[self._holding]] = 0
        self._holding = None

    # -------------------------------------------------------------- observe
    def _infer_support(self, oid: str, pos: Array) -> str:
        if oid == self._holding:
            return "gripper"
        me = self._objects[oid]
        for other in self._objects.values():
            if other.id == oid:
                continue
            opos = self._body_pos(other.id)
            dxy = float(np.hypot(*(pos[:2] - opos[:2])))
            if other.kind == "bowl":
                if dxy < other.size_m / 2 - 0.01 and pos[2] < g.BOWL_FLOOR + me.height_m / 2 + SUPPORT_TOL:
                    return other.id
            elif other.kind == "cube" and dxy < other.size_m / 2:
                expected = opos[2] + other.height_m / 2 + me.height_m / 2
                if abs(pos[2] - expected) < SUPPORT_TOL:
                    return other.id
        if abs(pos[2] - (g.TABLE_Z + me.height_m / 2)) < SUPPORT_TOL:
            return TABLE
        return "unknown"

    def observe(self) -> Scene:
        objects = []
        for oid, o in self._objects.items():
            pos = self._body_pos(oid)
            support = TABLE if o.kind == "bowl" else self._infer_support(oid, pos)
            objects.append(
                o.model_copy(
                    update={
                        "position": Vec3(
                            x=round(float(pos[0]), 4), y=round(float(pos[1]), 4), z=round(float(pos[2]), 4)
                        ),
                        "support": support,
                    }
                )
            )
        tcp = self._tcp_pos()
        return Scene(
            objects=tuple(objects),
            gripper=GripperState(
                position=Vec3(
                    x=round(float(tcp[0]), 4), y=round(float(tcp[1]), 4), z=round(float(tcp[2]), 4)
                ),
                is_open=self._gripper_open,
                holding=self._holding,
            ),
            zones=tuple(self.spec.zones),
            regions=dict(self.spec.regions),
            workspace=self.spec.workspace,
            home=g.HOME,
        )

    # --------------------------------------------------------------- skills
    def move_to(self, position: Vec3, speed: float) -> GripperState:
        if not g.GRIPPER_Z_MIN <= position.z <= g.GRIPPER_Z_MAX:
            raise SimError(ErrorCode.UNREACHABLE, f"z={position.z:.2f} is outside the gripper's height range")
        self._move_tcp(np.array([position.x, position.y, position.z]), speed)
        return self.observe().gripper

    def pick(
        self, object_id: str, grasp_offset: tuple[float, float] = (0.0, 0.0), speed: float = 0.25
    ) -> ObjectState:
        scene = self.observe()
        obj = scene.get(object_id)
        if obj is None:
            raise SimError(ErrorCode.UNKNOWN_OBJECT, f"no object with id {object_id!r}")
        if self._holding is not None:
            raise SimError(ErrorCode.ALREADY_HOLDING, f"already holding {self._holding}")
        if not obj.graspable:
            raise SimError(ErrorCode.NOT_GRASPABLE, f"{object_id} is a {obj.kind} and cannot be grasped")
        on_top = scene.children(object_id)
        if on_top:
            raise SimError(
                ErrorCode.OBSTRUCTED,
                f"{object_id} has {', '.join(o.id for o in on_top)} on top of it",
                blocking=[o.id for o in on_top],
            )
        p = obj.position
        x, y = p.x + grasp_offset[0], p.y + grasp_offset[1]
        hover_z = max(g.HOVER_Z, p.z + obj.height_m / 2 + PRE_GRASP_CLEARANCE)
        self._set_fingers(True)
        self._move_tcp(np.array([x, y, hover_z]), speed)
        self._move_tcp(np.array([x, y, max(p.z, 0.015)]), speed / 2)
        self._set_fingers(False)
        missed = self._finger_width() < MIN_FINGER_WIDTH
        injected = self._rng.random() < self.faults.grasp_fail_rate
        if missed or injected:
            self._set_fingers(True)
            self._move_tcp(np.array([x, y, hover_z]), speed)
            reason = "fingers closed on nothing" if missed else "grasp slipped"
            raise SimError(
                ErrorCode.GRASP_FAILED, f"{reason} at {object_id}", grasp_offset=list(grasp_offset)
            )
        self._attach(object_id)
        self._move_tcp(np.array([x, y, hover_z]), speed)
        held = self.observe().get(object_id)
        assert held is not None
        return held

    def _release_at(
        self, x: float, y: float, z_release: float, expected_support: str, speed: float
    ) -> ObjectState:
        if self._holding is None:
            raise SimError(ErrorCode.NOT_HOLDING, "the gripper is not holding anything")
        held_id = self._holding
        if self._rng.random() < self.faults.place_fail_rate:
            x += 0.08  # injected fault: release off-target so physics makes it fall
        hover_z = max(g.HOVER_Z, z_release + PRE_GRASP_CLEARANCE)
        self._move_tcp(np.array([x, y, hover_z]), speed)
        self._move_tcp(np.array([x, y, z_release]), speed / 2)
        self._detach()
        self._set_fingers(True)
        self._move_tcp(np.array([x, y, hover_z]), speed)
        self._settle(SETTLE_S)
        landed = self.observe().get(held_id)
        assert landed is not None
        if landed.support != expected_support:
            raise SimError(
                ErrorCode.UNSTABLE,
                f"{held_id} did not stay on {expected_support}; it is now on {landed.support}",
                landed_at=landed.position.model_dump(),
                support=landed.support,
            )
        return landed

    def place_on(self, target_id: str, speed: float = 0.25) -> ObjectState:
        if self._holding is None:
            raise SimError(ErrorCode.NOT_HOLDING, "the gripper is not holding anything")
        scene = self.observe()
        held = scene.get(self._holding)
        target = scene.get(target_id)
        if target is None:
            raise SimError(ErrorCode.UNKNOWN_OBJECT, f"no object with id {target_id!r}")
        assert held is not None
        if target.id == held.id:
            raise SimError(ErrorCode.INVALID_ARGS, "cannot place an object on itself")
        if target.kind == "sphere":
            raise SimError(ErrorCode.UNSTABLE, f"nothing can rest on {target_id} (a sphere)")
        if target.kind == "bowl":
            if len(scene.children(target_id)) >= g.BOWL_CAPACITY:
                raise SimError(ErrorCode.COLLISION, f"{target_id} is full")
            z = g.BOWL_FLOOR + held.height_m / 2 + RELEASE_GAP + 0.01
        else:
            if scene.children(target_id):
                raise SimError(ErrorCode.OBSTRUCTED, f"{target_id} already has something on top")
            if held.size_m > target.size_m + g.STACK_SIZE_TOLERANCE:
                raise SimError(ErrorCode.UNSTABLE, f"{held.id} is too large to balance on {target_id}")
            z = target.position.z + target.height_m / 2 + held.height_m / 2 + RELEASE_GAP
        return self._release_at(target.position.x, target.position.y, z, target_id, speed)

    def place_at(self, x: float, y: float, speed: float = 0.25) -> ObjectState:
        if self._holding is None:
            raise SimError(ErrorCode.NOT_HOLDING, "the gripper is not holding anything")
        scene = self.observe()
        held = scene.get(self._holding)
        assert held is not None
        hit = g.footprint_clear(x, y, held.size_m / 2, scene.objects, ignore={held.id})
        if hit is not None:
            raise SimError(ErrorCode.COLLISION, f"({x:.2f}, {y:.2f}) collides with {hit}", colliding_with=hit)
        z = g.TABLE_Z + held.height_m / 2 + RELEASE_GAP
        return self._release_at(x, y, z, TABLE, speed)

    def set_gripper(self, open_: bool) -> GripperState:
        if open_ and self._holding is not None:
            raise SimError(
                ErrorCode.INVALID_STATE,
                f"holding {self._holding}; use place to release it so it is not dropped",
            )
        self._set_fingers(open_)
        return self.observe().gripper

    def home(self) -> GripperState:
        self._move_tcp(np.array([g.HOME.x, g.HOME.y, g.HOME.z]), 0.25)
        return self.observe().gripper

    # ---------------------------------------------------------------- camera
    def render(self, camera: str = "overview", width: int = RENDER_W, height: int = RENDER_H) -> bytes:
        """A PNG of the scene from a fixed camera (used by the vision check and for the demo)."""
        if camera not in CAMERAS:
            raise ValueError(f"unknown camera {camera!r}; available: {', '.join(CAMERAS)}")
        if self._renderer is None or (self._renderer.width, self._renderer.height) != (width, height):
            if self._renderer is not None:
                self._renderer.close()
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        rgb = np.asarray(self._renderer.render(), dtype=np.uint8)
        return encode_png(rgb)

    def close(self) -> None:
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if getattr(self, "_renderer", None) is not None:
            self._renderer.close()
            self._renderer = None
