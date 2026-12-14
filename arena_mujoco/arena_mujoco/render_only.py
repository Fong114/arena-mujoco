"""Render-only mode: nothing steps, each pose packet places the scene and is drawn with the sim time it is stamped with."""

from __future__ import annotations

import json

import mujoco
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_msgs.msg import TFMessage

from arena_mujoco.scene import SceneStore, sanitize_id
from arena_mujoco.scene_node import SceneNode
from arena_mujoco.sensors.camera import CameraImagePublisher
from arena_mujoco.sensors.core import active_publishers, publish_due
from arena_mujoco.sensors.laser import LaserScanPublisher
from arena_mujoco.services.SpawnUrdf import robot_body

WORLD = 'world'
_GATED_OUTPUTS = {CameraImagePublisher: 'sensor_msgs/msg/Image', LaserScanPublisher: 'sensor_msgs/msg/LaserScan'}
_TICK_S = 0.02


def apply_poses(store: SceneStore, packet: TFMessage) -> set[int]:
    """Place the bodies a packet names and redo the kinematics of their envs with every joint at rest, returns those envs."""
    placed: set[int] = set()
    for transform in packet.transforms:
        parent, child = transform.header.frame_id, transform.child_frame_id
        name = robot_body(child) or sanitize_id(child) if parent == WORLD else f'{sanitize_id(parent)}_{child}'
        t, q = transform.transform.translation, transform.transform.rotation
        placed.update(env_id for env_id in store.env_ids() if store.place_body(env_id, name, (t.x, t.y, t.z), (q.w, q.x, q.y, q.z)))
    for env_id in placed:
        model = store.get_model(env_id)
        data = store.get_data(env_id)
        if model is None or data is None:
            continue
        driven = model.jnt_qposadr[model.jnt_type != mujoco.mjtJoint.mjJNT_FREE]
        data.qpos[driven] = model.qpos0[driven]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_camlight(model, data)
    return placed


class RenderController(SceneNode):
    """Server node that draws the cameras of robots another simulator moves."""

    def __init__(self, scene_store: SceneStore) -> None:
        super().__init__(scene_store)
        self._manifest: list[dict[str, object]] | None = None
        self._cameras_pub = self.create_publisher(String, 'mujoco/render/cameras', QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.create_subscription(TFMessage, 'mujoco/render/poses', self._cb_poses, QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
        self.create_timer(_TICK_S, self._tick)

    def _cb_poses(self, packet: TFMessage) -> None:
        if not packet.transforms:
            return
        stamp = next(iter(packet.transforms)).header.stamp
        self._scene_store.time = stamp.sec + stamp.nanosec * 1e-9
        self._scene_store.compile_dirty()
        publish_due(early=0.5, envs=apply_poses(self._scene_store, packet))

    def _tick(self) -> None:
        self._scene_store.compile_dirty()
        manifest: list[dict[str, object]] = [{'topic': sensor.spec.topic, 'type': _GATED_OUTPUTS[type(sensor)], 'period': 1.0 / sensor.rate_hz, 'depth': 2} for sensor in active_publishers() if type(sensor) in _GATED_OUTPUTS]
        if manifest != self._manifest:
            self._manifest = manifest
            self._cameras_pub.publish(String(data=json.dumps(manifest)))
