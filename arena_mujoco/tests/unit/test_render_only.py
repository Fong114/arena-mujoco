"""Scenes posed by another simulator's packets."""

import mujoco
import pytest
from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage

from arena_mujoco.render_only import WORLD, apply_poses
from arena_mujoco.scene import SceneStore


def _entry(parent: str, child: str, pos: tuple[float, float, float], quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)) -> TransformStamped:
    transform = TransformStamped()
    transform.header.frame_id, transform.child_frame_id = parent, child
    t, q = transform.transform.translation, transform.transform.rotation
    t.x, t.y, t.z = pos
    q.w, q.x, q.y, q.z = quat
    return transform


def _arm(free: bool, env_id: int = 0):
    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        base = spec.worldbody.add_body(name=f'env_{env_id}_Robots_r', pos=[0.0, 0.0, 0.5])
        base.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
        if free:
            base.add_freejoint().name = 'root'
        link = base.add_body(name=f'env_{env_id}_Robots_r_arm', pos=[0.0, 0.0, 1.0])
        link.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.1])
        link.add_joint(name='hinge', type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0.0, 0.0, 1.0])
        return base

    return build


@pytest.mark.parametrize('free', [True, False])
def test_a_packet_places_a_body_and_its_link(store: SceneStore, free: bool) -> None:
    store.add_body(0, _arm(free))
    store.recompile(0)
    packet = TFMessage(transforms=[_entry(WORLD, 'env_0/Robots/r', (4.0, 5.0, 0.1)), _entry('env_0/Robots/r', 'arm', (0.0, 0.0, 2.0), (0.0, 0.0, 0.0, 1.0))])
    assert apply_poses(store, packet) == {0}
    assert store.get_body_pose(0, 'env_0/Robots/r')[0] == pytest.approx((4.0, 5.0, 0.1))
    pos, quat = store.get_body_pose(0, 'env_0/Robots/r/arm')
    assert pos == pytest.approx((4.0, 5.0, 2.1))
    assert quat == pytest.approx((0.0, 0.0, 0.0, 1.0))


def test_a_packet_ignores_bodies_the_scene_does_not_hold(store: SceneStore) -> None:
    store.ensure_env(0)
    store.recompile(0)
    assert apply_poses(store, TFMessage(transforms=[_entry(WORLD, 'gone', (1.0, 0.0, 0.0))])) == set()


def test_a_packet_poses_only_the_env_that_holds_its_bodies(store: SceneStore) -> None:
    store.ensure_env(1)
    for env_id in (0, 1):
        store.add_body(env_id, _arm(True, env_id))
        store.recompile(env_id)
    assert apply_poses(store, TFMessage(transforms=[_entry(WORLD, 'env_1/Robots/r', (4.0, 5.0, 0.1))])) == {1}
    assert store.get_body_pose(1, 'env_1/Robots/r')[0] == pytest.approx((4.0, 5.0, 0.1))
    assert store.get_body_pose(0, 'env_0/Robots/r')[0] == pytest.approx((0.0, 0.0, 0.5))
