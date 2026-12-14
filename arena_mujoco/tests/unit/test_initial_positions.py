from pathlib import Path

import mujoco
import pytest
import sensor_msgs.msg

from arena_mujoco import context, control
from arena_mujoco.scene import SceneStore
from arena_mujoco.services.SpawnUrdf import RobotEntry, _attach_robot, _initial_positions, _mujoco_compat

_INERTIAL = '<inertial><mass value="1.0"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>'
_URDF = f"""<robot name="r">
  <link name="base">{_INERTIAL}</link>
  <link name="shin">{_INERTIAL}<collision><origin xyz="0 0 -0.2"/><geometry><box size="0.05 0.05 0.4"/></geometry></collision></link>
  <joint name="knee" type="revolute"><parent link="base"/><child link="shin"/><axis xyz="0 1 0"/><limit lower="-2" upper="2" effort="50" velocity="10"/></joint>
  <ros2_control name="r_system" type="system">
    <hardware><plugin>gz_ros2_control/GazeboSimSystem</plugin></hardware>
    <joint name="knee">
      <command_interface name="position"/>
      <state_interface name="position"><param name="initial_value">0.7</param></state_interface>
    </joint>
  </ros2_control>
</robot>
"""


def test_a_robot_spawns_at_its_ros2_control_initial_positions_and_holds_them(tmp_path: Path):
    urdf = tmp_path / 'r.urdf'
    urdf.write_text(_URDF)
    compat, command_interfaces, _ = _mujoco_compat(str(urdf))
    robot_spec = mujoco.MjSpec.from_file(compat)
    store = SceneStore()
    store.ensure_env(0)
    context.set_scene_store(store)
    entry = RobotEntry(
        robot_model='r',
        tf_prefix='env_0/r/',
        base_frame='base',
        prim_name='r_base',
        localization=False,
        joint_names=('knee',),
        joint_states_topic='',
        cmd_vel_topic='',
        odom_topic='',
        command_interfaces=command_interfaces,
        urdf_sensors={},
        sensors=(),
        initial_positions=_initial_positions(str(urdf)),
    )

    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        root = _attach_robot(spec, store.asset_cache(0), robot_spec, 'r_', 'base', (0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 0.0), False)
        control._pre_compile(0, spec, root, entry, ['knee'])
        return root

    store.add_body(0, build)
    store.recompile(0)
    robot = control._Robot(0, ('knee',), control._pending.pop('r_base'), 'r_base')
    robot.mjcf_joints = control._pending_mjcf.pop('r_base')
    control._apply_initial_positions(0, robot, entry.initial_positions)
    model = store.get_model(0)
    data = store.get_data(0)
    knee = model.joint(robot.mjcf_joints['knee']).qposadr[0]
    assert entry.initial_positions == {'knee': 0.7}
    assert data.qpos[knee] == pytest.approx(0.7)
    store.step(500)
    assert data.qpos[knee] == pytest.approx(0.7, abs=0.05)


def test_a_welded_robot_stays_where_it_is_teleported_across_a_recompile(tmp_path: Path):
    urdf = tmp_path / 'r.urdf'
    urdf.write_text(_URDF)
    robot_spec = mujoco.MjSpec.from_file(_mujoco_compat(str(urdf))[0])
    store = SceneStore()
    store.ensure_env(0)
    yaw = (0.7071067811865476, 0.0, 0.0, 0.7071067811865476)
    store.add_body(0, lambda spec: _attach_robot(spec, store.asset_cache(0), robot_spec, 'r_', 'base', (1.0, 2.0, 0.0), yaw, False))
    store.recompile(0)
    assert store.get_body_pose(0, 'r_base')[0] == pytest.approx((1.0, 2.0, 0.0))
    assert store.set_body_pose(0, 'r_base', (5.0, 6.0, 0.0), (1.0, 0.0, 0.0, 0.0))
    store.recompile(0)
    pos, quat = store.get_body_pose(0, 'r_base')
    assert pos == pytest.approx((5.0, 6.0, 0.0))
    assert quat == pytest.approx((1.0, 0.0, 0.0, 0.0))


def _floating_robot(tmp_path: Path) -> SceneStore:
    urdf = tmp_path / 'r.urdf'
    urdf.write_text(_URDF)
    robot_spec = mujoco.MjSpec.from_file(_mujoco_compat(str(urdf))[0])
    store = SceneStore()
    store.ensure_env(0)
    store.add_body(0, lambda spec: _attach_robot(spec, store.asset_cache(0), robot_spec, 'r_', 'base', (0.0, 0.0, 5.0), (1.0, 0.0, 0.0, 0.0), True))
    spec = store.get_spec(0)
    assert spec is not None
    store.hold_body(0, spec.body('r_base'))
    store.recompile(0)
    return store


def test_a_floating_robot_is_held_at_its_spawn_pose_until_its_first_teleport(tmp_path: Path):
    store = _floating_robot(tmp_path)
    store.step(500)
    assert store.get_body_pose(0, 'r_base')[0] == pytest.approx((0.0, 0.0, 5.0), abs=0.02)
    assert store.set_body_pose(0, 'r_base', (1.0, 0.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    store.step(100)
    assert store.get_body_pose(0, 'r_base')[0][2] < 2.9


def test_a_teleported_robot_stays_free_after_a_deletion_and_a_recompile(tmp_path: Path):
    store = _floating_robot(tmp_path)
    store.add_body(0, lambda spec: spec.worldbody.add_body(name='box'))
    store.recompile(0)
    assert store.remove(0, 'box')
    store.recompile(0)
    assert store.set_body_pose(0, 'r_base', (1.0, 0.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    store.recompile(0)
    store.step(100)
    assert store.get_body_pose(0, 'r_base')[0][2] < 2.9


def test_a_held_robot_can_be_removed(tmp_path: Path):
    store = _floating_robot(tmp_path)
    assert store.remove(0, 'r_base')
    store.recompile(0)
    assert store.get_body_pose(0, 'r_base') is None


def test_a_teleport_stops_the_robot_and_puts_servo_joints_at_their_targets(tmp_path: Path):
    urdf = tmp_path / 'r.urdf'
    urdf.write_text(_URDF)
    robot_spec = mujoco.MjSpec.from_file(_mujoco_compat(str(urdf))[0])
    store = SceneStore()
    store.ensure_env(0)

    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        root = _attach_robot(spec, store.asset_cache(0), robot_spec, 'r_', 'base', (0.0, 0.0, 5.0), (1.0, 0.0, 0.0, 0.0), True)
        knee = next(joint for joint in spec.joints if joint.name.endswith('knee'))
        control._add_position_actuator(spec, knee, 'knee_pos', None)
        return root

    store.add_body(0, build)
    store.recompile(0)
    model, data = store.get_model(0), store.get_data(0)
    assert model is not None and data is not None
    data.ctrl[model.actuator('knee_pos').id] = 0.4
    data.qvel[:] = 1.0
    assert store.set_body_pose(0, 'r_base', (0.0, 0.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    knee = next(model.joint(i) for i in range(model.njnt) if model.joint(i).name.endswith('knee'))
    assert data.qpos[knee.qposadr[0]] == pytest.approx(0.4)
    assert not data.qvel.any()


def test_a_robot_is_commanded_back_to_its_initial_positions(tmp_path: Path):
    urdf = tmp_path / 'r.urdf'
    urdf.write_text(_URDF)
    robot_spec = mujoco.MjSpec.from_file(_mujoco_compat(str(urdf))[0])
    store = SceneStore()
    store.ensure_env(0)
    context.set_scene_store(store)

    def build(spec: mujoco.MjSpec) -> mujoco.MjsBody:
        root = _attach_robot(spec, store.asset_cache(0), robot_spec, 'r_', 'base', (0.0, 0.0, 5.0), (1.0, 0.0, 0.0, 0.0), True)
        knee = next(joint for joint in spec.joints if joint.name.endswith('knee'))
        control._add_position_actuator(spec, knee, 'knee_pos', None)
        return root

    store.add_body(0, build)
    store.recompile(0)
    robot = control._Robot(0, ('knee',), {'knee': ('knee_pos', '', '')}, 'r_base')
    robot.initial_positions = _initial_positions(str(urdf))
    robot.resolve(store.get_model(0))
    robot.stage_position(sensor_msgs.msg.JointState(name=['knee'], position=[-1.2]))
    robot.command_initial_positions()
    data = store.get_data(0)
    assert data is not None
    assert data.ctrl[0] == pytest.approx(0.7)
    robot.apply_and_publish(0.0)
    assert data.ctrl[0] == pytest.approx(0.7)
