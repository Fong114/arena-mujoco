import socket
import struct
import threading
import time

import pytest

REQUEST = struct.Struct('<I')
REPLY = struct.Struct('<?d')


@pytest.fixture
def ros():
    import rclpy

    rclpy.init()
    yield
    rclpy.shutdown()


@pytest.fixture
def controller(ros):
    from arena_mujoco import context
    from arena_mujoco.run_mujoco import MujocoController
    from arena_mujoco.scene import SceneStore

    class RecordingStore(SceneStore):
        def __init__(self) -> None:
            super().__init__()
            self.threads: list[threading.Thread] = []

        def step(self, n: int = 1) -> None:
            self.threads.append(threading.current_thread())
            super().step(n)

    store = RecordingStore()
    context.set_scene_store(store)
    node = MujocoController(store, headless=True)
    try:
        yield node, store
    finally:
        node.destroy_node()


def test_socket_steps_run_on_the_thread_spinning_the_server(controller):
    import rclpy.executors
    from arena_rclpy_mixins.step_socket import socket_path

    node, store = controller
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, name='spinner', daemon=True)
    spinner.start()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.settimeout(10.0)
            client.connect(socket_path())
            client.send(REQUEST.pack(25))
            ok, sim_time = REPLY.unpack(client.recv(REPLY.size))
    finally:
        executor.shutdown()
        spinner.join(10.0)
    assert ok and sim_time >= 0.05 - 1e-9
    assert store.threads and set(store.threads) == {spinner}


def test_a_step_window_publishes_the_clock_at_every_ros_period(controller):
    import rclpy
    import rclpy.executors
    import rosgraph_msgs.msg
    import std_srvs.srv
    from arena_mujoco_msgs.srv import SetLoopRates
    from arena_rclpy_mixins.step_socket import socket_path

    node, _ = controller
    listener = rclpy.create_node('clock_listener')
    stamps: list[float] = []
    listener.create_subscription(rosgraph_msgs.msg.Clock, '/clock', lambda msg: stamps.append(msg.clock.sec + msg.clock.nanosec * 1e-9), 100)
    rates = listener.create_client(SetLoopRates, 'mujoco/SetLoopRates')
    pause = listener.create_client(std_srvs.srv.Trigger, 'mujoco/PauseSimulation')
    executor = rclpy.executors.SingleThreadedExecutor()
    executor.add_node(node)
    executor.add_node(listener)
    spinner = threading.Thread(target=executor.spin, name='spinner', daemon=True)
    spinner.start()
    try:
        assert rates.wait_for_service(timeout_sec=10.0)
        assert rates.call(SetLoopRates.Request(physics=0.002, ros=0.01, render=0.01), timeout_sec=10.0).success
        deadline = time.monotonic() + 10.0
        while node.count_subscribers('/clock') < 1 and time.monotonic() < deadline:
            time.sleep(0.05)
        assert pause.wait_for_service(timeout_sec=10.0)
        assert pause.call(std_srvs.srv.Trigger.Request(), timeout_sec=10.0).success
        seen = -1
        while seen != len(stamps):
            seen = len(stamps)
            time.sleep(0.5)
        start = stamps[-1]
        stamps.clear()
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.settimeout(10.0)
            client.connect(socket_path())
            client.send(REQUEST.pack(40))
            ok, _ = REPLY.unpack(client.recv(REPLY.size))
        time.sleep(1.0)
    finally:
        executor.shutdown()
        spinner.join(10.0)
        listener.destroy_node()
    assert ok
    assert stamps == pytest.approx([start + 0.01 * k for k in range(1, 9)])
