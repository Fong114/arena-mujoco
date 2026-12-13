import socket
import struct
import threading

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

