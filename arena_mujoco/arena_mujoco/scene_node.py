"""ROS node of the MuJoCo server that edits the scene, without a say over its time."""

import rclpy.node
from arena_mujoco_msgs.srv import DeletePrims, ResetWorld
from arena_people_msgs.msg import PedestrianFrame

from arena_mujoco.lights import lighting
from arena_mujoco.scene import SceneStore
from arena_mujoco.services import services
from arena_mujoco.services.Articulated import forget_articulated
from arena_mujoco.services.SpawnPedestrians import frame_pedestrians, release_pedestrians, reset_env, update_pedestrians
from arena_mujoco.services.SpawnUrdf import forget_robots
from arena_mujoco.services.utils import SERVICE_QOS


class SceneNode(rclpy.node.Node):
    """Node with the spawn, edit and delete services of the scene."""

    def __init__(self, scene_store: SceneStore) -> None:
        super().__init__(node_name='mujoco')

        self._scene_store = scene_store

        self.__reset_world_srv = self.create_service(
            ResetWorld,
            'mujoco/ResetWorld',
            self._cb_reset_world,
            qos_profile=SERVICE_QOS,
        )
        self.__delete_prims_srv = self.create_service(
            DeletePrims,
            'mujoco/DeletePrims',
            self._cb_delete_prims,
            qos_profile=SERVICE_QOS,
        )

        for service in services:
            service.create(self)

        self._peds_sub = self.create_subscription(PedestrianFrame, '/mujoco/arena_peds', self._cb_peds, 10)

    def _cb_peds(self, msg: PedestrianFrame) -> None:
        update_pedestrians(frame_pedestrians(msg))

    def _cb_reset_world(
        self,
        request: ResetWorld.Request,
        response: ResetWorld.Response,
    ) -> ResetWorld.Response:
        env_id = int(request.env_id)
        self._scene_store.ensure_env(env_id)
        forget_robots(env_id, '')
        forget_articulated(env_id, '/')
        self._scene_store.detach_under(env_id, '')
        self._scene_store.remove_by_prefix(env_id, '')
        reset_env(env_id)
        lighting(env_id).clear()
        self._scene_store.recompile(env_id)
        response.ret = True
        return response

    def _cb_delete_prims(
        self,
        request: DeletePrims.Request,
        response: DeletePrims.Response,
    ) -> DeletePrims.Response:
        env_id = int(request.env_id)
        self._scene_store.ensure_env(env_id)
        ret: list[bool] = []
        for name in request.names:
            forget_robots(env_id, name)
            forget_articulated(env_id, name)
            if name.rstrip('/') == f'env_{env_id}':
                lighting(env_id).clear()
            if name.endswith('/'):
                release_pedestrians(name)
                ret.append(self._scene_store.remove_by_prefix(env_id, name[:-1]) > 0)
            else:
                ret.append(self._scene_store.remove(env_id, name))
        response.ret = ret
        return response
