import mujoco
import pytest
from arena_mujoco_msgs.msg import Floor
from arena_mujoco_msgs.srv import SpawnFloors

from arena_mujoco import context
from arena_mujoco.scene import SceneStore
from arena_mujoco.services.SpawnFloors import spawn_floors_service


@pytest.mark.parametrize('level', [0.0, 3.0])
def test_the_top_of_a_floor_is_at_its_level(level: float):
    store = SceneStore()
    context.set_scene_store(store)
    floor = Floor(name='floor', x_length=4.0, y_length=4.0)
    floor.pos.z = level
    assert list(spawn_floors_service.kwargs['callback'](SpawnFloors.Request(env_id=0, floors=[floor]), SpawnFloors.Response()).ret) == [True]
    model, data = store.get_model(0), store.get_data(0)
    assert model is not None
    mujoco.mj_forward(model, data)
    slab = next(i for i in range(model.ngeom) if model.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX)
    assert float(data.geom_xpos[slab][2] + model.geom_size[slab][2]) == pytest.approx(level)
