"""Lidar ray fans of every env due in a tick, cast in one thread-pool round."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

_SELF_GROUP = 5
_RAY_GROUPS = np.array([1, 1, 0, 0, 1, 0], dtype=np.uint8)

CAST_WORKERS = min(8, os.cpu_count() or 1)
MIN_RAYS_PER_WORKER = 512
_cast_pool = ThreadPoolExecutor(max_workers=CAST_WORKERS, thread_name_prefix='mj_ray')


@dataclass(eq=False)
class RayFan:
    """Sensor-frame rays from one site of one env, the hidden geoms unseen, ranges filled by cast_fans."""

    model: mujoco.MjModel
    data: mujoco.MjData
    site_id: int
    rays: np.ndarray
    hidden: np.ndarray
    range_min: float
    range_max: float
    workers: Sequence[mujoco.MjData] = ()
    ranges: np.ndarray | None = None


@dataclass(eq=False)
class _Aimed:
    fan: RayFan
    origin: np.ndarray
    world: np.ndarray
    dist: np.ndarray


def _aim(fan: RayFan) -> _Aimed:
    origin = np.array(fan.data.site_xpos[fan.site_id], dtype=np.float64)
    xmat = np.array(fan.data.site_xmat[fan.site_id], dtype=np.float64).reshape(3, 3)
    return _Aimed(fan, origin, fan.rays @ xmat.T, np.empty(len(fan.rays), dtype=np.float64))


def _cast(aimed: _Aimed, data: mujoco.MjData, start: int = 0, stride: int = 1) -> None:
    rays = np.ascontiguousarray(aimed.world[start::stride])
    if not len(rays):
        return
    dist = np.empty(len(rays), dtype=np.float64)
    geomid = np.empty(len(rays), dtype=np.int32)
    mujoco.mj_multiRay(aimed.fan.model, data, aimed.origin, rays.ravel(), _RAY_GROUPS, 1, -1, geomid, dist, None, len(rays), aimed.fan.range_max)
    aimed.dist[start::stride] = dist


def _cast_direct(group: list[_Aimed]) -> None:
    for aimed in group:
        _cast(aimed, aimed.fan.data)


def _cast_share(group: list[_Aimed], worker: mujoco.MjData, start: int, stride: int) -> None:
    mujoco.mj_copyData(worker, group[0].fan.model, group[0].fan.data)
    for aimed in group:
        _cast(aimed, worker, start, stride)


def _finish(aimed: _Aimed) -> None:
    fan, dist = aimed.fan, aimed.dist
    ranges = dist.astype(np.float32)
    ranges[(dist < 0.0) | (dist > fan.range_max)] = np.inf
    ranges[(dist >= 0.0) & (dist < fan.range_min)] = -np.inf
    fan.ranges = ranges


def _rounds(fans: Sequence[RayFan]) -> list[list[list[RayFan]]]:
    """Fans grouped per env and hidden set, at most one group per env in a round."""
    per_env: dict[int, dict[bytes, list[RayFan]]] = {}
    for fan in fans:
        per_env.setdefault(id(fan.data), {}).setdefault(np.asarray(fan.hidden, dtype=np.int64).tobytes(), []).append(fan)
    envs = [list(by_hidden.values()) for by_hidden in per_env.values()]
    return [[env[i] for env in envs if i < len(env)] for i in range(max((len(env) for env in envs), default=0))]


def _cast_round(groups: list[list[RayFan]]) -> None:
    share = max(1, CAST_WORKERS // len(groups))
    aimed = [[_aim(fan) for fan in fans] for fans in groups]
    jobs: list[Callable[[], None]] = []
    saved = []
    for fans, group in zip(groups, aimed, strict=True):
        model, hidden = fans[0].model, fans[0].hidden
        saved.append(model.geom_group[hidden].copy())
        model.geom_group[hidden] = _SELF_GROUP
        workers = max((fan.workers for fan in fans), key=len)
        count = min(share, len(workers), sum(len(fan.rays) for fan in fans) // MIN_RAYS_PER_WORKER)
        if count > 1:
            jobs.extend(lambda group=group, worker=workers[k], k=k, count=count: _cast_share(group, worker, k, count) for k in range(count))
        else:
            jobs.append(lambda group=group: _cast_direct(group))
    try:
        if len(jobs) == 1:
            jobs[0]()
        else:
            list(_cast_pool.map(lambda job: job(), jobs))
    finally:
        for fans, before in zip(groups, saved, strict=True):
            fans[0].model.geom_group[fans[0].hidden] = before
    for group in aimed:
        for one in group:
            _finish(one)


def cast_fans(fans: Sequence[RayFan]) -> None:
    """Fill the ranges of every fan, +inf without a hit in range_max and -inf below range_min, every env of a round cast in one pool round."""
    for groups in _rounds(fans):
        _cast_round(groups)


__all__ = ['CAST_WORKERS', 'MIN_RAYS_PER_WORKER', 'RayFan', 'cast_fans']
