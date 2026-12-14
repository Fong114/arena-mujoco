import pytest
from arena_mujoco.scene import LoopRates, SceneStore
from arena_mujoco.stamp import make_stamp


@pytest.mark.parametrize(
    ('sim_time', 'sec', 'nanosec'),
    [(0.0, 0, 0), (11.98, 11, 980_000_000), (11.9999999999, 12, 0), (12.0000000001, 12, 0)],
)
def test_a_stamp_rounds_to_the_nanosecond_and_stays_below_one_second_of_them(sim_time: float, sec: int, nanosec: int):
    stamp = make_stamp(sim_time)
    assert (stamp.sec, stamp.nanosec) == (sec, nanosec)


def _stamp_ns(sim_time: float) -> int:
    stamp = make_stamp(sim_time)
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def test_a_long_run_keeps_the_clock_and_its_stamps_on_the_tick_grid_across_a_rate_change():
    store = SceneStore()
    for tick in range(1, 50_001):
        store.step(10)
        assert _stamp_ns(store.time) == tick * 20_000_000
    assert store.time == 500_000 * 0.002
    store.set_rates(LoopRates(0.001, 0.02, 0.02))
    for tick in range(50_001, 52_001):
        store.step(20)
        assert _stamp_ns(store.time) == tick * 20_000_000
