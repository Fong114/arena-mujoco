"""Sim time as ROS message stamps."""

from __future__ import annotations

from builtin_interfaces.msg import Time


def make_stamp(sim_time: float) -> Time:
    """Sim time in seconds as a message stamp."""
    sec, nanosec = divmod(round(sim_time * 1e9), 1_000_000_000)
    return Time(sec=sec, nanosec=nanosec)
