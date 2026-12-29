"""Timing, paddle and ball constants used by the MuJoCo simulation scene."""

from __future__ import annotations

SIM_DT = 0.005  # physics step (s)
DECIMATION = 4  # physics steps per policy step
CONTROL_DT = SIM_DT * DECIMATION  # 0.02 s -> 50 Hz

PADDLE_LINK = "paddle"  # frame at the center of the playing face, +z = face normal


class BOUNCE:
    """Ball and reset constants used by the simulation scene when ball state is enabled."""

    BALL_RADIUS = 0.020  # m
    BALL_MASS = 0.0027  # kg
    BALL_LINEAR_DAMPING = 0.25  # 1/s, stand-in for air drag of a 2.7 g ball
    SPAWN_HEIGHT = 0.25  # m above the paddle face at reset
