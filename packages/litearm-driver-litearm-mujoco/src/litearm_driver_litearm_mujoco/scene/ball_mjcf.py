"""Shared contact and integration constants for the simulation arm model."""

from .spec import BOUNCE as B

PHYSICS_DT = 0.0005
# Contact duration ~ pi / sqrt(stiffness): 1e6 -> ~3 ms (a real ball impact is ~1 ms).
# A soft contact (3e4 -> 18 ms) adds energy over repeated contacts; keep the contact short.
BALL_STIFFNESS = 1.0e6
BALL_DAMPING = 90.0


def add_ball(world, position, ball_damp=BALL_DAMPING, ball_rgba=None):
    """Shared free ball and contact model. The caller supplies its world-frame center."""
    import mujoco

    ball = world.add_body(name="ball", pos=position)
    ball.add_freejoint()
    ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[B.BALL_RADIUS, 0, 0], mass=B.BALL_MASS,
                  rgba=list(ball_rgba) if ball_rgba is not None else [1.0, 0.5, 0.0, 1], contype=1, conaffinity=3,
                  condim=3, friction=[0.3, 0.005, 0.0001],
                  solref=[-BALL_STIFFNESS, -ball_damp], solimp=[0.95, 0.99, 0.001, 0.5, 2],
                  solmix=1e4)  # ball contact parameters dominate the mix with the paddle
