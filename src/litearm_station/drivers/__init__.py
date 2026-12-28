from .base import ArmDriver, DriverError
from .fake import FakeArmDriver

__all__ = ["ArmDriver", "DriverError", "FakeArmDriver", "create_driver"]


def create_driver(cfg, *, read_only: bool = False):
    """Create the driver selected by ``cfg.driver`` / ``cfg.arms``."""
    mode = cfg.driver.mode
    if mode == "fake":
        from .fake import FakeArmDriver

        return FakeArmDriver(max_joint_speed=cfg.station.max_speed, read_only=read_only)
    from .litearm import LitearmArmDriver

    arm_name, arm = cfg.primary_arm()
    return LitearmArmDriver(
        mode=mode,
        port=arm.port or None,
        home=list(arm.home),
        max_joint_speed=cfg.station.max_speed,
        kp_scale=arm.kp_scale,
        kd_scale=arm.kd_scale,
        require_grip=arm.require_grip,
        set_paddle_payload=arm.set_paddle_payload,
        project_dir=cfg.driver.project_dir or None,
        read_only=read_only,
        realtime=cfg.driver.realtime,
    )
