import random
from dataclasses import dataclass
from typing import Tuple, Dict


@dataclass
class PhysicsConfig:
    """
    Physical context parameters governing Mario game physics.
    Base values derived from final.py defaults.
    """

    gravity: float = 0.65
    friction: float = 0.5
    jump_vel: float = -13.0
    accel: float = 2.5
    jump_cut_gravity: float = 2.2
    fall_gravity: float = 1.4
    max_fall_speed: float = 12.0

    @classmethod
    def default(cls) -> "PhysicsConfig":
        return cls()

    @classmethod
    def sample_in_distribution(
        cls,
        rng: random.Random,
        gravity_scale: Tuple[float, float] = (0.8, 1.2),
        friction_scale: Tuple[float, float] = (0.8, 1.2),
        jump_scale: Tuple[float, float] = (0.9, 1.1),
    ) -> "PhysicsConfig":
        """
        Samples physics parameters from controlled in-distribution ranges (e.g. ±20% gravity/friction).
        """
        if rng is None:
            rng = random.Random()

        g = cls.gravity * rng.uniform(*gravity_scale)
        f = cls.friction * rng.uniform(*friction_scale)
        j = cls.jump_vel * rng.uniform(*jump_scale)

        # Scale dependent gravity parameters proportionally
        g_scale = rng.uniform(*gravity_scale)
        jump_cut_g = cls.jump_cut_gravity * g_scale
        fall_g = cls.fall_gravity * g_scale

        return cls(
            gravity=g,
            friction=f,
            jump_vel=j,
            accel=cls.accel,
            jump_cut_gravity=jump_cut_g,
            fall_gravity=fall_g,
            max_fall_speed=cls.max_fall_speed,
        )

    @classmethod
    def get_ood_preset(cls, name: str) -> "PhysicsConfig":
        """
        Returns fixed extreme Out-Of-Distribution (OOD) physical parameter presets.
        """
        presets: Dict[str, Dict[str, float]] = {
            # Moon / Ice: Low gravity, High friction
            "moon_ice": {"g_scale": 0.4, "f_scale": 1.8, "j_scale": 0.9},
            # Jupiter / Mud: High gravity, High friction
            "jupiter_mud": {"g_scale": 1.8, "f_scale": 1.8, "j_scale": 1.1},
            # Low Gravity / Slippery: Low gravity, Low friction
            "low_gravity_slippery": {"g_scale": 0.4, "f_scale": 0.3, "j_scale": 0.9},
            # High Gravity / Slippery: High gravity, Low friction
            "high_gravity_slippery": {"g_scale": 1.8, "f_scale": 0.3, "j_scale": 1.1},
        }

        if name not in presets:
            raise ValueError(
                f"Unknown OOD preset '{name}'. Available: {list(presets.keys())}"
            )

        p = presets[name]
        g = cls.gravity * p["g_scale"]
        f = cls.friction * p["f_scale"]
        j = cls.jump_vel * p["j_scale"]

        return cls(
            gravity=g,
            friction=f,
            jump_vel=j,
            accel=cls.accel,
            jump_cut_gravity=cls.jump_cut_gravity * p["g_scale"],
            fall_gravity=cls.fall_gravity * p["g_scale"],
            max_fall_speed=cls.max_fall_speed,
        )
