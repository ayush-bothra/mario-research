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
        rng: random.Random = None,
        gravity_scale: Tuple[float, float] = (0.8, 1.2),
        friction_scale: Tuple[float, float] = (0.8, 1.2),
        jump_scale: Tuple[float, float] = (0.9, 1.1)
    ) -> "PhysicsConfig":
        """
        Samples physics parameters from controlled in-distribution ranges (e.g. ±20% gravity/friction).
        """
        if rng is None:
            rng = random.Random()
        
        base_g = 0.65
        base_f = 0.5
        base_j = -13.0

        g = base_g * rng.uniform(*gravity_scale)
        f = base_f * rng.uniform(*friction_scale)
        j = base_j * rng.uniform(*jump_scale)

        # Scale dependent gravity parameters proportionally
        jump_cut_g = 2.2 * (g / base_g)
        fall_g = 1.4 * (g / base_g)

        return cls(
            gravity=g,
            friction=f,
            jump_vel=j,
            accel=2.5,
            jump_cut_gravity=jump_cut_g,
            fall_gravity=fall_g,
            max_fall_speed=12.0
        )

    @classmethod
    def get_ood_preset(cls, name: str) -> "PhysicsConfig":
        """
        Returns fixed extreme Out-Of-Distribution (OOD) physical parameter presets.
        """
        base_g = 0.65
        base_f = 0.5
        base_j = -13.0

        presets: Dict[str, Dict[str, float]] = {
            # Moon / Ice: Low gravity, High friction
            "moon_ice": {
                "g_scale": 0.4, "f_scale": 1.8, "j_scale": 0.9
            },
            # Jupiter / Mud: High gravity, High friction
            "jupiter_mud": {
                "g_scale": 1.8, "f_scale": 1.8, "j_scale": 1.1
            },
            # Low Gravity / Slippery: Low gravity, Low friction
            "low_gravity_slippery": {
                "g_scale": 0.4, "f_scale": 0.3, "j_scale": 0.9
            },
            # High Gravity / Slippery: High gravity, Low friction
            "high_gravity_slippery": {
                "g_scale": 1.8, "f_scale": 0.3, "j_scale": 1.1
            }
        }

        if name not in presets:
            raise ValueError(f"Unknown OOD preset '{name}'. Available: {list(presets.keys())}")

        p = presets[name]
        g = base_g * p["g_scale"]
        f = base_f * p["f_scale"]
        j = base_j * p["j_scale"]

        return cls(
            gravity=g,
            friction=f,
            jump_vel=j,
            accel=2.5,
            jump_cut_gravity=2.2 * p["g_scale"],
            fall_gravity=1.4 * p["g_scale"],
            max_fall_speed=12.0
        )
