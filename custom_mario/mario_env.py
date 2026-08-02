import numpy as np
import pygame
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Dict, Tuple, Any

from custom_mario.physics_config import PhysicsConfig
from custom_mario.mario_game import (
    WIDTH,
    HEIGHT,
    FPS,
    PLAYER_VEL,
    REGION_SIZE,
    Player,
    Block,
    Fire,
    Checkpoint,
    Spikes,
    Flying_enemy,
    Green_enemy,
    apply_action,
)


class CustomMarioEnv(gym.Env):
    """
    Headless Gymnasium Environment for Super Mario Bros Level 1-1.
    Evaluates agents under unobserved (hidden) physical context parameters.
    """

    metadata = {"render_modes": ["human", None], "render_fps": FPS}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        max_steps: int = 2500,
        physics_mode: str = "in_distribution",
        ood_preset: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.physics_mode = physics_mode
        self.ood_preset = ood_preset
        self._rng = np.random.default_rng(seed)

        # Pygame surface setup
        if not pygame.get_init():
            pygame.init()
        if self.render_mode == "human":
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption("Mario Research - Headless/Visual")
        else:
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT), flags=pygame.HIDDEN)

        # Action Space: 6 Discrete actions
        # 0: Idle, 1: Left, 2: Right, 3: Jump, 4: Right+Jump, 5: Left+Jump
        self.action_space = spaces.Discrete(6)

        # Observation Space: Exactly 28 normalized scalar values
        self.observation_space = spaces.Box(
            low=-10.0, high=10.0, shape=(28,), dtype=np.float32
        )

        self._block_size = 96
        self._enemy_size = 48
        self._green_enemy_size = 72
        self._spike_size = 16

        self._steps = 0
        self._x_offset = 0
        self._max_x = 0
        self._prev_x = 0
        self.current_physics: PhysicsConfig = PhysicsConfig.default()

        # Placeholders for game entities
        self.player: Player
        self.flag: Checkpoint
        self.objects = []
        self.green_enemies = []
        self.flying_enemies = []
        self.fires = []
        self.spikes = []

    def _sample_physics(self) -> PhysicsConfig:
        if self.physics_mode == "ood" and self.ood_preset:
            return PhysicsConfig.get_ood_preset(self.ood_preset)
        elif self.physics_mode == "in_distribution":
            import random
            py_rng = random.Random(int(self._rng.integers(0, 1000000)))
            return PhysicsConfig.sample_in_distribution(py_rng)
        else:
            return PhysicsConfig.default()

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self._steps = 0
        self._x_offset = 0
        self.current_physics = self._sample_physics()

        # Initialize Player
        start_x = self._block_size * 2
        start_y = HEIGHT - self._block_size - 100
        self.player = Player(start_x, start_y, 50, 50, physics=self.current_physics)
        self._max_x = self.player.rect.x
        self._prev_x = self.player.rect.x

        # Create Map Entities
        self.flag = Checkpoint(self._block_size * 60, HEIGHT - self._block_size - 128)

        self.fire1 = Fire(
            self._block_size * 19.5, HEIGHT - self._block_size * 1 - 64, 16, 32
        )
        self.fire2 = Fire(
            self._block_size * 34.25, HEIGHT - self._block_size * 2 - 64, 16, 32
        )
        self.fire3 = Fire(
            self._block_size * 44.5, HEIGHT - self._block_size * 1 - 64, 16, 32
        )
        self.fire1.on()
        self.fire2.on()
        self.fire3.on()
        self.fires = [self.fire1, self.fire2, self.fire3]

        self.flying_enemy1 = Flying_enemy(
            self._block_size * 10,
            HEIGHT - self._block_size * 3.5 - self._enemy_size,
            self._enemy_size,
            self._enemy_size,
        )
        self.flying_enemy2 = Flying_enemy(
            self._block_size * 24,
            HEIGHT - self._block_size * 2 - self._enemy_size,
            self._enemy_size,
            self._enemy_size,
        )
        self.flying_enemy1.fly()
        self.flying_enemy2.fly()
        self.flying_enemies = [self.flying_enemy1, self.flying_enemy2]

        self.green_enemy1 = Green_enemy(
            self._block_size * 17,
            HEIGHT - self._block_size - self._green_enemy_size - self._spike_size,
            self._green_enemy_size,
            self._enemy_size,
        )
        self.green_enemy2 = Green_enemy(
            self._block_size * 42,
            HEIGHT - self._block_size - self._green_enemy_size - self._spike_size,
            self._green_enemy_size,
            self._enemy_size,
        )
        self.green_enemy1.movement(self.player)
        self.green_enemy2.movement(self.player)
        self.green_enemies = [self.green_enemy1, self.green_enemy2]

        self.spikes = [
            Spikes(
                self._block_size * 5 + self._spike_size * 2,
                HEIGHT - self._block_size - self._spike_size * 2,
                self._spike_size,
                self._spike_size,
            ),
            Spikes(
                self._block_size * 5 + self._spike_size * 4,
                HEIGHT - self._block_size - self._spike_size * 2,
                self._spike_size,
                self._spike_size,
            ),
            Spikes(
                self._block_size * 28,
                HEIGHT - self._block_size - self._spike_size * 2,
                self._spike_size,
                self._spike_size,
            ),
            Spikes(
                self._block_size * 28 + self._spike_size * 2,
                HEIGHT - self._block_size - self._spike_size * 2,
                self._spike_size,
                self._spike_size,
            ),
            Spikes(
                self._block_size * 28 + self._spike_size * 4,
                HEIGHT - self._block_size - self._spike_size * 2,
                self._spike_size,
                self._spike_size,
            ),
        ]

        floor = [
            Block(i * self._block_size, HEIGHT - self._block_size, self._block_size)
            for i in range(0, (WIDTH * 6) // self._block_size)
        ]

        platforms = [
            Block(
                self._block_size * 3, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 6, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 7, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 8, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 9, HEIGHT - self._block_size * 3, self._block_size
            ),
            Block(
                self._block_size * 11, HEIGHT - self._block_size * 3, self._block_size
            ),
            Block(
                self._block_size * 18, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 20, HEIGHT - self._block_size * 3, self._block_size
            ),
            Block(
                self._block_size * 27, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 29, HEIGHT - self._block_size * 3, self._block_size
            ),
            Block(
                self._block_size * 33, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 34, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 35, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 36, HEIGHT - self._block_size * 3, self._block_size
            ),
            Block(
                self._block_size * 47, HEIGHT - self._block_size * 2, self._block_size
            ),
        ]

        stairs = [
            Block(
                self._block_size * 51, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 52, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 52, HEIGHT - self._block_size * 3, self._block_size
            ),
            Block(
                self._block_size * 53, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 53, HEIGHT - self._block_size * 3, self._block_size
            ),
            Block(
                self._block_size * 53, HEIGHT - self._block_size * 4, self._block_size
            ),
            Block(
                self._block_size * 54, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 54, HEIGHT - self._block_size * 3, self._block_size
            ),
            Block(
                self._block_size * 54, HEIGHT - self._block_size * 4, self._block_size
            ),
            Block(
                self._block_size * 54, HEIGHT - self._block_size * 5, self._block_size
            ),
            Block(
                self._block_size * 55, HEIGHT - self._block_size * 2, self._block_size
            ),
            Block(
                self._block_size * 55, HEIGHT - self._block_size * 3, self._block_size
            ),
            Block(
                self._block_size * 55, HEIGHT - self._block_size * 4, self._block_size
            ),
            Block(
                self._block_size * 55, HEIGHT - self._block_size * 5, self._block_size
            ),
        ]

        self.objects = [
            *floor,
            *platforms,
            *stairs,
            *self.spikes,
            self.flag,
            *self.green_enemies,
            *self.flying_enemies,
            *self.fires,
        ]

        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._steps += 1
        self._prev_x = self.player.rect.x

        self.flag.loop()
        for f in self.fires:
            f.loop()
        for fe in self.flying_enemies:
            fe.loop()
        for ge in self.green_enemies:
            ge.loop(FPS)
            if ge.alive:
                ge.movement(self.player)

        # Apply action & player physics loop
        apply_action(self.player, self.objects, action)

        self._x_offset = max(0, self.player.rect.x - 200)

        if self.player.rect.x > self._max_x:
            self._max_x = self.player.rect.x

        dx = self.player.rect.x - self._prev_x
        reward = dx * 0.1 - 0.05

        terminated = False
        truncated = False

        if self.player.hit or self.player.rect.y > HEIGHT:
            reward -= 20.0
            terminated = True

        if pygame.sprite.collide_mask(self.player, self.flag):
            reward += 100.0
            terminated = True

        if self._steps >= self.max_steps:
            truncated = True

        obs = self._get_obs()
        info = self._get_info()
        info["level_completed"] = (
            pygame.sprite.collide_mask(self.player, self.flag) is not None
        )

        return obs, float(reward), terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        p = self.player
        f = self.flag

        px_norm = p.rect.x / 6000.0
        py_norm = p.rect.y / 720.0
        vx_norm = p.x_vel / 10.0
        vy_norm = p.y_vel / 15.0

        is_grounded = 1.0 if (p.y_vel == 0 and p.fall_count == 0) else 0.0
        is_jumping = 1.0 if p.is_jumping else 0.0
        jump_count_norm = p.jump_count / 2.0
        can_double_jump = 1.0 if (p.jump_count == 1 and not is_grounded) else 0.0

        dist_flag_x = (f.x - p.rect.x) / 6000.0
        dist_flag_y = (f.y - p.rect.y) / 720.0

        ge1_rel_x = (
            ((self.green_enemy1.rect.x - p.rect.x) / 1000.0)
            if self.green_enemy1.alive
            else 0.0
        )
        ge1_rel_y = (
            ((self.green_enemy1.rect.y - p.rect.y) / 720.0)
            if self.green_enemy1.alive
            else 0.0
        )
        ge1_alive = 1.0 if self.green_enemy1.alive else 0.0

        ge2_rel_x = (
            ((self.green_enemy2.rect.x - p.rect.x) / 1000.0)
            if self.green_enemy2.alive
            else 0.0
        )
        ge2_rel_y = (
            ((self.green_enemy2.rect.y - p.rect.y) / 720.0)
            if self.green_enemy2.alive
            else 0.0
        )
        ge2_alive = 1.0 if self.green_enemy2.alive else 0.0

        fe1_rel_x = (self.flying_enemy1.rect.x - p.rect.x) / 1000.0
        fe1_rel_y = (self.flying_enemy1.rect.y - p.rect.y) / 720.0

        fe2_rel_x = (self.flying_enemy2.rect.x - p.rect.x) / 1000.0
        fe2_rel_y = (self.flying_enemy2.rect.y - p.rect.y) / 720.0

        fire1_rel_x = (self.fire1.rect.x - p.rect.x) / 1000.0
        fire1_rel_y = (self.fire1.rect.y - p.rect.y) / 720.0

        fire2_rel_x = (self.fire2.rect.x - p.rect.x) / 1000.0
        fire2_rel_y = (self.fire2.rect.y - p.rect.y) / 720.0

        fire3_rel_x = (self.fire3.rect.x - p.rect.x) / 1000.0
        fire3_rel_y = (self.fire3.rect.y - p.rect.y) / 720.0

        spike1_rel_x = (self.spikes[0].rect.x - p.rect.x) / 1000.0
        spike1_rel_y = (self.spikes[0].rect.y - p.rect.y) / 720.0

        # Exact 28 features
        obs_vector = np.array(
            [
                px_norm,
                py_norm,
                vx_norm,
                vy_norm,            # 4
                is_grounded,
                is_jumping,
                jump_count_norm,
                can_double_jump,    # 4 (Total 8 player features)
                dist_flag_x,
                dist_flag_y,        # 2
                ge1_rel_x,
                ge1_rel_y,
                ge1_alive,          # 3
                ge2_rel_x,
                ge2_rel_y,
                ge2_alive,          # 3
                fe1_rel_x,
                fe1_rel_y,          # 2
                fe2_rel_x,
                fe2_rel_y,          # 2
                fire1_rel_x,
                fire1_rel_y,        # 2
                fire2_rel_x,
                fire2_rel_y,        # 2
                fire3_rel_x,
                fire3_rel_y,        # 2
                spike1_rel_x,
                spike1_rel_y,       # 2
            ],
            dtype=np.float32,
        )

        return obs_vector

    def _get_info(self) -> Dict[str, Any]:
        return {
            "survival_steps": self._steps,
            "max_x": self._max_x,
            "physics": {
                "gravity": self.current_physics.gravity,
                "friction": self.current_physics.friction,
                "jump_vel": self.current_physics.jump_vel,
            },
        }

    def render(self):
        if self.render_mode == "human":
            self.screen.fill((135, 206, 235))  # Sky blue
            for obj in self.objects:
                obj.draw(self.screen, self._x_offset)
            self.player.draw(self.screen, self._x_offset)

    def close(self):
        pygame.quit()
