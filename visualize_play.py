import os
import sys
import argparse
import time
import pathlib
import numpy as np
import pygame
from typing import Optional

from custom_mario.mario_env import CustomMarioEnv

# Pygame Key mapping for manual human play mode
ACTION_MAP = {
    # (K_LEFT, K_RIGHT, K_SPACE / K_UP) -> Action integer
    (False, False, False): 0,  # Idle
    (True, False, False): 1,  # Left
    (False, True, False): 2,  # Right
    (False, False, True): 3,  # Jump
    (False, True, True): 4,  # Right + Jump
    (True, False, True): 5,  # Left + Jump
}


def play_human(env: CustomMarioEnv, fps: int = 30):
    """
    Allows the user to play Pygame Mario manually with arrow keys + space.
    """
    print("\n=== Manual Human Gameplay Mode ===")
    print("Controls: LEFT / RIGHT Arrow Keys to move, SPACE or UP Arrow to jump.")
    print("Press ESC or close window to quit.\n")

    clock = pygame.time.Clock()
    obs, info = env.reset()
    terminated = False
    truncated = False

    font = pygame.font.SysFont("Arial", 20, bold=True)

    while not (terminated or truncated):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.close()
                return
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    env.close()
                    return

        # Poll keys
        keys = pygame.key.get_pressed()
        left = keys[pygame.K_LEFT] or keys[pygame.K_a]
        right = keys[pygame.K_RIGHT] or keys[pygame.K_d]
        jump = keys[pygame.K_SPACE] or keys[pygame.K_UP] or keys[pygame.K_w]

        action = ACTION_MAP.get(
            (left, right, jump), 2 if right else (1 if left else (3 if jump else 0))
        )

        obs, reward, terminated, truncated, info = env.step(action)

        # Render scene first, then HUD, then flip display once per frame
        env.render()
        _render_hud(env.screen, font, info, action, mode_title="Human Play")
        pygame.display.update()

        clock.tick(fps)

    env.close()
    print(
        f"\nGame Over! Max X: {info.get('max_x', 0):.1f} | Survival Steps: {info.get('survival_steps', 0)}"
    )


def play_ppo_lstm(env: CustomMarioEnv, model_path: str, fps: int = 30):
    """
    Runs trained RecurrentPPO (PPO-LSTM) model live in Pygame window.
    """
    from sb3_contrib import RecurrentPPO

    print(f"\n=== Playing PPO-LSTM Model ({model_path}) ===")
    if not os.path.exists(model_path):
        print(
            f"Error: Model path '{model_path}' not found! Train PPO-LSTM first using train_ppo_lstm.py"
        )
        return

    model = RecurrentPPO.load(model_path, env=env)
    clock = pygame.time.Clock()
    obs, info = env.reset()
    lstm_states = None
    episode_starts = np.ones((1,), dtype=bool)

    terminated = False
    truncated = False

    font = pygame.font.SysFont("Arial", 20, bold=True)

    while not (terminated or truncated):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.close()
                return
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                env.close()
                return

        action, lstm_states = model.predict(
            obs, state=lstm_states, episode_start=episode_starts, deterministic=True
        )
        episode_starts[0] = False

        obs, reward, terminated, truncated, info = env.step(int(action))
        env.render()

        _render_hud(env.screen, font, info, int(action), mode_title="PPO-LSTM Agent")
        pygame.display.update()

        clock.tick(fps)

    env.close()
    print(
        f"\nEpisode Complete! Level Completed: {info.get('level_completed', False)} | Max X: {info.get('max_x', 0):.1f} | Survival Steps: {info.get('survival_steps', 0)}"
    )


def play_dreamerv3(env: CustomMarioEnv, logdir: str, fps: int = 30):
    """
    Runs trained Dreamer-v3 JAX agent live in Pygame window.
    """
    dreamer_dir = pathlib.Path(__file__).parent / "dreamerv3"
    sys.path.insert(0, str(dreamer_dir))

    from dreamerv3 import elements
    from dreamerv3 import embodied
    from embodied.envs.from_gym import FromGym
    import ruamel.yaml as yaml

    print(f"\n=== Playing Dreamer-v3 Model ({logdir}) ===")
    ckpt_dir = pathlib.Path(logdir) / "ckpt"
    if not ckpt_dir.exists():
        print(
            f"Error: Checkpoint dir '{ckpt_dir}' not found! Train Dreamer-v3 first using train_dreamerv3.py"
        )
        return

    configs_path = dreamer_dir / "dreamerv3" / "configs.yaml"
    configs = yaml.YAML(typ="safe").load(configs_path.read_text())

    config = elements.Config(configs["defaults"])
    config = config.update(configs["size100m"])
    config = config.update(
        {
            "logdir": logdir,
            "task": "mario_custom",
            "jax.compute_dtype": "float32",
            "run.envs": 1,
            "batch_size": 16,
            "batch_length": 64,
        }
    )

    emb_env = FromGym(env, obs_key="vector")
    agent = embodied.jax.Agent(emb_env.obs_space, emb_env.act_space, config)
    ckpt = elements.Checkpoint(ckpt_dir)
    ckpt.agent = agent
    ckpt.load()

    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Arial", 20, bold=True)

    driver_obs = emb_env.step({"action": 0, "reset": True})
    policy = lambda *args: agent.policy(*args, mode="eval")
    carry = agent.init_policy(1)

    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.close()
                return
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                env.close()
                return

        obs_batch = {
            k: np.stack([driver_obs[k]])
            for k in driver_obs.keys()
            if not k.startswith("log/")
        }
        carry, acts, outs = policy(carry, obs_batch)
        action = int(acts["action"][0])

        driver_obs = emb_env.step({"action": action, "reset": False})
        info = emb_env.info or {}
        env.render()

        _render_hud(env.screen, font, info, action, mode_title="Dreamer-v3 Agent")
        pygame.display.update()

        clock.tick(fps)
        if driver_obs["is_last"] or driver_obs["is_terminal"]:
            break

    env.close()
    print(
        f"\nEpisode Complete! Level Completed: {info.get('level_completed', False)} | Max X: {info.get('max_x', 0):.1f} | Survival Steps: {info.get('survival_steps', 0)}"
    )


def _render_hud(screen, font, info, action, mode_title="Agent"):
    """
    Renders Heads-Up Display overlay on Pygame screen.
    """
    action_names = ["Idle", "Left", "Right", "Jump", "Right+Jump", "Left+Jump"]
    act_str = action_names[action] if 0 <= action < len(action_names) else str(action)

    g = info.get("physics", {}).get("gravity", 0.0)
    f = info.get("physics", {}).get("friction", 0.0)
    max_x = info.get("max_x", 0.0)
    steps = info.get("survival_steps", 0)

    # Black semi-transparent banner background
    banner = pygame.Surface((750, 45))
    banner.set_alpha(200)
    banner.fill((0, 0, 0))
    screen.blit(banner, (10, 10))

    text1 = font.render(
        f"[{mode_title}] Action: {act_str:10s} | Max X: {max_x:6.1f} | Steps: {steps:4d}",
        True,
        (255, 255, 255),
    )
    text2 = font.render(
        f"Hidden Physics: Gravity (g) = {g:.3f} | Friction (µ) = {f:.3f}",
        True,
        (255, 255, 0),
    )

    screen.blit(text1, (20, 14))
    screen.blit(text2, (20, 32))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Live Pygame Gameplay Viewer for Mario Research Models"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["dreamerv3", "ppo_lstm", "human"],
        default="dreamerv3",
        help="Model type to visualize (dreamerv3, ppo_lstm, human)",
    )
    parser.add_argument(
        "--ppo_path",
        type=str,
        default="./models/ppo_lstm_mario.zip",
        help="Path to PPO-LSTM model file",
    )
    parser.add_argument(
        "--logdir",
        type=str,
        default="./logs/dreamerv3",
        help="Logdir of Dreamer-v3 model",
    )
    parser.add_argument(
        "--physics",
        type=str,
        choices=[
            "default",
            "in_distribution",
            "moon_ice",
            "jupiter_mud",
            "low_gravity_slippery",
            "high_gravity_slippery",
        ],
        default="default",
        help="Physics environment mode or preset",
    )
    parser.add_argument(
        "--fps", type=int, default=30, help="Target render FPS (default: 30)"
    )
    args = parser.parse_args()

    # Create visual env with render_mode="human"
    if args.physics in ["default", "in_distribution"]:
        env = CustomMarioEnv(render_mode="human", physics_mode=args.physics)
    else:
        env = CustomMarioEnv(
            render_mode="human", physics_mode="ood", ood_preset=args.physics
        )

    if args.model == "human":
        play_human(env, fps=args.fps)
    elif args.model == "ppo_lstm":
        play_ppo_lstm(env, model_path=args.ppo_path, fps=args.fps)
    elif args.model == "dreamerv3":
        play_dreamerv3(env, logdir=args.logdir, fps=args.fps)
