import os
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.50"

import argparse
import json
import pathlib
import numpy as np
import pandas as pd
from typing import Dict, List, Any
from sb3_contrib import RecurrentPPO

from custom_mario import CustomMarioEnv

OOD_PRESETS = [
    "default",
    "moon_ice",
    "jupiter_mud",
    "low_gravity_slippery",
    "high_gravity_slippery"
]

def evaluate_ppo_lstm(
    model_path: str,
    num_episodes: int = 10,
    seed: int = 100
) -> Dict[str, Dict[str, float]]:
    print(f"\n=== Evaluating PPO-LSTM across Zero-Shot OOD Physics ===")
    env_dummy = CustomMarioEnv()
    model = RecurrentPPO.load(model_path, env=env_dummy)

    results = {}

    for preset in OOD_PRESETS:
        if preset == "default":
            env = CustomMarioEnv(physics_mode="default", seed=seed)
        else:
            env = CustomMarioEnv(physics_mode="ood", ood_preset=preset, seed=seed)

        completions = []
        max_distances = []
        survival_steps_list = []

        for ep in range(num_episodes):
            obs, info = env.reset(seed=seed + ep)
            lstm_states = None
            episode_starts = np.ones((1,), dtype=bool)
            terminated = False
            truncated = False

            while not (terminated or truncated):
                action, lstm_states = model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=True
                )
                episode_starts[0] = False
                obs, reward, terminated, truncated, info = env.step(int(action))

            completions.append(1.0 if info.get("level_completed", False) else 0.0)
            max_distances.append(info.get("max_x", 0.0))
            survival_steps_list.append(info.get("survival_steps", 0))

        env.close()

        results[preset] = {
            "completion_rate_pct": float(np.mean(completions) * 100.0),
            "mean_max_x_distance": float(np.mean(max_distances)),
            "mean_survival_steps": float(np.mean(survival_steps_list)),
        }
        print(f"[{preset:20s}] Completion: {results[preset]['completion_rate_pct']:5.1f}% | Max X: {results[preset]['mean_max_x_distance']:7.1f} | Survival Steps: {results[preset]['mean_survival_steps']:6.1f}")

    return results


def evaluate_dreamerv3(
    logdir: str,
    num_episodes: int = 10,
    seed: int = 100
) -> Dict[str, Dict[str, float]]:
    import sys
    import ruamel.yaml as yaml

    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.50"

    dreamer_dir = pathlib.Path(__file__).parent / "dreamerv3"
    sys.path.insert(0, str(dreamer_dir))

    import elements
    import embodied
    from embodied.envs.from_gym import FromGym

    print(f"\n=== Evaluating Dreamer-v3 (JAX) across Zero-Shot OOD Physics ===")
    ckpt_dir = pathlib.Path(logdir) / "ckpt"
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint dir '{ckpt_dir}' not found!")

    configs_path = dreamer_dir / "dreamerv3" / "configs.yaml"
    configs = yaml.YAML(typ="safe").load(configs_path.read_text())

    config = elements.Config(configs["defaults"])
    config = config.update(configs["size1m"])
    config = config.update({
        "logdir": logdir,
        "task": "mario_custom",
        "jax.compute_dtype": "float32",
        "run.envs": 1,
        "batch_size": 16,
        "batch_length": 64,
    })

    dummy_raw_env = CustomMarioEnv()
    emb_dummy_env = FromGym(dummy_raw_env, obs_key="vector")
    obs_space = {k: v for k, v in emb_dummy_env.obs_space.items() if not k.startswith("log/")}
    act_space = {k: v for k, v in emb_dummy_env.act_space.items() if k != "reset"}
    
    from dreamerv3.agent import Agent
    agent = Agent(obs_space, act_space, elements.Config(
        **config.agent,
        logdir=config.logdir,
        seed=config.seed,
        jax=config.jax,
        batch_size=config.batch_size,
        batch_length=config.batch_length,
        replay_context=config.replay_context,
        report_length=config.report_length,
        replica=config.replica,
        replicas=config.replicas,
    ))
    ckpt = elements.Checkpoint(ckpt_dir)
    ckpt.agent = agent
    ckpt.load()
    dummy_raw_env.close()

    policy = lambda *args: agent.policy(*args, mode="eval")

    results = {}

    for preset in OOD_PRESETS:
        if preset == "default":
            raw_env = CustomMarioEnv(physics_mode="default", seed=seed)
        else:
            raw_env = CustomMarioEnv(physics_mode="ood", ood_preset=preset, seed=seed)

        completions = []
        max_distances = []
        survival_steps_list = []

        for ep in range(num_episodes):
            raw_env.reset(seed=seed + ep)
            env = FromGym(raw_env, obs_key="vector")
            driver_obs = env.step({"action": 0, "reset": True})
            carry = agent.init_policy(1)

            while True:
                obs_batch = {k: np.stack([driver_obs[k]]) for k in driver_obs.keys() if not k.startswith("log/")}
                carry, acts, outs = policy(carry, obs_batch)
                action = int(acts["action"][0])
                driver_obs = env.step({"action": action, "reset": False})
                if driver_obs["is_last"] or driver_obs["is_terminal"]:
                    break

            info = env.info or {}
            completions.append(1.0 if info.get("level_completed", False) else 0.0)
            max_distances.append(info.get("max_x", 0.0))
            survival_steps_list.append(info.get("survival_steps", 0))

        raw_env.close()

        results[preset] = {
            "completion_rate_pct": float(np.mean(completions) * 100.0),
            "mean_max_x_distance": float(np.mean(max_distances)),
            "mean_survival_steps": float(np.mean(survival_steps_list)),
        }
        print(f"[{preset:20s}] Completion: {results[preset]['completion_rate_pct']:5.1f}% | Max X: {results[preset]['mean_max_x_distance']:7.1f} | Survival Steps: {results[preset]['mean_survival_steps']:6.1f}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate agents across Zero-Shot OOD physics matrix")
    parser.add_argument("--algo", type=str, choices=["ppo_lstm", "dreamerv3"], default="dreamerv3", help="Algorithm type (dreamerv3 or ppo_lstm)")
    parser.add_argument("--ppo_model", type=str, default="./models/ppo_lstm_mario.zip", help="Path to PPO-LSTM model")
    parser.add_argument("--dreamerv3_logdir", type=str, default="./logs/dreamerv3", help="Path to Dreamer-v3 logdir")
    parser.add_argument("--episodes", type=int, default=10, help="Episodes per OOD preset")
    parser.add_argument("--output_json", type=str, default="./logs/ood_eval_results.json", help="Path to save output JSON")
    args = parser.parse_args()

    if args.algo == "ppo_lstm":
        if os.path.exists(args.ppo_model):
            results = evaluate_ppo_lstm(args.ppo_model, num_episodes=args.episodes)
        else:
            print(f"Model path {args.ppo_model} not found. Please train model first.")
            sys.exit(1)
    elif args.algo == "dreamerv3":
        if os.path.exists(os.path.join(args.dreamerv3_logdir, "ckpt")):
            results = evaluate_dreamerv3(args.dreamerv3_logdir, num_episodes=args.episodes)
        else:
            print(f"Dreamer-v3 checkpoint directory {args.dreamerv3_logdir}/ckpt not found. Please train model first.")
            sys.exit(1)

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ OOD Evaluation results saved to: {args.output_json}")

