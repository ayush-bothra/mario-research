import sys
import os

# Prevent JAX from preallocating all GPU VRAM to avoid CUDA memory conflicts
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "0.50"

import argparse
import pathlib
from functools import partial as bind

# Add dreamerv3 repo directory to python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "dreamerv3")))

import elements
import embodied
import numpy as np
import ruamel.yaml as yaml

from custom_mario import CustomMarioEnv
from embodied.envs.from_gym import FromGym


def make_mario_env(config, index=0, physics_mode="in_distribution", ood_preset=None):
    env = CustomMarioEnv(physics_mode=physics_mode, ood_preset=ood_preset, seed=config.seed + index)
    return FromGym(env, obs_key="vector")


def make_stream(config, replay, mode):
    fn = bind(replay.sample, config.batch_size, mode)
    stream = embodied.streams.Stateless(fn)
    stream = embodied.streams.Consec(
        stream,
        length=config.batch_length if mode == "train" else config.report_length,
        consec=config.consec_train if mode == "train" else config.consec_report,
        prefix=config.replay_context,
        strict=(mode == "train"),
        contiguous=True
    )
    return stream


def train_dreamerv3(
    steps: int = 50_000,
    seed: int = 42,
    logdir: str = "./logs/dreamerv3",
    size: str = "size1m"  # 'size1m' or 'size12m'
):
    os.makedirs(logdir, exist_ok=True)
    dreamer_dir = pathlib.Path(__file__).parent / "dreamerv3"
    configs_path = dreamer_dir / "dreamerv3" / "configs.yaml"

    configs = yaml.YAML(typ="safe").load(configs_path.read_text())
    
    # Base config setup
    config = elements.Config(configs["defaults"])
    config = config.update(configs[size])
    
    # Configure for vector MLP input & single environment
    config = config.update({
        "logdir": logdir,
        "seed": seed,
        "task": "mario_custom",
        "jax.compute_dtype": "float32",
        "run.steps": float(steps),
        "run.envs": 1,
        "run.eval_envs": 0,
        "batch_size": 16,
        "batch_length": 64,
    })

    print(f"=== Starting Dreamer-v3 JAX Training ({steps} steps) ===")
    print(f"Log directory: {logdir}")

    # Build reference env for space inspection
    dummy_env = make_mario_env(config, 0)
    obs_space = {k: v for k, v in dummy_env.obs_space.items() if not k.startswith("log/")}
    act_space = {k: v for k, v in dummy_env.act_space.items() if k != "reset"}
    dummy_env.close()

    def make_agent():
        from dreamerv3.agent import Agent
        return Agent(obs_space, act_space, elements.Config(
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

    def make_replay():
        replay_dir = elements.Path(logdir) / "replay"
        return embodied.replay.Replay(
            length=config.batch_length + config.replay_context,
            capacity=int(config.replay.size),
            chunksize=config.replay.chunksize,
            directory=replay_dir
        )

    def make_logger():
        return elements.Logger(
            elements.Counter(),
            [
                elements.logger.TerminalOutput(),
                elements.logger.JSONLOutput(logdir, "metrics.jsonl"),
            ]
        )

    args = elements.Config(
        **config.run,
        replica=config.replica,
        replicas=config.replicas,
        logdir=config.logdir,
        batch_size=config.batch_size,
        batch_length=config.batch_length,
        report_length=config.report_length,
        consec_train=config.consec_train,
        consec_report=config.consec_report,
        replay_context=config.replay_context,
    )

    embodied.run.train(
        make_agent=make_agent,
        make_replay=make_replay,
        make_env=bind(make_mario_env, config),
        make_stream=bind(make_stream, config),
        make_logger=make_logger,
        args=args
    )
    print(f"\n✓ Dreamer-v3 Training Complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Dreamer-v3 JAX on CustomMarioEnv")
    parser.add_argument("--steps", type=int, default=5000, help="Total timesteps")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--logdir", type=str, default="./logs/dreamerv3", help="Log directory")
    args = parser.parse_args()

    train_dreamerv3(steps=args.steps, seed=args.seed, logdir=args.logdir)
