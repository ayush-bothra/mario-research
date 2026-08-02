import os
import argparse
import time
import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

from custom_mario import CustomMarioEnv

def train_ppo_lstm(
    total_timesteps: int = 100_000,
    seed: int = 42,
    log_dir: str = "./logs/ppo_lstm",
    save_path: str = "./models/ppo_lstm_mario",
    eval_freq: int = 5000
):
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print(f"=== Starting PPO-LSTM Baseline Training ({total_timesteps} steps) ===")
    print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")

    def make_env():
        return CustomMarioEnv(physics_mode="in_distribution", seed=seed)

    env = DummyVecEnv([make_env])
    eval_env = DummyVecEnv([lambda: CustomMarioEnv(physics_mode="in_distribution", seed=seed + 100)])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=os.path.join(log_dir, "best_model"),
        log_path=log_dir,
        eval_freq=eval_freq,
        deterministic=True,
        render=False
    )

    model = RecurrentPPO(
        "MlpLstmPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        policy_kwargs=dict(
            lstm_hidden_size=128,
            n_lstm_layers=1,
            net_arch=dict(pi=[128, 128], vf=[128, 128])
        ),
        verbose=1,
        seed=seed,
        tensorboard_log=log_dir
    )

    start_time = time.time()
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)
    training_time = time.time() - start_time

    model.save(save_path)
    print(f"\n✓ PPO-LSTM Training Complete in {training_time:.2f}s ({total_timesteps / training_time:.1f} FPS)")
    print(f"Model saved to: {save_path}.zip")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO-LSTM Baseline on CustomMarioEnv")
    parser.add_argument("--steps", type=int, default=10000, help="Total timesteps to train")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--log_dir", type=str, default="./logs/ppo_lstm", help="Log directory")
    parser.add_argument("--save_path", type=str, default="./models/ppo_lstm_mario", help="Save path")
    args = parser.parse_args()

    train_ppo_lstm(
        total_timesteps=args.steps,
        seed=args.seed,
        log_dir=args.log_dir,
        save_path=args.save_path
    )
