import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from sb3_contrib import RecurrentPPO

from custom_mario import CustomMarioEnv, PhysicsConfig

def extract_ppo_lstm_latents(
    model_path: str,
    num_episodes_per_preset: int = 5
):
    print("Extracting PPO-LSTM hidden vectors (h_t) across physics shifts...")
    env_dummy = CustomMarioEnv()
    model = RecurrentPPO.load(model_path, env=env_dummy)

    latents = []
    gravities = []
    frictions = []

    presets = ["default", "moon_ice", "jupiter_mud", "low_gravity_slippery", "high_gravity_slippery"]

    for preset in presets:
        if preset == "default":
            env = CustomMarioEnv(physics_mode="default")
        else:
            env = CustomMarioEnv(physics_mode="ood", ood_preset=preset)

        for ep in range(num_episodes_per_preset):
            obs, info = env.reset(seed=ep * 10)
            g = info["physics"]["gravity"]
            f = info["physics"]["friction"]

            lstm_states = None
            episode_starts = np.ones((1,), dtype=bool)
            terminated = False
            truncated = False

            while not (terminated or truncated):
                # Extract hidden state vector h_t
                if lstm_states is not None:
                    # lstm_states is (h, c) tuple of shape (n_layers, n_envs, hidden_dim)
                    h_t = lstm_states[0][0, 0, :].cpu().numpy() if hasattr(lstm_states[0], 'cpu') else lstm_states[0][0, 0, :]
                    latents.append(h_t)
                    gravities.append(g)
                    frictions.append(f)

                action, lstm_states = model.predict(
                    obs,
                    state=lstm_states,
                    episode_start=episode_starts,
                    deterministic=True
                )
                episode_starts[0] = False
                obs, reward, terminated, truncated, info = env.step(int(action))

        env.close()

    return np.array(latents), np.array(gravities), np.array(frictions)


def plot_tsne_clusters(
    latents: np.ndarray,
    gravities: np.ndarray,
    frictions: np.ndarray,
    title: str = "PPO-LSTM Latent Space (h_t) t-SNE",
    save_path: str = "./logs/tsne_ppo_lstm.png"
):
    if len(latents) == 0:
        print("No latent vectors collected to plot.")
        return

    print(f"Running t-SNE on {len(latents)} latent vectors...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, len(latents) - 1))
    embedded_2d = tsne.fit_transform(latents)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Color code by Gravity
    sc1 = ax1.scatter(embedded_2d[:, 0], embedded_2d[:, 1], c=gravities, cmap="viridis", alpha=0.7)
    ax1.set_title(f"{title} - Colored by Hidden Gravity")
    ax1.set_xlabel("t-SNE Dim 1")
    ax1.set_ylabel("t-SNE Dim 2")
    plt.colorbar(sc1, ax=ax1, label="Gravity (g)")

    # Color code by Friction
    sc2 = ax2.scatter(embedded_2d[:, 0], embedded_2d[:, 1], c=frictions, cmap="plasma", alpha=0.7)
    ax2.set_title(f"{title} - Colored by Hidden Friction")
    ax2.set_xlabel("t-SNE Dim 1")
    ax2.set_ylabel("t-SNE Dim 2")
    plt.colorbar(sc2, ax=ax2, label="Friction (µ)")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"✓ t-SNE plot saved to: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Latent Trajectories and Run t-SNE Visualizations")
    parser.add_argument("--ppo_model", type=str, default="./models/ppo_lstm_mario.zip", help="PPO-LSTM model path")
    parser.add_argument("--save_path", type=str, default="./logs/tsne_ppo_lstm.png", help="Output PNG path")
    args = parser.parse_args()

    if os.path.exists(args.ppo_model):
        latents, gravities, frictions = extract_ppo_lstm_latents(args.ppo_model)
        plot_tsne_clusters(latents, gravities, frictions, title="PPO-LSTM Policy Memory (h_t)", save_path=args.save_path)
    else:
        print(f"Model path {args.ppo_model} not found.")
