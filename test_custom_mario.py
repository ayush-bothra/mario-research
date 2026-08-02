import time
import numpy as np
from stable_baselines3.common.env_checker import check_env
from custom_mario import CustomMarioEnv, PhysicsConfig

def test_gym_compliance():
    print("Testing Gymnasium environment compliance...")
    env = CustomMarioEnv()
    check_env(env)
    print("✓ Gymnasium check_env passed successfully!")

def test_physics_randomization():
    print("\nTesting physics parameter randomization...")
    env = CustomMarioEnv(physics_mode="in_distribution")
    obs, info1 = env.reset(seed=42)
    g1 = info1["physics"]["gravity"]
    
    obs, info2 = env.reset(seed=100)
    g2 = info2["physics"]["gravity"]

    print(f"Episode 1 gravity: {g1:.4f}")
    print(f"Episode 2 gravity: {g2:.4f}")
    assert g1 != g2, "Physics parameters should change across episodes!"
    print("✓ Physics parameter randomization verified!")

def test_ood_presets():
    print("\nTesting Out-Of-Distribution (OOD) presets...")
    for preset in ["moon_ice", "jupiter_mud", "low_gravity_slippery", "high_gravity_slippery"]:
        env = CustomMarioEnv(physics_mode="ood", ood_preset=preset)
        obs, info = env.reset()
        p = info["physics"]
        print(f"Preset '{preset}': gravity={p['gravity']:.3f}, friction={p['friction']:.3f}")
    print("✓ OOD presets loaded successfully!")

def test_headless_throughput():
    print("\nBenchmarking headless step throughput...")
    env = CustomMarioEnv()
    obs, info = env.reset()
    start_time = time.time()
    steps = 2000
    for _ in range(steps):
        action = env.action_space.sample()
        obs, reward, term, trunc, info = env.step(action)
        if term or trunc:
            obs, info = env.reset()
    elapsed = time.time() - start_time
    fps = steps / elapsed
    print(f"Executed {steps} steps in {elapsed:.2f}s ({fps:.1f} FPS)")
    assert fps > 300, "Headless throughput should be fast (>300 FPS)"
    print("✓ Headless throughput benchmark passed!")

if __name__ == "__main__":
    test_gym_compliance()
    test_physics_randomization()
    test_ood_presets()
    test_headless_throughput()
    print("\nALL CUSTOM MARIO TESTS PASSED SUCCESSFULLY!")
