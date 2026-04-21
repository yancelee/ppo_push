import argparse
import os
import sys
from typing import Dict, List, Optional

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import panda_mujoco_gym  # noqa: F401

ENV_ID = "FrankaPushSparse-v0"
DEFAULT_MAX_EPISODE_STEPS = 100
DEFAULT_MODEL_PATH = "/home/model/PPO_push_with_gif.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO push model.")
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to the trained model. Defaults to /home/model/PPO_push_with_gif.zip.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=10,
        help="Number of evaluation episodes.",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=DEFAULT_MAX_EPISODE_STEPS,
        help="Maximum number of steps per episode.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device passed to stable-baselines3 load().",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic actions during evaluation.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Render the environment with render_mode='human'.",
    )
    parser.add_argument(
        "--gif-path",
        type=str,
        default=None,
        help="If set, save the first evaluation episode as a GIF.",
    )
    parser.add_argument(
        "--gif-fps",
        type=int,
        default=40,
        help="FPS used when saving the GIF.",
    )
    return parser.parse_args()


def resolve_model_path(model_path: Optional[str]) -> str:
    candidate = model_path if model_path else DEFAULT_MODEL_PATH
    candidate = os.path.abspath(candidate)

    if not os.path.exists(candidate):
        raise FileNotFoundError(
            f"Model file does not exist: {candidate}\n"
            f"Expected default model at: {DEFAULT_MODEL_PATH}"
        )
    return candidate


def build_env(max_episode_steps: int, render: bool, gif_path: Optional[str]) -> gym.Env:
    render_mode = None
    if gif_path is not None:
        render_mode = "rgb_array"
    elif render:
        render_mode = "human"

    return gym.make(
        ENV_ID,
        render_mode=render_mode,
        max_episode_steps=max_episode_steps,
    )


def maybe_append_frame(env: gym.Env, frames: List[np.ndarray]) -> None:
    frame = env.render()
    if frame is not None:
        frames.append(frame)


def save_gif(gif_path: str, frames: List[np.ndarray], fps: int) -> None:
    if not frames:
        return

    gif_dir = os.path.dirname(os.path.abspath(gif_path))
    if gif_dir:
        os.makedirs(gif_dir, exist_ok=True)
    imageio.mimsave(gif_path, frames, duration=1 / fps)


def evaluate_model(args: argparse.Namespace) -> Dict[str, float]:
    model_path = resolve_model_path(args.model_path)
    deterministic = not args.stochastic

    env = build_env(
        max_episode_steps=args.max_episode_steps,
        render=args.render,
        gif_path=args.gif_path,
    )
    model = PPO.load(model_path, device=args.device)

    episode_rewards: List[float] = []
    episode_lengths: List[int] = []
    episode_successes: List[float] = []
    gif_frames: List[np.ndarray] = []

    try:
        for episode_idx in range(args.episodes):
            obs, _ = env.reset()
            episode_reward = 0.0
            episode_length = 0
            final_success = 0.0

            if args.gif_path is not None and episode_idx == 0:
                maybe_append_frame(env, gif_frames)

            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                obs, reward, terminated, truncated, info = env.step(action)

                episode_reward += float(reward)
                episode_length += 1
                final_success = float(info.get("is_success", 0.0))

                if args.gif_path is not None and episode_idx == 0:
                    maybe_append_frame(env, gif_frames)

                done = bool(terminated or truncated)

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            episode_successes.append(final_success)

            print(
                f"Episode {episode_idx + 1}/{args.episodes}: "
                f"reward={episode_reward:.2f}, "
                f"length={episode_length}, "
                f"success={int(final_success)}"
            )
    finally:
        env.close()

    if args.gif_path is not None:
        save_gif(args.gif_path, gif_frames, args.gif_fps)
        print(f"Saved GIF to: {os.path.abspath(args.gif_path)}")

    metrics = {
        "mean_reward": float(np.mean(episode_rewards)),
        "std_reward": float(np.std(episode_rewards)),
        "mean_length": float(np.mean(episode_lengths)),
        "success_rate": float(np.mean(episode_successes)),
    }

    print("\nEvaluation summary")
    print(f"Model path   : {model_path}")
    print(f"Environment  : {ENV_ID}")
    print(f"Episodes     : {args.episodes}")
    print(f"Deterministic: {deterministic}")
    print(f"Mean reward  : {metrics['mean_reward']:.2f}")
    print(f"Std reward   : {metrics['std_reward']:.2f}")
    print(f"Mean length  : {metrics['mean_length']:.2f}")
    print(f"Success rate : {metrics['success_rate']:.2%}")

    return metrics


if __name__ == "__main__":
    evaluate_model(parse_args())