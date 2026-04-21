import os
import sys
import time
from collections import deque
from typing import Any, Deque, List, Optional

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import panda_mujoco_gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

ENV_ID = "FrankaPushSparse-v0"
TOTAL_TIMESTEPS = 1_800_000
MAX_EPISODE_STEPS = int(os.getenv("MAX_EPISODE_STEPS", "100"))
NUM_ENVS = int(os.getenv("SB3_NUM_ENVS", str(min(8, max(1, os.cpu_count() or 1)))))
PPO_N_STEPS = int(os.getenv("PPO_N_STEPS", "1024"))
PPO_BATCH_SIZE = int(os.getenv("PPO_BATCH_SIZE", "256"))
GIF_SAVE_FREQ = 10_000
GIF_ROLLOUT_STEPS = MAX_EPISODE_STEPS
GIF_FPS = 20
MODEL_DIR = "model"
GIF_DIR = "gifs"
# 新增TensorBoard日志目录定义
TENSORBOARD_DIR = "tb_logs"
MODEL_PATH = os.path.join(MODEL_DIR, "PPO_push_with_gif.zip")
TIME_PATH = "ppo_push_train_with_gif_time.txt"
DEVICE_REQUEST = os.getenv("SB3_DEVICE", "auto").strip().lower()


def resolve_training_device(device_request: str) -> str:
    if device_request == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device_request == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "SB3_DEVICE=cuda was requested, but CUDA is not available in the current PyTorch environment."
            )
        return "cuda"
    if device_request == "cpu":
        return "cpu"
    raise ValueError(
        f"Unsupported SB3_DEVICE={device_request!r}. Expected one of: auto, cuda, cpu."
    )


def configure_torch_for_training(device: str) -> None:
    if device != "cuda":
        return
    torch.backends.cudnn.benchmark = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


def format_device_message(device: str) -> str:
    if device != "cuda":
        return "PyTorch training device: CPU"

    current_device = torch.cuda.current_device()
    device_name = torch.cuda.get_device_name(current_device)
    return (
        f"PyTorch training device: CUDA:{current_device} ({device_name}), "
        f"torch={torch.__version__}, cuda={torch.version.cuda}"
    )


DEVICE = resolve_training_device(DEVICE_REQUEST)


class GifRecorderCallback(BaseCallback):
    def __init__(
        self,
        env_id: str,
        max_episode_steps: int,
        save_freq: int,
        save_dir: str,
        file_prefix: str,
        rollout_steps: int,
        fps: int,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        self.env_id = env_id
        self.max_episode_steps = max_episode_steps
        self.save_freq = save_freq
        self.save_dir = save_dir
        self.file_prefix = file_prefix
        self.rollout_steps = rollout_steps
        self.fps = fps
        self.eval_env: Optional[gym.Env] = None
        self.last_saved_step = 0

    def _init_callback(self) -> None:
        os.makedirs(self.save_dir, exist_ok=True)
        self.eval_env = gym.make(
            self.env_id,
            render_mode="rgb_array",
            max_episode_steps=self.max_episode_steps,
        )

    def _on_step(self) -> bool:
        target_step = (self.num_timesteps // self.save_freq) * self.save_freq
        if target_step > self.last_saved_step:
            self._save_gif(target_step)
            self.last_saved_step = target_step
        return True

    def _save_gif(self, step: int) -> None:
        if self.eval_env is None:
            return

        frames: List[Any] = []
        obs, _ = self.eval_env.reset()

        first_frame = self.eval_env.render()
        if first_frame is not None:
            frames.append(first_frame)

        for _ in range(self.rollout_steps):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = self.eval_env.step(action)

            frame = self.eval_env.render()
            if frame is not None:
                frames.append(frame)

            if terminated or truncated:
                break

        if not frames:
            return

        save_path = os.path.join(self.save_dir, f"{self.file_prefix}_{step:07d}.gif")
        imageio.mimsave(save_path, frames, duration=1 / self.fps)

        if self.verbose > 0:
            print(f"Saved GIF to {save_path}")

    def _on_training_end(self) -> None:
        if self.eval_env is not None:
            self.eval_env.close()


class SuccessRateLoggerCallback(BaseCallback):
    def __init__(self, window_size: int = 100, verbose: int = 0):
        super().__init__(verbose)
        self.success_buffer: Deque[float] = deque(maxlen=window_size)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            if not done:
                continue
            episode_info = info.get("episode", {})
            success = episode_info.get("is_success", info.get("is_success"))
            if success is not None:
                self.success_buffer.append(float(success))
        return True

    def _on_rollout_end(self) -> None:
        if self.success_buffer:
            self.logger.record("rollout/success_rate", float(np.mean(self.success_buffer)))


if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(GIF_DIR, exist_ok=True)
    configure_torch_for_training(DEVICE)

    vec_env_cls = SubprocVecEnv if NUM_ENVS > 1 else DummyVecEnv
    vec_env_kwargs = {"start_method": "fork"} if NUM_ENVS > 1 else {}
    env = make_vec_env(
        ENV_ID,
        n_envs=NUM_ENVS,
        env_kwargs={"max_episode_steps": MAX_EPISODE_STEPS},
        monitor_kwargs={"info_keywords": ("is_success",)},
        vec_env_cls=vec_env_cls,
        vec_env_kwargs=vec_env_kwargs,
    )
    callback = CallbackList(
        [
            GifRecorderCallback(
                env_id=ENV_ID,
                max_episode_steps=MAX_EPISODE_STEPS,
                save_freq=GIF_SAVE_FREQ,
                save_dir=GIF_DIR,
                file_prefix="Push_Sparse",
                rollout_steps=GIF_ROLLOUT_STEPS,
                fps=GIF_FPS,
                verbose=1,
            ),
            SuccessRateLoggerCallback(),
        ]
    )

    print(
        f"Training {ENV_ID} with device={DEVICE}, num_envs={NUM_ENVS}, "
        f"max_episode_steps={MAX_EPISODE_STEPS}"
    )
    print(format_device_message(DEVICE))
    model = PPO(
        "MultiInputPolicy",
        env,
        verbose=1,
        device=DEVICE,
        n_steps=PPO_N_STEPS,
        batch_size=PPO_BATCH_SIZE,
        tensorboard_log=TENSORBOARD_DIR,  # 新增TensorBoard日志目录配置
    )

    start_time = time.time()
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback)
    model.save(MODEL_PATH)
    end_time = time.time()

    with open(TIME_PATH, "w") as opener:
        opener.write(f"spend_time:{end_time - start_time}")

    env.close()