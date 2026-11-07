"""Run an RDP-repository Diffusion Policy checkpoint in OpenViTac."""

from __future__ import annotations

import gc
import sys
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import dill
import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from .._base_policy import BasePolicy


REPO_ROOT = Path(__file__).resolve().parents[3]
RDP_ROOT = REPO_ROOT / "reactive_diffusion_policy"
if str(RDP_ROOT) not in sys.path:
    sys.path.insert(0, str(RDP_ROOT))

from reactive_diffusion_policy.scripts.openvitac_gelsight_pca import (  # noqa: E402
    OnlineGelSightPcaEncoder,
)


SIM_FREQUENCY_HZ = 120
SUPPORTED_OBS_KEYS = {
    "head_img",
    "wrist_img",
    "robot_state",
    "left_tactile_emb",
    "right_tactile_emb",
}


class Policy(BasePolicy):
    """Checkpoint-backed DP/RDP policy with absolute-qpos actions."""

    def __init__(self, deploy_config: dict):
        super().__init__(deploy_config)
        cfg = dict(deploy_config.get("rdp_dp", deploy_config))

        self.control_freq = int(cfg.get("control_freq", 60))
        if self.control_freq <= 0 or SIM_FREQUENCY_HZ % self.control_freq != 0:
            raise ValueError(
                "control_freq must be a positive integer divisor of 120 Hz; "
                f"got {self.control_freq}"
            )
        self.action_repeat = SIM_FREQUENCY_HZ // self.control_freq
        self.exec_action_steps = int(cfg.get("exec_action_steps", 8))
        if self.exec_action_steps <= 0:
            raise ValueError("exec_action_steps must be positive")

        self.device = torch.device(str(cfg.get("device", "cuda:0")))
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested {self.device}, but CUDA is unavailable")

        checkpoint = Path(str(cfg["checkpoint"])).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = REPO_ROOT / checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        self.checkpoint = checkpoint

        pca_dir = Path(
            str(
                cfg.get(
                    "pca_dir",
                    RDP_ROOT / "data" / "PCA_Transform_GelSight",
                )
            )
        ).expanduser()
        if not pca_dir.is_absolute():
            pca_dir = REPO_ROOT / pca_dir
        self.pca_dir = pca_dir
        self.tracker_backend = str(cfg.get("tracker_backend", "binary"))
        self.max_match_distance = cfg.get("max_match_distance")

        self.model, checkpoint_cfg, using_ema = self._load_checkpoint(checkpoint)
        self.model.eval().to(self.device)
        # VAE is not an nn.Module, so the outer checkpoint load does not
        # propagate the policy normalizer into the AT decoder.  Sync it after
        # moving the policy to the rollout device so temporal tactile features
        # and their normalization parameters are colocated.
        if hasattr(self.model, "at"):
            self.model.at.set_normalizer(self.model.normalizer)
        inference_steps = cfg.get("num_inference_steps")
        if inference_steps is not None:
            self.model.num_inference_steps = int(inference_steps)

        self.shape_meta = OmegaConf.to_container(
            checkpoint_cfg.shape_meta,
            resolve=True,
        )
        obs_keys = set(self.shape_meta["obs"])
        unsupported = obs_keys - SUPPORTED_OBS_KEYS
        if unsupported:
            raise ValueError(f"Unsupported checkpoint observation keys: {sorted(unsupported)}")
        missing = SUPPORTED_OBS_KEYS - obs_keys
        if missing:
            raise ValueError(f"Checkpoint is missing required observation keys: {sorted(missing)}")
        action_shape = tuple(self.shape_meta["action"]["shape"])
        if action_shape != (8,):
            raise ValueError(f"Expected an 8D absolute-qpos action, got {action_shape}")

        self.n_obs_steps = int(checkpoint_cfg.n_obs_steps)
        self.is_rdp = bool(
            hasattr(self.model, "predict_from_latent_action")
            and getattr(getattr(self.model, "at", None), "use_rnn_decoder", False)
        )
        ratio = OmegaConf.select(
            checkpoint_cfg,
            "dataset_obs_temporal_downsample_ratio",
        )
        if ratio is None:
            ratio = OmegaConf.select(
                checkpoint_cfg,
                "at.dataset_obs_temporal_downsample_ratio",
                default=1,
            )
        self.obs_downsample_ratio = int(ratio) if self.is_rdp else 1
        if self.obs_downsample_ratio <= 0:
            raise ValueError(
                "dataset_obs_temporal_downsample_ratio must be positive, got "
                f"{self.obs_downsample_ratio}"
            )
        self.dataset_obs_steps = self.n_obs_steps * self.obs_downsample_ratio

        extended_keys = set(self.shape_meta.get("extended_obs", {}))
        if self.is_rdp:
            if not extended_keys:
                raise ValueError("RDP checkpoint has no extended_obs in shape_meta")
            missing_extended = extended_keys - obs_keys
            if missing_extended:
                raise ValueError(
                    "RDP extended observations must also be regular observations; "
                    f"missing: {sorted(missing_extended)}"
                )
            max_action_steps = (
                int(self.model.original_horizon) - self.dataset_obs_steps + 1
            )
            if self.exec_action_steps > max_action_steps:
                raise ValueError(
                    f"exec_action_steps={self.exec_action_steps} exceeds the RDP "
                    f"decoder limit {max_action_steps}"
                )

        self._history: deque[dict[str, np.ndarray]] = deque(
            maxlen=self.dataset_obs_steps
        )
        self._last_observation_step: int | None = None
        self._last_tactile_step: int | None = None
        self._held_tactile: dict[str, np.ndarray] | None = None
        self._left_encoder: OnlineGelSightPcaEncoder | None = None
        self._right_encoder: OnlineGelSightPcaEncoder | None = None
        self._runtime_ready = False
        self.episode_done = False

        print(
            "RDP-DP checkpoint loaded: "
            f"{checkpoint}, ema={using_ema}, horizon={self.model.horizon}, "
            f"n_obs_steps={self.n_obs_steps}, predicted_actions={self.model.n_action_steps}, "
            f"execute={self.exec_action_steps}, control_freq={self.control_freq}Hz, "
            f"action_repeat={self.action_repeat}, mode={'RDP' if self.is_rdp else 'DP'}, "
            f"obs_downsample_ratio={self.obs_downsample_ratio}",
            flush=True,
        )

    @staticmethod
    def _load_checkpoint(checkpoint: Path):
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        with checkpoint.open("rb") as stream:
            payload = torch.load(
                stream,
                pickle_module=dill,
                map_location="cpu",
            )
        checkpoint_cfg = payload["cfg"]
        use_ema = bool(checkpoint_cfg.training.use_ema)
        state_key = "ema_model" if use_ema else "model"
        state_dicts = payload.get("state_dicts", {})
        if state_key not in state_dicts:
            raise RuntimeError(
                f"Checkpoint has no {state_key!r} weights; available state dicts: "
                f"{sorted(state_dicts)}"
            )

        # Instantiate only the inference policy. Importing the training workspace
        # also imports wandb/accelerate and can mix Isaac Sim's bundled botocore
        # with the environment version, although none of those packages are
        # needed for rollout.
        model = hydra.utils.instantiate(checkpoint_cfg.policy)
        model.load_state_dict(state_dicts[state_key])
        del payload
        gc.collect()
        return model, checkpoint_cfg, use_ema

    def reset(self):
        self._history.clear()
        self._last_observation_step = None
        self._last_tactile_step = None
        self._held_tactile = None
        # find_marker.Matching has no reset API, so use fresh encoders each episode.
        self._left_encoder = None
        self._right_encoder = None
        self._runtime_ready = False
        self.episode_done = False

    def eval(self, task, observation):
        self._ensure_runtime(task)
        self._append_observation(observation)

        if self.is_rdp:
            return self._eval_rdp(task)
        return self._eval_dp(task)

    def _eval_dp(self, task):
        actions = self._predict_dp_actions()

        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        executed = 0
        for action in actions[: self.exec_action_steps]:
            qpos = self._sanitize_action(action, task)
            next_observation, _, terminated, truncated, info = task.env_step(
                qpos,
                action_type="qpos",
                force=True,
                action_repeat=self.action_repeat,
            )
            executed += 1
            self._append_observation(next_observation)
            if terminated or truncated:
                break

        self.episode_done = bool(terminated or truncated)
        return {
            "rollout_done": self.episode_done,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "executed_actions": executed,
            "info": info,
        }

    def _eval_rdp(self, task):
        latent_action = self._predict_rdp_latent_action()
        chunk_frames = self._recent_frames(self.dataset_obs_steps)

        terminated = False
        truncated = False
        info: dict[str, Any] = {}
        executed = 0
        for _ in range(self.exec_action_steps):
            action = self._decode_rdp_action(latent_action, chunk_frames)
            qpos = self._sanitize_action(action, task)
            next_observation, _, terminated, truncated, info = task.env_step(
                qpos,
                action_type="qpos",
                force=True,
                action_repeat=self.action_repeat,
            )
            executed += 1
            encoded = self._append_observation(next_observation)
            # A repeated environment step still occupies one temporal position.
            chunk_frames.append(encoded if encoded is not None else chunk_frames[-1])
            if terminated or truncated:
                break

        self.episode_done = bool(terminated or truncated)
        return {
            "rollout_done": self.episode_done,
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "executed_actions": executed,
            "info": info,
        }

    def _ensure_runtime(self, task) -> None:
        if self._runtime_ready:
            return
        dt = float(task.cfg.sim.dt)
        decimation = int(task.cfg.decimation)
        sim_frequency = 1.0 / (dt * decimation)
        if not np.isclose(sim_frequency, SIM_FREQUENCY_HZ, rtol=0.0, atol=1e-6):
            raise ValueError(
                "control_freq assumes a 120 Hz OpenViTac environment, but "
                f"dt={dt} and decimation={decimation} give {sim_frequency:.6g} Hz"
            )

        tactile_interval = int(task.cfg.tactile_frequency or 1)
        tactile_frequency = SIM_FREQUENCY_HZ / tactile_interval
        tracker_fps = int(round(tactile_frequency))
        if not np.isclose(tactile_frequency, tracker_fps):
            raise ValueError(
                f"Binary GelSight tracker requires integer FPS, got {tactile_frequency}"
            )
        encoder_kwargs = {
            "pca_dir": self.pca_dir,
            "tracker_backend": self.tracker_backend,
            "tracker_fps": tracker_fps,
            "max_match_distance": self.max_match_distance,
        }
        self._left_encoder = OnlineGelSightPcaEncoder(**encoder_kwargs)
        self._right_encoder = OnlineGelSightPcaEncoder(**encoder_kwargs)
        visual_interval = int(task.cfg.visual_frequency or 1)
        visual_frequency = SIM_FREQUENCY_HZ / visual_interval
        if self.is_rdp:
            expected_visual_frequency = self.control_freq / self.obs_downsample_ratio
            if not np.isclose(tactile_frequency, self.control_freq):
                raise ValueError(
                    "RDP requires one new tactile observation per action: "
                    f"tactile={tactile_frequency:g}Hz, action={self.control_freq}Hz"
                )
            if not np.isclose(visual_frequency, expected_visual_frequency):
                raise ValueError(
                    "RDP visual frequency does not match its training ratio: "
                    f"visual={visual_frequency:g}Hz, expected="
                    f"{expected_visual_frequency:g}Hz"
                )
        print(
            "RDP-DP rollout frequencies: "
            f"simulation={SIM_FREQUENCY_HZ}Hz, action={self.control_freq}Hz, "
            f"tactile={SIM_FREQUENCY_HZ / tactile_interval:g}Hz, "
            f"visual={visual_frequency:g}Hz",
            flush=True,
        )
        self._runtime_ready = True

    def _append_observation(
        self,
        observation: dict,
    ) -> dict[str, np.ndarray] | None:
        step = int(observation.get("step", -1))
        if step >= 0 and step == self._last_observation_step:
            return None
        encoded = self._encode_observation(observation)
        self._history.append(encoded)
        self._last_observation_step = step if step >= 0 else None
        return encoded

    def _encode_observation(self, observation: dict) -> dict[str, np.ndarray]:
        obs_meta = self.shape_meta["obs"]
        result = {
            "head_img": self._encode_image(
                observation["observation"]["head"]["rgb"],
                tuple(obs_meta["head_img"]["shape"]),
            ),
            "wrist_img": self._encode_image(
                observation["observation"]["wrist"]["rgb"],
                tuple(obs_meta["wrist_img"]["shape"]),
            ),
        }

        joint = self._to_numpy(observation["embodiment"]["joint"]).reshape(-1)
        if joint.shape[0] < 8:
            raise ValueError(f"Expected at least 8 robot joints, got {joint.shape}")
        result["robot_state"] = np.asarray(joint[:8], dtype=np.float32)

        timing = observation.get("sensor_timing", {})
        tactile_step = int(timing.get("tactile_sim_step", observation.get("step", -1)))
        if (
            self._held_tactile is None
            or tactile_step < 0
            or tactile_step != self._last_tactile_step
        ):
            left_frame = self._rgb_uint8_hwc(
                observation["tactile"]["left_tactile"]["rgb_marker"]
            )
            right_frame = self._rgb_uint8_hwc(
                observation["tactile"]["right_tactile"]["rgb_marker"]
            )
            if self._held_tactile is None:
                left_embedding = self._left_encoder.reset(left_frame)
                right_embedding = self._right_encoder.reset(right_frame)
            else:
                left_embedding = self._left_encoder.encode(left_frame)
                right_embedding = self._right_encoder.encode(right_frame)
            self._held_tactile = {
                "left_tactile_emb": left_embedding.copy(),
                "right_tactile_emb": right_embedding.copy(),
            }
            self._last_tactile_step = tactile_step
        result.update({key: value.copy() for key, value in self._held_tactile.items()})

        for key, value in result.items():
            expected = tuple(obs_meta[key]["shape"])
            if value.shape != expected:
                raise ValueError(f"{key} has shape {value.shape}, expected {expected}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{key} contains NaN or Inf")
        return result

    def _recent_frames(self, count: int) -> list[dict[str, np.ndarray]]:
        if not self._history:
            raise RuntimeError("Cannot predict without an observation")
        frames = list(self._history)[-count:]
        return [frames[0]] * (count - len(frames)) + frames

    def _observation_batch(self) -> dict[str, torch.Tensor]:
        full_rate_frames = self._recent_frames(self.dataset_obs_steps)
        frames = full_rate_frames[
            self.obs_downsample_ratio - 1 :: self.obs_downsample_ratio
        ]
        if len(frames) != self.n_obs_steps:
            raise RuntimeError(
                f"Expected {self.n_obs_steps} observations, got {len(frames)}"
            )
        return {
            key: torch.from_numpy(
                np.stack([frame[key] for frame in frames], axis=0)
            ).unsqueeze(0).to(self.device)
            for key in self.shape_meta["obs"]
        }

    def _extended_observation_batch(
        self,
        frames: list[dict[str, np.ndarray]],
    ) -> dict[str, torch.Tensor]:
        return {
            key: torch.from_numpy(
                np.stack([frame[key] for frame in frames], axis=0)
            ).unsqueeze(0).to(self.device)
            for key in self.shape_meta["extended_obs"]
        }

    def _predict_dp_actions(self) -> np.ndarray:
        batch = self._observation_batch()
        with torch.no_grad():
            prediction = self.model.predict_action(batch)
        actions = prediction["action"][0].detach().cpu().numpy().astype(np.float32)
        self._validate_actions(actions, minimum_steps=self.exec_action_steps)
        return actions

    def _predict_rdp_latent_action(self) -> torch.Tensor:
        batch = self._observation_batch()
        with torch.no_grad():
            prediction = self.model.predict_action(
                batch,
                dataset_obs_temporal_downsample_ratio=self.obs_downsample_ratio,
                return_latent_action=True,
            )
        latent_action = prediction["action"][:, 0].detach()
        if latent_action.ndim != 2 or not torch.isfinite(latent_action).all():
            raise ValueError(
                f"RDP returned an invalid latent action with shape "
                f"{tuple(latent_action.shape)}"
            )
        return latent_action

    def _decode_rdp_action(
        self,
        latent_action: torch.Tensor,
        frames: list[dict[str, np.ndarray]],
    ) -> np.ndarray:
        extended_obs_last_step = len(frames)
        if extended_obs_last_step > int(self.model.original_horizon):
            raise ValueError(
                "RDP extended observation window exceeds model horizon: "
                f"{extended_obs_last_step} > {self.model.original_horizon}"
            )
        extended_batch = self._extended_observation_batch(frames)
        batch = {
            key: value.to(self.device)
            for key, value in extended_batch.items()
        }
        with torch.no_grad():
            prediction = self.model.predict_from_latent_action(
                latent_action,
                batch,
                extended_obs_last_step=extended_obs_last_step,
                dataset_obs_temporal_downsample_ratio=self.obs_downsample_ratio,
            )
        actions = prediction["action"][0].detach().cpu().numpy().astype(np.float32)
        self._validate_actions(actions, minimum_steps=1)
        # The decoder only receives observations through the current step, so
        # its last output is the action aligned with the newest tactile sample.
        return actions[-1]

    @staticmethod
    def _validate_actions(actions: np.ndarray, minimum_steps: int) -> None:
        if actions.ndim != 2 or actions.shape[1] != 8:
            raise ValueError(f"Policy returned invalid action shape {actions.shape}")
        if actions.shape[0] < minimum_steps:
            raise ValueError(
                f"Policy returned {actions.shape[0]} actions, fewer than "
                f"the required {minimum_steps}"
            )
        if not np.all(np.isfinite(actions)):
            raise ValueError("Policy returned NaN or Inf actions")

    @staticmethod
    def _sanitize_action(action: np.ndarray, task) -> torch.Tensor:
        qpos = np.asarray(action, dtype=np.float32).reshape(-1).copy()
        if qpos.shape != (8,) or not np.all(np.isfinite(qpos)):
            raise ValueError(f"Expected one finite 8D qpos action, got {qpos}")
        gripper_max = float(getattr(task._robot_manager, "gripper_max_qpos", 0.039))
        qpos[-1] = np.clip(qpos[-1], 0.0, gripper_max)
        return torch.as_tensor(qpos, dtype=torch.float32, device=task.device)

    @classmethod
    def _encode_image(cls, value, expected_shape: tuple[int, ...]) -> np.ndarray:
        if len(expected_shape) != 3 or expected_shape[0] != 3:
            raise ValueError(f"Expected CHW RGB shape, got {expected_shape}")
        image = cls._rgb_uint8_hwc(value)
        target_height, target_width = expected_shape[1:]
        if image.shape[:2] != (target_height, target_width):
            image = cv2.resize(
                image,
                (target_width, target_height),
                interpolation=cv2.INTER_AREA,
            )
        return np.ascontiguousarray(
            np.transpose(image, (2, 0, 1)),
            dtype=np.float32,
        ) / 255.0

    @staticmethod
    def _rgb_uint8_hwc(value) -> np.ndarray:
        array = Policy._to_numpy(value)
        if array.ndim != 3:
            raise ValueError(f"Expected a three-dimensional color image, got {array.shape}")
        if array.shape[0] in (3, 4) and array.shape[-1] not in (3, 4):
            array = np.transpose(array, (1, 2, 0))
        if array.shape[-1] == 4:
            array = array[..., :3]
        if array.shape[-1] != 3:
            raise ValueError(f"Expected three RGB channels, got {array.shape}")
        if np.issubdtype(array.dtype, np.floating) and array.size:
            if float(np.nanmax(array)) <= 1.5:
                array = array * 255.0
        return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))

    @staticmethod
    def _to_numpy(value) -> np.ndarray:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)
