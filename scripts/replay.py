import sys

sys.path.append(".")
sys.path.append('../')

import os
import time
import json
import yaml
import torch
import argparse
import traceback
import numpy as np
from pathlib import Path
from typing import Literal

from isaaclab.app import AppLauncher
# add argparse arguments
parser = argparse.ArgumentParser(
    description="Replay Data"
)
parser.add_argument(
    "task_name",
    type=str,
    help="Task name",
)
parser.add_argument(
    "task_config",
    type=str,
    help="Task name",
)
parser.add_argument(
    "--gpu",
    type=str,
    default=None,
)
parser.add_argument(
    "--data-root",
    type=Path,
    default=None,
    help="Dataset root. Supports OpenViTac HDF5 directories and LeRobot v2.1 datasets.",
)
parser.add_argument(
    "--episode-index",
    type=int,
    default=None,
    help="Replay one LeRobot episode index. By default all discovered episodes are replayed.",
)
parser.add_argument(
    "--max-episodes",
    type=int,
    default=None,
    help="Limit the number of replayed episodes after filtering.",
)
parser.add_argument(
    "--action-repeat",
    type=int,
    default=None,
    help=(
        "Number of 120 Hz simulation steps per dataset action. Defaults to 2. "
        "Cannot be combined with --control-freq."
    ),
)
parser.add_argument(
    "--sample-stride",
    "--target-offset",
    dest="sample_stride",
    type=int,
    default=None,
    help=(
        "Downsample stride on the source trajectory. A stride of 2 replays "
        "p0->p2->p4. --target-offset is retained as a legacy alias. "
        "Defaults to 1 and cannot be combined with --control-freq."
    ),
)
parser.add_argument(
    "--control-freq",
    "--control_freq",
    dest="control_freq",
    type=int,
    default=None,
    help=(
        "Replay action frequency in Hz. Derives both sample stride and the "
        "number of 120 Hz simulation steps per action."
    ),
)
parser.add_argument(
    "--source-freq",
    "--source_freq",
    dest="source_freq",
    type=int,
    default=60,
    help="Source trajectory frequency in Hz used with --control-freq (default: 60).",
)
AppLauncher.add_app_launcher_args(parser)

# parse the arguments
args_cli = parser.parse_args()
args_cli.enable_cameras = True
args_cli.livestream = 2
args_cli.num_envs = 1

if args_cli.control_freq is not None:
    if args_cli.action_repeat is not None or args_cli.sample_stride is not None:
        parser.error(
            "--control-freq cannot be combined with --action-repeat, "
            "--sample-stride, or --target-offset"
        )
    if args_cli.control_freq < 1 or args_cli.source_freq < 1:
        parser.error("--control-freq and --source-freq must be positive")
    if args_cli.source_freq % args_cli.control_freq != 0:
        parser.error("--source-freq must be an integer multiple of --control-freq")
    if 120 % args_cli.control_freq != 0:
        parser.error("120 Hz simulation frequency must be divisible by --control-freq")
    args_cli.sample_stride = args_cli.source_freq // args_cli.control_freq
    args_cli.action_repeat = 120 // args_cli.control_freq
else:
    args_cli.sample_stride = 1 if args_cli.sample_stride is None else args_cli.sample_stride
    args_cli.action_repeat = 2 if args_cli.action_repeat is None else args_cli.action_repeat

if args_cli.action_repeat < 1:
    parser.error("--action-repeat must be at least 1")
if args_cli.sample_stride < 1:
    parser.error("--sample-stride must be at least 1")
if args_cli.max_episodes is not None and args_cli.max_episodes < 1:
    parser.error("--max-episodes must be at least 1")

# Fail before launching Isaac Sim when the optional Parquet reader is missing.
if args_cli.data_root is not None:
    candidate_root = args_cli.data_root.expanduser()
    if (candidate_root / "meta" / "info.json").is_file():
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError:
            parser.error(
                "LeRobot replay requires pyarrow in the active Python environment "
                "(for example: python -m pip install pyarrow)."
            )

if args_cli.gpu is not None:
    os.environ['CUDA_VISIBLE_DEVICES'] = args_cli.gpu

# launch omniverse app, must done before importing anything from omni.isaac
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import importlib
from typing import TYPE_CHECKING
from envs.utils.data import HDF5Handler
if TYPE_CHECKING:
    from envs._base_task import BaseTask, BaseTaskCfg

log_path = Path('./log')
def log(msg):
    global log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)

    msg = f"[{time.strftime(r'%Y-%m-%d %H:%M:%S')}] {msg}"
    with open(log_path, 'a') as f:
        f.write(msg + '\n')
    print(msg)

def load_trajectory(data_path: Path):
    """Load the numeric trajectory needed for absolute-joint replay."""
    if data_path.suffix in ('.hdf5', '.h5'):
        traj_data = HDF5Handler().load_hdf5(data_path)
        joint = np.asarray(traj_data['embodiment']['joint'], dtype=np.float32)
        qpos = joint[:, :8]
        ee_position = np.asarray(traj_data['embodiment']['ee'], dtype=np.float32)[:, :3]
        return qpos, ee_position

    if data_path.suffix != '.parquet':
        raise ValueError(f"Unsupported replay data file: {data_path}")

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("LeRobot Parquet replay requires pyarrow") from exc

    table = pq.read_table(data_path)
    required = {
        'observation.joint_position',
        'observation.finger_position',
        'observation.eef_pose_quaternion',
    }
    missing = sorted(required.difference(table.schema.names))
    if missing:
        raise KeyError(f"{data_path}: missing required columns {missing}")

    joint = np.asarray(
        table['observation.joint_position'].to_pylist(), dtype=np.float32
    )
    finger = np.asarray(
        table['observation.finger_position'].to_pylist(), dtype=np.float32
    )
    ee_pose = np.asarray(
        table['observation.eef_pose_quaternion'].to_pylist(), dtype=np.float32
    )
    if joint.ndim != 2 or joint.shape[1] != 7:
        raise ValueError(f"{data_path}: expected joint_position [T,7], got {joint.shape}")
    if finger.ndim != 2 or finger.shape[1] < 1:
        raise ValueError(f"{data_path}: expected finger_position [T,>=1], got {finger.shape}")
    if ee_pose.ndim != 2 or ee_pose.shape[1] != 7:
        raise ValueError(f"{data_path}: expected eef_pose_quaternion [T,7], got {ee_pose.shape}")

    # qpos action semantics: seven arm joints in radians and one finger joint in metres.
    qpos = np.concatenate([joint, finger[:, :1]], axis=1)
    return qpos, ee_pose[:, :3]


def discover_lerobot_episodes(data_root: Path):
    """Return (source_seed, parquet_path) pairs from conversion metadata."""
    info_path = data_root / 'meta' / 'info.json'
    manifest_path = data_root / 'meta' / 'conversion_manifest.jsonl'
    if not info_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Expected LeRobot metadata at {info_path} and {manifest_path}"
        )

    with open(info_path, 'r', encoding='utf-8') as f:
        info = json.load(f)
    with open(manifest_path, 'r', encoding='utf-8') as f:
        manifest = [json.loads(line) for line in f if line.strip()]

    if args_cli.episode_index is not None:
        manifest = [
            item for item in manifest
            if int(item['episode_index']) == args_cli.episode_index
        ]
    manifest.sort(key=lambda item: int(item['episode_index']))
    if args_cli.max_episodes is not None:
        manifest = manifest[:args_cli.max_episodes]
    if not manifest:
        raise ValueError(
            f"No LeRobot episodes matched episode_index={args_cli.episode_index}"
        )

    chunks_size = int(info.get('chunks_size', 1000))
    data_template = info.get(
        'data_path',
        'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
    )
    episodes = []
    for item in manifest:
        episode_index = int(item['episode_index'])
        try:
            seed = int(item['source_episode_id'])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Episode {episode_index} has no integer source_episode_id/seed"
            ) from exc
        relative_path = data_template.format(
            episode_chunk=episode_index // chunks_size,
            episode_index=episode_index,
        )
        parquet_path = data_root / relative_path
        if not parquet_path.is_file():
            raise FileNotFoundError(parquet_path)
        episodes.append((seed, parquet_path))
    return episodes


def replay(task: 'BaseTask', seed, data_path:Path, action_repeat: int, sample_stride: int):
    eval_start = time.perf_counter()
    task.reset(seed=seed)

    succ = False
    qpos, ee_position = load_trajectory(data_path)
    if len(qpos) <= sample_stride:
        raise ValueError(
            f"{data_path}: trajectory length {len(qpos)} is not greater than "
            f"sample_stride={sample_stride}"
        )
    qpos_list = torch.as_tensor(qpos, dtype=torch.float32, device=task.device)
    ee_list = torch.as_tensor(ee_position, dtype=torch.float32, device=task.device)

    initial_observation = task._get_observations()
    initial_joint = initial_observation['embodiment']['joint'][:8]
    initial_error = torch.max(torch.abs(qpos_list[0] - initial_joint)).item()
    log(
        f"Seed {seed}: replay {data_path.name}, frames={len(qpos_list)}, "
        f"sample_stride={sample_stride}, action_repeat={action_repeat}, "
        f"initial_qpos_max_error={initial_error:.6f}"
    )

    traj_list = []
    action = None
    for obs_idx in range(0, qpos_list.shape[0] - sample_stride, sample_stride):
        target_idx = obs_idx + sample_stride
        action = qpos_list[target_idx]

        observation, _, terminated, truncated, info = task.env_step(
            action,
            action_type='qpos',
            force=True,
            action_repeat=action_repeat,
        )
        exec_succ = bool(info['exec_success'])
        eval_succ = bool(info['success'])
        arm_dis = torch.abs(action[:7] - observation['embodiment']['joint'][:7])
        gripper_dis = torch.abs(action[7] - observation['embodiment']['joint'][7:])
        ee_dis = torch.abs(ee_list[target_idx] - observation['embodiment']['ee'][:3])

        if torch.any(gripper_dis > 1e-3) or torch.any(ee_dis > 1e-3):
            log(f"[{obs_idx:3d}->{target_idx:3d}] arm_dis: {np.max(arm_dis.cpu().numpy())}, gripper_dis: {np.max(gripper_dis.cpu().numpy())}, ee_dis: {ee_dis.cpu().numpy()}, eval_succ: {eval_succ}, exec_succ: {exec_succ}")
        
        traj_list.append({
            'observation_index': obs_idx,
            'target_index': target_idx,
            'target_ee': ee_list[target_idx].cpu().tolist(),
            'target_action': action.cpu().tolist(),
            'target_delta_qpos': (action - qpos_list[obs_idx]).cpu().tolist(),
            'result_qpos': observation['embodiment']['joint'][:8].cpu().tolist(),
            'result_ee': observation['embodiment']['ee'][:3].cpu().tolist(),
        })

        if terminated or truncated or not exec_succ:
            break

    if action is not None and not task.eval_success:
        for _ in range(50):
            exec_succ, eval_succ = task.take_action(action, action_type='qpos', force=True)
            if eval_succ:
                break
 
    seed_root = task.save_root / 'replay_traj'
    seed_root.mkdir(parents=True, exist_ok=True)
    with open(seed_root / f'{seed}.json', 'w') as f:
        json.dump(traj_list, f, indent=4)

    if task.eval_success:
        succ = True

    eval_cost = time.perf_counter() - eval_start
    succ_status = 'success' if succ else 'failed'
    task.clean_cache(result=succ_status)
    return succ_status, eval_cost

def replay_seeds(task: 'BaseTask', data, action_repeat: int, sample_stride: int):
    test_num, succ_num = 0, 0
    for seed, data_path in data:
        test_num += 1
        result, eval_cost = replay(
            task, seed, data_path,
            action_repeat=action_repeat,
            sample_stride=sample_stride,
        )
        succ_num += 1 if result == 'success' else 0
        log(f"[{test_num:<3d}] Seed {seed} {result} after {eval_cost:.2f} s.\n"
        f"steps: {task.step_count:<5d}, actions: {task.take_action_cnt:<5d}.\n"
        f"Instruction: {task.instruction}\n"
        f"Total {succ_num}/{test_num}({succ_num/test_num*100:.2f}%) success.")
    return {
        'test_num': test_num,
        'succ_num': succ_num
    }


def get_config(file, default_root:Path, type:Literal['yaml', 'json']):
    if type == 'yaml':
        if file.endswith('.yml') or file.endswith('.yaml'):
            file = Path(file)
        else:
            file = default_root / f'{file}.yml'
        with open(file, 'r') as f:
            config = yaml.load(f.read(), Loader=yaml.FullLoader)
        return config, file
    else:
        if file.endswith('.json'):
            file = Path(file)
        else:
            file = default_root / f'{file}.json'
        with open(file, 'r') as f:
            config = json.load(f)
        return config, file

task_module, policy_module = None, None
def main():
    global args_cli, task_module, policy_module, log_path

    task_file_name = args_cli.task_name
    task_config_name = args_cli.task_config
    
    task_config, task_config_file = get_config(
        task_config_name, default_root=Path(__file__).parent.parent / 'task_config', type='yaml'
    )

    task_module = importlib.import_module(f"envs.{task_file_name}")

    curr_time = time.strftime(r'%Y-%m-%d_%H:%M:%S')

    env_cfg:BaseTaskCfg = task_module.TaskCfg()
    env_cfg.save_dir = Path('eval_result') / 'replay' / task_file_name / task_config_file.stem / curr_time
    env_cfg.decimation = task_config.get("decimation", env_cfg.decimation)
    env_cfg.obs_data_type = task_config.get("observations", {})
    env_cfg.save_frequency = task_config.get("save_frequency", env_cfg.save_frequency)
    env_cfg.video_frequency = task_config.get("video_frequency", env_cfg.video_frequency)
    env_cfg.render_frequency = task_config.get("render_frequency", env_cfg.render_frequency)
    for key in ("tactile_frequency", "visual_frequency"):
        if key in task_config:
            setattr(env_cfg, key, int(task_config[key]))
    env_cfg.tactile_sensor_type = task_config.get(
        "sensor_type", getattr(env_cfg, "tactile_sensor_type", "gsmini")
    )
    env_cfg.random_texture = task_config.get("random_texture", False)
    env_cfg.save_pre_move = task_config.get(
        "save_pre_move", getattr(env_cfg, "save_pre_move", False)
    )
    env_cfg.skip_pre_move = bool(
        task_config.get("skip_pre_move", getattr(env_cfg, "skip_pre_move", False))
    )
    default_eval_delay = 0 if env_cfg.skip_pre_move else getattr(env_cfg, "eval_start_delay_steps", 20)
    env_cfg.eval_start_delay_steps = int(
        task_config.get("eval_start_delay_steps", default_eval_delay)
    )
    env_cfg.tactile_video_key = task_config.get(
        "tactile_video_key", env_cfg.tactile_video_key
    )

    env_cfg.scene.num_envs = 1
    env_cfg.sim.device = args_cli.device if args_cli.device is not None \
        else env_cfg.sim.device

    init_start = time.perf_counter()
    task:BaseTask = task_module.Task(env_cfg, mode='eval')
    task_init_cost = time.perf_counter() - init_start
    
    log_path = task.save_root / f"log.log"
    log(f"Task Name: {task_file_name}")
    log(f"Task Config: {task_config_file.absolute()}") 
    log(f"Task init finish in {task_init_cost:.2f} seconds.")
    
    data_root = args_cli.data_root
    if data_root is not None:
        data_root = data_root.expanduser().resolve()
    else:
        data_root = Path(__file__).parent.parent / 'data' / task_file_name / task_config_file.stem

    if (data_root / 'meta' / 'info.json').is_file():
        print(f"Found LeRobot data in {data_root}, start replaying.")
        data = discover_lerobot_episodes(data_root)
    elif (data_root / 'hdf5').exists():
        print(f"Found hdf5 data in {data_root / 'hdf5'}, start replaying.")
        # self collect data
        data_root = data_root / 'hdf5'
        data = sorted([(int(p.stem), p) for p in data_root.glob('*.hdf5')], key=lambda x: x[0])
    else:
        print(f"Found downloaded data in {data_root}, start replaying.")
        # dataset
        metadata_file = data_root / 'metadata.json'
        with open(metadata_file, 'r') as f:
            metadata = json.load(f)
        data = []
        for k, v in metadata.items():
            if (data_root / f'{k}.hdf5').exists() and 'seed' in v:
                data.append((int(v['seed']), data_root / f'{k}.hdf5'))

        if args_cli.max_episodes is not None:
            data = data[:args_cli.max_episodes]

    if not data:
        raise RuntimeError(f"No replay episodes found in {data_root}")
 
    log(f"Start replaying {len(data)} seeds from {data_root}.")

    results = replay_seeds(
        task,
        data=data,
        action_repeat=args_cli.action_repeat,
        sample_stride=args_cli.sample_stride,
    )
    log(f"Final Result: {results['succ_num']}/{results['test_num']}({results['succ_num']/results['test_num']*100:.2f}%) success.")
    
    task.close()
    simulation_app.close()

if __name__ == "__main__":
    main()
