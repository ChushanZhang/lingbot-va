# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""
Run ONLY the video (world-model) branch of LingBot-VA from a single observation
frame, skipping the action diffusion loop entirely, with a configurable
classifier-free guidance scale.

Why this exists
---------------
We want to test whether the embodied-finetuned LingBot world model can *imagine*
a recovery from an off-distribution / failure state (e.g. a cup that has been
knocked over). The action branch is irrelevant for that question: video and
action share the same 30-layer backbone, so if the *video* branch cannot
imagine a recovery, the action branch certainly cannot plan one. Running
video-only also lets us crank the guidance scale down to expose whatever
diversity / base-model prior survives the finetune.

This mirrors the video portion of `VA_Server._infer` exactly (same conditioning:
the observation frame is pinned as the clean 0-th frame of each chunk, t=0),
but:
  * never runs the action loop, and
  * never calls `_compute_kv_cache` (pure image-to-video, like the i2va demo).

Note: from the 2nd chunk on the KV cache will only contain video tokens (no
action tokens), which is exactly the decoupled setting we care about.

Example:
    NGPU=1 python script/run_lingbot_video_only.py \
        --config-name robotwin \
        --model-path /path/to/lingbot-va-posttrain-robotwin \
        --image-dir example/robotwin \
        --prompt "pick up the fallen cup and place it upright" \
        --guidance-scale 1.5 \
        --num-chunks 12 \
        --out output/lingbot_video_only.mp4
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers.utils import export_to_video
from diffusers.video_processor import VideoProcessor

# Make `wan_va` importable and satisfy its internal `from configs import ...`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_WAN_VA_DIR = os.path.join(_REPO_ROOT, "wan_va")
sys.path.insert(0, _WAN_VA_DIR)

from configs import VA_CONFIGS  # noqa: E402
from distributed.util import init_distributed  # noqa: E402
from utils import data_seq_to_patch  # noqa: E402
from wan_va_server import VA_Server  # noqa: E402


class VideoOnlyServer(VA_Server):
    """VA_Server that exposes a video-only autoregressive rollout."""

    @torch.no_grad()
    def infer_video_only(self, obs, frame_st_id=0):
        """Replicates the video loop of `_infer`, with NO action loop."""
        frame_chunk_size = self.job_config.frame_chunk_size

        if frame_st_id == 0:
            self.init_latent = self._encode_obs(obs)

        latents = torch.randn(1, 48, frame_chunk_size,
                              self.latent_height, self.latent_width,
                              device=self.device, dtype=self.dtype)

        self.scheduler.set_timesteps(self.job_config.num_inference_steps)
        timesteps = F.pad(self.scheduler.timesteps, (0, 1), value=0)
        video_step = self.job_config.video_exec_step
        if video_step != -1:
            timesteps = timesteps[:video_step]

        for i, t in enumerate(timesteps):
            last_step = i == len(timesteps) - 1
            latent_cond = (self.init_latent[:, :, 0:1].to(self.dtype)
                           if frame_st_id == 0 else None)
            input_dict = self._prepare_latent_input(
                latents, None, t, t, latent_cond, None,
                frame_st_id=frame_st_id)

            video_noise_pred = self.transformer(
                self._repeat_input_for_cfg(input_dict['latent_res_lst']),
                update_cache=1 if last_step else 0,
                cache_name=self.cache_name,
                action_mode=False)

            if not last_step or video_step != -1:
                video_noise_pred = data_seq_to_patch(
                    self.job_config.patch_size, video_noise_pred,
                    frame_chunk_size, self.latent_height, self.latent_width,
                    batch_size=2 if self.use_cfg else 1)
                if self.job_config.guidance_scale > 1:
                    g = self.job_config.guidance_scale
                    video_noise_pred = (video_noise_pred[1:] + g *
                                        (video_noise_pred[:1] -
                                         video_noise_pred[1:]))
                else:
                    video_noise_pred = video_noise_pred[:1]
                latents = self.scheduler.step(video_noise_pred, t, latents,
                                              return_dict=False)

            if frame_st_id == 0:
                latents[:, :, 0:1] = latent_cond

        return latents

    @torch.no_grad()
    def rollout_video(self, init_obs, num_chunks):
        self.video_processor = VideoProcessor(vae_scale_factor=1)
        self._reset(self.job_config.prompt)
        pred_latent_lst = []
        for chunk_id in range(num_chunks):
            latents = self.infer_video_only(
                init_obs,
                frame_st_id=chunk_id * self.job_config.frame_chunk_size)
            pred_latent_lst.append(latents)
        pred_latent = torch.cat(pred_latent_lst, dim=2)

        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()
        if self.streaming_vae_half:
            self.streaming_vae_half.clear_cache()
        del self.transformer
        torch.cuda.empty_cache()
        if self.enable_offload:
            self.vae = self.vae.to(self.device).to(self.dtype)
        return self.decode_one_video(pred_latent, 'np')[0]


def load_obs(image_dir, cam_keys):
    imf = {k: np.array(Image.open(os.path.join(image_dir, f"{k}.png")).convert("RGB"))
           for k in cam_keys}
    return {'obs': [imf]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-name", default="robotwin",
                        help="Key into VA_CONFIGS (e.g. robotwin, libero, demo).")
    parser.add_argument("--model-path", default=None,
                        help="Override wan22_pretrained_model_name_or_path "
                        "(the finetuned checkpoint folder).")
    parser.add_argument("--image-dir", default="example/robotwin",
                        help="Folder with the <cam_key>.png observation frames.")
    parser.add_argument("--prompt", default="pick up the fallen object")
    parser.add_argument("--guidance-scale", type=float, default=None,
                        help="Override video CFG. Lower (e.g. 1.5) = more "
                        "diverse / more base-model prior leakage.")
    parser.add_argument("--num-chunks", type=int, default=12)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="output/lingbot_video_only.mp4")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    config = VA_CONFIGS[args.config_name]
    config.infer_mode = 'i2va'
    config.prompt = args.prompt
    if args.model_path is not None:
        config.wan22_pretrained_model_name_or_path = args.model_path
    if args.guidance_scale is not None:
        config.guidance_scale = args.guidance_scale

    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    init_distributed(int(os.environ.get("WORLD_SIZE", 1)), local_rank,
                     int(os.getenv("RANK", 0)))
    config.rank = int(os.getenv("RANK", 0))
    config.local_rank = local_rank
    config.world_size = int(os.environ.get("WORLD_SIZE", 1))

    server = VideoOnlyServer(config)
    init_obs = load_obs(args.image_dir, config.obs_cam_keys)
    video = server.rollout_video(init_obs, args.num_chunks)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    export_to_video(video, args.out, fps=args.fps)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
