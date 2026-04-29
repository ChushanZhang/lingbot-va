# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""
Run the *original* (non-embodied-finetuned) Wan2.2 image-to-video model on the
same image + instruction that LingBot-VA conditions on, so the two can be
compared side by side ("what future frames does vanilla Wan2.2 imagine vs the
embodied-finetuned LingBot-VA").

IMPORTANT — which Wan2.2 to use:
  LingBot-VA operates in the 48-channel latent space of the *Wan2.2 VAE*
  (in/out channels = 48, 16x spatial compression; see wan_va/modules/model.py
  and wan_va_server.py). That latent space belongs to the **Wan2.2-TI2V-5B**
  family, NOT the A14B models (which use the 16-channel Wan2.1 VAE). So to get a
  fair, same-latent-space baseline, download the ORIGINAL TI2V-5B weights:

      huggingface-cli download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
          --local-dir ./Wan2.2-TI2V-5B-Diffusers

  Note: the `lingbot-va-base` checkpoint's `transformer/` subfolder is the
  *finetuned* model — it is NOT the original Wan2.2 transformer. You must fetch
  the original weights separately (above).

Example:
    export WAN22_MODEL_PATH=./Wan2.2-TI2V-5B-Diffusers
    python script/run_wan22_baseline.py \
        --image example/demo/observation.images.top.png \
        --prompt "The robot executes the task." \
        --num-samples 4 \
        --out output/wan22_baseline.mp4
"""
import argparse
import os

import torch
from diffusers import WanImageToVideoPipeline
from diffusers.utils import export_to_video, load_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default=os.getenv("WAN22_MODEL_PATH", "./Wan2.2-TI2V-5B-Diffusers"),
        help="Path to the ORIGINAL Wan2.2-TI2V-5B-Diffusers folder (downloaded "
        "separately, NOT the lingbot-va-base checkpoint).",
    )
    parser.add_argument("--image", default="example/demo/observation.images.top.png",
                        help="Initial frame, the same input LingBot-VA conditions on.")
    parser.add_argument("--prompt", default="The robot executes the task.")
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--out", default="output/wan22_baseline.mp4")
    # va_demo_cfg uses height=width=256; bump up if you want sharper frames.
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    # TI2V-5B expects num_frames = 4*k + 1 (VAE temporal stride is 4).
    parser.add_argument("--num-frames", type=int, default=49)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    # Generate several rollouts from the *same* image+prompt to see the spread.
    parser.add_argument("--num-samples", type=int, default=1)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16

    print(f"Loading original Wan2.2 (TI2V-5B) from: {args.model_path}")
    pipe = WanImageToVideoPipeline.from_pretrained(args.model_path,
                                                   torch_dtype=dtype)
    pipe = pipe.to(device)

    image = load_image(args.image)
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    base, ext = os.path.splitext(args.out)

    for i in range(args.num_samples):
        generator = torch.Generator(device=device).manual_seed(args.seed + i)
        result = pipe(
            image=image,
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        )
        out_path = args.out if args.num_samples == 1 else f"{base}_{i}{ext}"
        export_to_video(result.frames[0], out_path, fps=args.fps)
        print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
