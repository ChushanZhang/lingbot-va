# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
"""
Stitch two (or more) videos side by side into a single comparison clip, with
optional text labels burned into the top of each panel.

Typical use: put the LingBot video-only rollout on the left and the vanilla
Wan2.2 baseline on the right, to visually compare whether each can imagine a
recovery from a failure state.

Example:
    python script/stitch_compare.py \
        --videos output/lingbot_video_only.mp4 output/wan22_baseline_0.mp4 \
        --labels "LingBot (finetuned)" "Wan2.2 (base)" \
        --out output/compare.mp4
"""
import argparse

import cv2
import numpy as np
import imageio.v2 as imageio


def read_frames(path):
    reader = imageio.get_reader(path)
    frames = [f for f in reader]
    reader.close()
    return frames


def label(frame, text):
    if not text:
        return frame
    frame = frame.copy()
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 28), (0, 0, 0), -1)
    cv2.putText(frame, text, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", nargs="+", required=True)
    parser.add_argument("--labels", nargs="*", default=None)
    parser.add_argument("--out", default="output/compare.mp4")
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--height", type=int, default=256,
                        help="Resize every panel to this height before stacking.")
    args = parser.parse_args()

    clips = [read_frames(v) for v in args.videos]
    labels = args.labels or [None] * len(clips)
    n = min(len(c) for c in clips)  # align to shortest clip

    out_frames = []
    for i in range(n):
        panels = []
        for c, lab in zip(clips, labels):
            f = c[i]
            scale = args.height / f.shape[0]
            f = cv2.resize(f, (int(f.shape[1] * scale), args.height))
            panels.append(label(f, lab))
        out_frames.append(np.concatenate(panels, axis=1))

    imageio.mimsave(args.out, out_frames, fps=args.fps)
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
