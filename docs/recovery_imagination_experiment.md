# Experiment Plan: Can the world model imagine recovery from failure?

## Motivation / Observation

On the **RoboTwin2.0** post-trained checkpoint we observe a systematic failure
mode: once the robot enters a **failure state** (e.g. it knocks a cup over while
trying to grasp it), it can **never replan its way back to success**. The model
simply cannot *imagine* the fallen cup being picked up and set upright again —
so no recovery action is ever planned.

This matches a structural prediction about this kind of model.

## Hypotheses

LingBot-VA is a conditional generator `p(future frames | current obs, instruction)`
whose video and action branches **share one 30-layer backbone**. We have three
candidate explanations for the no-recovery behavior:

- **H1 — Data support gap (primary).** RoboTwin2.0 contains only *successful*
  trajectories. The state "cup is knocked over" never appears as a starting
  point in training, and no transition leads from it back to success. Finetuning
  collapses `p(future | obs)` onto the **success manifold**, so an
  off-manifold observation has no learned dynamics toward recovery — that mode is
  structurally unreachable. (Classic imitation-learning covariate shift.)
- **H2 — Catastrophic forgetting (secondary, additive).** Vanilla Wan2.2 has seen
  huge amounts of natural video including "things get knocked over and picked back
  up", so the prior exists. Narrow-domain (likely full-parameter) finetuning may
  erode that base prior.
- **H3 — Sampling/guidance suppression (amplifier, not root cause).** The
  RoboTwin config uses `guidance_scale = 5` (strong CFG), which actively
  suppresses off-manifold / diverse imagination at inference time.

H1 and H2 produce the **same symptom**, so the finetuned model alone cannot
distinguish them. That is exactly why we compare against vanilla Wan2.2.

## Key mechanism facts (so the experiment is sound)

- Future-frame prediction is **not** conditioned on actions. Each chunk pins the
  observation frame as the **clean 0-th frame** (timestep set to 0) and the other
  frames are denoised conditioned on it + the text prompt
  (`wan_va_server.py:_prepare_latent_input`, lines ~292-295).
- The video loop runs with `action_mode=False` and passes `action=None`; the
  action loop is entirely separate (`wan_va_server.py:_infer`). So we can run a
  **video-only** rollout and skip actions.
- In the i2va path `_compute_kv_cache` is never called, so chunk 1 starts with an
  **empty KV cache** — pure image+text → video. From chunk 2 on, the cache holds
  only video tokens in our video-only runs (no action tokens), which is the clean
  decoupled setting.
- Video and action share the backbone ⇒ **if the video branch cannot imagine a
  recovery, the action branch cannot plan one.** Video imagination is therefore a
  valid proxy for "can this world model recover".
- LingBot operates in the **48-channel Wan2.2 (TI2V-5B) VAE latent space**, so a
  vanilla Wan2.2-TI2V-5B baseline shares the same VAE / latent space ⇒ a fair,
  same-input comparison.

## Experimental design

Same **failure-state observation frame** + a recovery **instruction**, fed to:

### Arm A — LingBot video branch only (finetuned)
`script/run_lingbot_video_only.py`
- Runs only the video diffusion loop (no action loop, no `_compute_kv_cache`).
- Sweep `--guidance-scale` over e.g. `{5.0 (default), 2.0, 1.5}` to see whether
  lowering CFG (H3) lets any residual recovery imagination leak through.
- Output: an autoregressive video rollout decoded to MP4.

### Arm B — Vanilla Wan2.2-TI2V-5B (base, non-finetuned)
`script/run_wan22_baseline.py`
- Original Wan2.2 image-to-video on the **same** frame, with a descriptive
  recovery prompt; multiple seeds (`--num-samples`) to sample the distribution.
- Requires the original weights (download separately):
  `huggingface-cli download Wan-AI/Wan2.2-TI2V-5B-Diffusers --local-dir ./Wan2.2-TI2V-5B-Diffusers`

### Arm C (optional, to separate H1 vs H2)
Re-finetune with **LoRA / lightweight** adaptation, or **mix in generic video
data**, and re-run Arm A. If recovery imagination returns ⇒ forgetting (H2)
contributed. Note: even then, the data-support gap (H1) still applies to the
action branch.

### Side-by-side
`script/stitch_compare.py` stitches Arm A (left) and Arm B (right) into one
labeled comparison clip.

## How to run

```bash
# Arm A: LingBot video-only, low guidance to expose any prior
NGPU=1 python script/run_lingbot_video_only.py \
    --config-name robotwin \
    --model-path /path/to/lingbot-va-posttrain-robotwin \
    --image-dir example/robotwin \
    --prompt "pick up the fallen cup and place it upright on the table" \
    --guidance-scale 1.5 --num-chunks 12 \
    --out output/lingbot_video_only.mp4

# Arm B: vanilla Wan2.2 baseline, several seeds
export WAN22_MODEL_PATH=./Wan2.2-TI2V-5B-Diffusers
python script/run_wan22_baseline.py \
    --image example/robotwin/observation.images.cam_high.png \
    --prompt "the robot arm picks up the fallen cup and places it upright on the table" \
    --num-samples 4 \
    --out output/wan22_baseline.mp4

# Side-by-side comparison
python script/stitch_compare.py \
    --videos output/lingbot_video_only.mp4 output/wan22_baseline_0.mp4 \
    --labels "LingBot (finetuned)" "Wan2.2 (base)" \
    --out output/compare.mp4
```

## What each outcome would tell us

| LingBot (Arm A) | Wan2.2 (Arm B) | Conclusion |
| :--- | :--- | :--- |
| No recovery at any CFG | Recovers (even if physically loose) | Finetune lost/narrowed the ability ⇒ H1 and/or H2 confirmed; base prior existed. |
| Recovers only at low CFG | Recovers | Ability survives but is suppressed by guidance ⇒ H3 is the main inference-time lever. |
| No recovery | Also no recovery | Base model never had this capability for this scene; not a finetune-specific loss. |

## Caveats

- Vanilla Wan2.2 gives **physically plausible but not robot-accurate** recovery
  (it is a generic video model). The meaningful signal is **qualitative**: does
  "imagine a recovery" have non-zero probability at all? For the finetuned model
  it is ~zero; for the base model it should not be.
- Arms A and B differ in sampling (autoregressive vs one-shot) and prompt
  distribution (terse instruction vs descriptive caption). Keep the observation
  frame identical and treat the comparison as qualitative.
- Use a real captured failure frame if available; `example/robotwin/*` frames are
  placeholders for plumbing the pipeline.

## Files

- `script/run_lingbot_video_only.py` — Arm A (LingBot video-only, configurable CFG).
- `script/run_wan22_baseline.py` — Arm B (vanilla Wan2.2-TI2V-5B i2v).
- `script/stitch_compare.py` — side-by-side comparison video.
