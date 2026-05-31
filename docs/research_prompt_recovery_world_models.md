# Research Prompt: Can a learned video world model imagine recovery from failure?

> A portable, model-agnostic research question. It is written so it can be
> applied to **any** video-prediction / world model — not just LingBot-VA. Drop
> in your own model under "System under test" and the rest carries over.

---

## 1. Research question

**When a video-prediction world model is conditioned on an _off-distribution
failure state_, can it imagine a trajectory that _recovers_ and reaches success
— and if not, why?**

Concretely: a model that predicts future frames from a current observation (and
optionally a goal/instruction/action) is trained predominantly or entirely on
**successful** demonstrations. At test time we give it an observation that lies
*off* the success manifold (e.g. an object was knocked over, dropped, or
misgrasped). Does the rolled-out imagination depict a plausible **recovery**
back to task success, or does it collapse — freeze, hallucinate that the failure
never happened, or "snap" back to the nearest in-distribution success scene?

This matters because any model used for **planning / replanning / model-based
control** is only useful after a failure if it can imagine its way out of one.

## 2. Why this is non-trivial (hypotheses)

A world model is a conditional generator `p(future | obs, [goal/action])`. Three
distinct mechanisms can each independently cause "no recovery", and they produce
the **same symptom**, so they must be disentangled:

- **H1 — Data support gap.** Failure→recovery→success transitions are absent from
  training data. The conditional density has ~zero mass on recovery from an
  off-manifold start; that mode is structurally unreachable regardless of how
  well the model is trained. (Classic imitation-learning covariate shift.)
- **H2 — Capability erosion / catastrophic forgetting.** A general pretrained
  video prior *did* contain "things get knocked over and picked back up", but
  narrow-domain finetuning overwrote it.
- **H3 — Inference-time suppression.** Sampling controls (classifier-free
  guidance scale, temperature, low diversity, deterministic decoding) suppress
  off-manifold imagination even when the capability exists in the weights.

Secondary factors to control for: prompt/goal distribution mismatch, conditioning
mechanism (inpainting a clean frame vs. cross-attention goal vs. action), and
autoregressive error accumulation vs. one-shot generation.

## 3. System under test (fill in)

- **Model**: `<name / checkpoint>`
- **Conditioning interface**: image-to-video / text+image-to-video /
  action-conditioned / goal-conditioned `<which?>`
- **Latent space & decoder**: `<VAE / pixel-space>`
- **Rollout style**: one-shot fixed clip / autoregressive chunked `<which?>`
- **Sampling knobs available**: guidance scale, steps, temperature, seed, ...
- **Was it finetuned on a narrow (success-only) domain?** yes/no; from what base?

## 4. Probe protocol

For a set of tasks, construct matched **(success-start, failure-start)** initial
observations of the *same scene*:

1. **In-distribution control.** Condition on a normal start; confirm the model
   imagines a normal successful rollout. (Sanity: the model works at all.)
2. **Failure-state probe.** Condition on the failure-state frame + a recovery
   goal/instruction. Roll out the imagination.
3. **Sampling sweep (tests H3).** Repeat (2) across the diversity knob (e.g.
   guidance scale high→low, multiple seeds). Does recovery ever appear?
4. **Base-prior baseline (tests H2).** Run the *non-finetuned base* model (or any
   general video model sharing the same decoder/latent space) on the **same**
   failure frame + a descriptive recovery prompt. If the base recovers but the
   finetuned model never does, finetuning narrowed/erased the ability.
5. **Re-training ablation (separates H1 vs H2, optional).** Re-adapt with
   LoRA/lightweight finetuning or by **mixing in generic video data**; re-probe.
   If recovery returns, H2 contributed; if it never returns even with the base
   prior intact, the data-support gap (H1) dominates.
6. **Decoupling control.** If the model jointly predicts actions/other modalities,
   probe the **video branch alone** (actions removed): if the shared backbone
   cannot even *imagine* recovery in pixels, no downstream planner can recover.
   Video imagination is then a valid proxy for "can this world model recover".

## 5. What to measure

Recovery is partly subjective, so combine qualitative and quantitative signals:

- **Recovery success rate**: fraction of rollouts where the imagined sequence
  reaches a success-consistent terminal state (human or VLM-judged). The headline
  metric is whether this is **~0 vs non-zero**, not its exact value.
- **Manifold-snap / mode-collapse indicator**: does the model erase the failure
  (object teleports upright) rather than depict a physical recovery process?
- **Physical plausibility**: are intermediate frames dynamically coherent (no
  teleportation, mass/contact respected)? General models recover *plausibly but
  imprecisely*; the meaningful signal is non-zero probability of recovery at all.
- **Diversity vs. guidance curve**: recovery rate as a function of the sampling
  knob — isolates H3.
- **(If actions exist)** whether a planner using the imagination can produce a
  recovery action; and closed-loop replan success rate after an induced failure.

## 6. Interpretation matrix

| Finetuned/SUT | Base prior / low-guidance | Conclusion |
| :--- | :--- | :--- |
| No recovery at any setting | Base recovers | Capability lost/narrowed by finetuning (H1 and/or H2); prior existed. |
| Recovers only at low guidance | Recovers | Ability present but suppressed at inference (H3 dominant). |
| No recovery | Base also no recovery | Capability never existed for this scene; not a finetune-specific loss (points to H1 at the pretraining level). |
| Recovery returns after data-mix re-train | — | Forgetting (H2) was a contributor. |

## 7. Deliverables

- Matched success/failure probe set per task (released or described).
- Side-by-side rollout videos: SUT vs. base, across the guidance sweep.
- The interpretation-matrix verdict per task, with the headline ~0-vs-nonzero
  recovery rates and the recovery-vs-guidance curve.

## 8. Broader framing

This is the **generative-world-model analogue of covariate shift / recovery in
imitation learning**: a model trained on the success manifold may be unable to
*imagine* its way back from states it never saw, which directly caps its value
for model-based replanning. The question generalizes across architectures
(diffusion, autoregressive token, flow-matching), conditioning schemes, and
domains (robotics, driving, embodied agents) — anywhere a video predictor is
proposed as a planner.
