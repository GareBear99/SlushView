# SlushView — our own multi-view model for SlushAI

Gary, 2026-12-07 13:54 MST: "can we make our own Zero123++" /
"we should do that for SlushAI, like a SlushView model or something"
+ own repo GareBear99/SlushView + learn even when generating with
others + use all the coding magic taught/shown.

## Why
Zero123++ weights are CC-BY-NC-4.0: anything sold cannot use them.
Wonder3D (MIT) is the interim commercial route. SlushView is the
end state: our architecture, our training data only, our weights,
commercial-clean with no acknowledgement/territory stipulations.

## Architecture (slushview/config.py is source of truth)
- **8 views, one tiled pass** (2x4, azimuth every 45°): exact right
  90, exact back 180, exact left 270 — Zero123++ has no exact back,
  Wonder3D only 6 views. One-pass tile = views denoise together,
  consistency by construction.
- **Latent diffusion, our own VAE** (no SD weights), UNet with
  **cross-view attention** (tile cells attend to each other),
  **camera-pose embedding** per cell (az/el/FOV), **reference
  cross-attention from our own image encoder** (no CLIP weights).
- **Cross-domain colour+normal heads** (domain embedding), normals
  feed reconstruction like Wonder3D.
- ~420M params estimate: trainable on Colab T4 / Kaggle in stages,
  checkpoint handoff between pool workers.
- **CPU route**: few-step consistency-distilled student, dynamic
  int8, view cache first (existing local-first order). Cache hit
  stays ~1s; first synthesis target minutes, not tens of minutes.

## Training data — ours only
1. Procedural renders (`slushview/render.py`, pure numpy voxel
   objects, exact normals): unlimited, commercial-clean.
2. Blender renders of Gary's own packs/avatar/characters.
3. Uploaded real sides from Gary's own references.
4. Wonder3D outputs (MIT) as pixel targets, provenance recorded.
5. **Never**: Zero123++/Hunyuan/TRELLIS output pixels as targets
   (NC / territory-excluded). Those runs are signal only (below).
No Objaverse, no external datasets, no polluted training.

## Learning even when generating with others
`slushview/learning.py`, wired into the pipeline: every run logs a
**memory card** — reference hash, view hashes, consistency verdict,
inject outcome — into a hash-chained append-only ledger.
License gate per card: NC/territory models = signal only (scores,
failure modes, ratios), MIT/own/uploaded = pixel targets allowed.
SlushView gets smarter from every pool run without ever training
the sold model on NC pixels.

## Gary's systems, applied where they actually fit
- **Sentinel hold/fuse quorum**: each generated view is a sentinel
  reading; consistency controller already holds instead of guessing
  when left/right/back disagree with front (quorum of agreeing
  signals fuses, conflict holds). SlushView training uses the same
  rule for accepting generated training pairs: hold, don't guess.
- **Memory cards**: learning ledger cards are content-addressed,
  raw pixels folded to hashes+signals, permanent card kept —
  same compaction as Reef sentinel memory.
- **UFU unbounded**: ledger addressing is causal/hash-chained with
  no depth cap; training lineage (which cards trained which
  checkpoint) is an unbounded causal chain, never mixed namespaces
  (signal-only vs pixel-target cards stay separate depths).
- **Sanchez Navi observer**: the learning ledger observes runs,
  never mutates them; logging failure cannot break a generation.
- **Deca swap**: at 8 views + front + normal set (10+ streams),
  view tensors swap pointers into ring pairs instead of copying
  between synthesis/reconstruction stages — channel, not a turn.
- **Dual unison**: colour+normal are the two singles; the united
  state is the fused view set the reconstructor consumes, stop
  built in = consistency HOLD stops fusion. (Design mapping only;
  jellyfish/dual-unison in Reef is its own thing.)
- **Starfish lineage**: checkpoint lineage passes solving power
  generation to generation — each SlushView checkpoint inherits
  from parent + ledger cards, skill measured on held-out own
  renders, saturates honestly, emergence needs the full matrix
  (views+normals+inject+controller), not looping alone.
- **Inject ratio + minor driving intelligence**: unchanged.
  TripoSR guide inject ratio governed by the minor controller;
  SlushView views are the evidence the controller asks for when
  guide and strong disagree. No driving-intelligence claim:
  Gary's equation / LLMBuilder 3.0 does not exist yet.
- **Triple buffer + SPSC**: synthesis -> consistency -> reconstruction
  stages hand off through triple-buffered view sets on SPSC rings,
  one canonical conversion, no stage blocks another.

## ARC and all strategies
- **ARC modules/segments/tools mapping**: SlushView is a module in
  the SlushAI segment of Lucid; synthesis, consistency, learning
  ledger and reconstruction are its tools, each with declared
  inputs/outputs (runner contract, manifest, memory card). Nothing
  reaches around the contract.
- **ARC-VM / ARC-Container**: pool workers are containers with one
  job (synthesize / train stage / reconstruct), checkpoint handoff
  between them, no idle GPU, stop-and-gate — existing pool rules.
- **Pre-installed decision**: SlushView + Wonder3D routes ship
  pre-wired in SlushAI (registry, CLI, cache), not bolted on later.
- **Verify before trusting / implemented correctly**: every stage
  measured on held-out own renders before claiming quality;
  consistency HOLD over guessing; proof numbers labelled proof.
- **Honest unknown**: no view-quality claim until pool Wonder3D
  views and SlushView stage-1 are measured against each other and
  the Zero123++ avatar tile (36.7s, fuse) on the same reference.
- **Money strategy**: commercial-clean is the point — sold packs/
  models cannot carry NC weights; SlushView removes the stipulation
  entirely, Wonder3D MIT covers until it beats it.
- **Update repos as we go**: SlushView own repo mirrors this design;
  SlushAI README/MULTIVIEW updated with both routes.

## Proof (synthetic, measured 2026-12-07)
Numpy proof model (not diffusion): 240 train / 40 held-out own
procedural objects, 60 epochs, 111s CPU. Held-out mean PSNR
**18.86 vs 17.97 copy-front baseline**; exact back 180: **19.33 vs
18.10**. Loss 0.160 -> 0.014. Weights + sheet + report in
`slushview-proof/`. This proves data contract + trainability +
runner integration, NOT view quality vs Zero123++/Wonder3D.

## Plan / release
- Stage 0: VAE on own renders (pool).
- Stage 1: MV-attention + pose, colour only, synthetic corpus.
- Stage 2: + normal head, Gary asset renders, Wonder3D MIT targets.
- Stage 3: distillation -> CPU int8 student, cache-first local.
- Release: GareBear99/SlushView repo, weights + runner + manifest
  provenance, MIT-style own licence decision is Gary's.
- Until stage 1 beats Wonder3D on held-out own renders, Wonder3D
  MIT stays the commercial route and SlushView stays scaffold.

## CNN stage (measured 2026-12-07, CPU)
Dataset v2 (`render2.py`: assembly/character/vehicle/totem, own only)
+ UNet CNN (`cnn.py`, 1.89M params, front -> 8 colour+normal views,
one pass). Stage A 1200 obj/20ep + stage B 2000 obj/20ep fine-tune,
64px, VM CPU. Held-out 200 own objects: **mean colour PSNR 20.72 vs
copy-front 15.15 (+5.57 dB), exact back 22.41 vs 18.24 (+4.17)**,
normal PSNR ~20.8 mean, 29.5ms/tile CPU, 7.58MB weights.
Avatar reference benchmark (`benchmark.py`, same front as Zero123++
tile): fuse, exact back, colour dist 0.16 (Zero123++ 0.058, proof
0.363), height 0.90 (0.98 / 0.63), detail 0.41 (0.97 / 0.25),
pairwise PSNR 12.38 (12.20 / 51.99 collapsed), saturation 0.08.
Verdict: structure/latency/licence beat Zero123++; view quality does
NOT match yet — detail/saturation/colour are the gap. Pool diffusion
stages (TRAINING.md) + Gary asset renders are the path; CNN is the
CPU student shape and current local route. Runner prefers CNN
weights, provenance labelled.
