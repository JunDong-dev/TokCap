<div align="center">

# TokCap

### All-in-Tokens Real-Time World-Grounded Video Motion Capture

Jun Dong, Zhongyuan Hu, Ronghui Li, Jiazhi Shu, Yunqi Zhao, Yifei Zhu, Linchao Bao, Di Kang, Taku Komura, Xiu Li

[![arXiv](https://img.shields.io/badge/arXiv-2612.19271-b31b1b.svg)](https://arxiv.org/abs/2612.19271) [![Project Page](https://img.shields.io/badge/Project-Page-blue.svg)](https://jundong-dev.github.io/TokCap-project-page/) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="assets/teaser.jpg" width="100%" alt="TokCap teaser">

</div>

**TL;DR** — TokCap turns body pose, root motion, and shape into discrete tokens and recovers world-grounded human motion from a moving monocular camera in real time: best on all 11 metrics among streaming methods on 3DPW / EMDB, at **52.11 FPS** end-to-end on an RTX 4090 (token core: 1,350 FPS).

## Release

- [x] Paper & [project page](https://jundong-dev.github.io/TokCap-project-page/)
- [x] Inference code ([single-person](scripts/infer.py), [multi-person](tokcap/multiperson/tokcap_multiperson.py))
- [ ] Pretrained weights

## Installation

Use a Linux machine with an NVIDIA GPU (CUDA 11.8+ / 12.x) and Python 3.10. Run from the repository root:

```bash
conda create -n tokcap python=3.10 -y
conda activate tokcap

pip install -r requirements.txt
```

Install the third-party repositories required for preprocessing, visual odometry, and the multi-person demo:

```bash
# 1. PyTorch3D (SO(3) transforms and mesh rendering)
pip install "git+https://github.com/facebookresearch/pytorch3d.git"

# 2. CameraHMR (ViT-H visual frontend)
git clone https://github.com/pixelite1201/CameraHMR third_party/CameraHMR

# 3. MoGe-2 (1.5 Hz metric depth and torso height anchoring; installs utils3d)
git clone https://github.com/microsoft/MoGe third_party/MoGe
pip install --no-deps -e third_party/MoGe
pip install "git+https://github.com/EasternJournalist/utils3d.git#egg=utils3d"

# 4. DPVO (15 Hz Stride-2 Patch-64 foreground-masked visual odometry)
git clone https://github.com/princeton-vl/DPVO third_party/DPVO
# Follow DPVO's official build instructions to compile its CUDA extensions and download dpvo.pth

# 5. Optional (multi-person demo only): GVHMR ViTPose-H wrapper + Ultralytics YOLOv8x
git clone https://github.com/zju3dv/GVHMR third_party/GVHMR
pip install ultralytics
```

## Data & weights

### Evaluation benchmarks

Download the evaluation benchmarks from their official portals and organize them under `$TOKCAP_DATA_ROOT`:

| Dataset | Split / Role | Official Source |
| :-- | :-- | :-- |
| **3DPW** | Evaluation (37 test sequences, camera-space local pose) | [3DPW](https://virtualhumans.mpi-inf.mpg.de/3DPW/) |
| **EMDB** | Evaluation (EMDB-1: 17 sequences; EMDB-2: 25 world-grounded sequences) | [EMDB](https://ait.ethz.ch/emdb) |

### External resources and checkpoints

Both single-person (`scripts/infer.py`) and multi-person (`tokcap/multiperson/tokcap_multiperson.py`) pipelines share the **exact same** TokCap checkpoints (`TokCapTokenizer`, `TokCapStage1`, `TokCapStage2`) and CameraHMR visual frontend.

| Resource | Purpose | Official Source |
| :-- | :-- | :-- |
| **SMPL-X** (`SMPLX_NEUTRAL.npz`) | Native body model & 22-joint forward kinematics | [SMPL-X](https://smpl-x.is.tue.mpg.de/) |
| **SMPL** (`male/female/neutral`) | Standard 3DPW & EMDB ground-truth evaluation | [SMPL](https://smpl.is.tue.mpg.de/) |
| **SMPL-X to SMPL mapping** | `smplx2smpl_sparse.pt` & neutral/3DPW14 J-regressors | [SMPL-X Transfer](https://smpl-x.is.tue.mpg.de/) / [GVHMR](https://github.com/zju3dv/GVHMR) |
| **CameraHMR** (`camerahmr_checkpoint_cleaned.ckpt` + `smpl_mean_params.npz`) | ViT-H visual frontend & prior heads | [CameraHMR](https://github.com/pixelite1201/CameraHMR) |
| **DPVO** (`dpvo.pth`) | Causal Patch-64 visual odometry | [DPVO](https://github.com/princeton-vl/DPVO) |
| **MoGe-2 ViT-S** (`Ruicheng/moge-2-vits-normal`) | 1.5 Hz metric depth anchoring & causal torso height scale | [Hugging Face](https://huggingface.co/Ruicheng/moge-2-vits-normal) |
| **YOLOv8x** (`yolov8x.pt`) & **ViTPose-H** (`vitpose-h-multi-coco.pth`) | Person detection/tracking & 2D keypoints (multi-person demo & EMDB 6-DoF PnP) | [Ultralytics](https://github.com/ultralytics/ultralytics) / [GVHMR](https://github.com/zju3dv/GVHMR) |
| **TokCap Checkpoints** (Tokenizer, Stage 1, Stage 2) | Pretrained discrete motion core | Download links pending |

<details><summary><b>Environment variables & preprocessing</b> (click to expand)</summary>

### Environment configuration

```bash
# Third-party repositories
export TOKCAP_CAMERAHMR_REPO=$PWD/third_party/CameraHMR
export TOKCAP_MOGE_REPO=$PWD/third_party/MoGe
export TOKCAP_DPVO_REPO=$PWD/third_party/DPVO
export TOKCAP_GVHMR_REPO=$PWD/third_party/GVHMR      # multi-person demo only

# Body models & SMPL-X -> SMPL evaluation protocol
export TOKCAP_SMPLX_DIR=/path/to/body_models/smplx
export TOKCAP_SMPL_DIR=/path/to/body_models/smpl
export TOKCAP_PROTOCOL_DIR=/path/to/body_models/protocol

# External pretrained checkpoints
export TOKCAP_CAMERAHMR_CKPT=/path/to/checkpoints/camerahmr/camerahmr_checkpoint_cleaned.ckpt
export TOKCAP_SMPL_MEAN_PARAMS=/path/to/checkpoints/camerahmr/smpl_mean_params.npz
export TOKCAP_MOGE2_CKPT=/path/to/checkpoints/moge2_vits/model.pt
export TOKCAP_DPVO_CKPT=/path/to/checkpoints/dpvo/dpvo.pth
export TOKCAP_YOLO_CKPT=/path/to/checkpoints/yolo/yolov8x.pt                  # multi-person demo
export TOKCAP_VITPOSE_CKPT=/path/to/checkpoints/vitpose/vitpose-h-multi-coco.pth

# Exported CameraHMR prior heads (generated via scripts/prepare_priors.py below)
export TOKCAP_DECPOSE_HEAD=$PWD/checkpoints/camerahmr/camerahmr_decpose_head.pt
export TOKCAP_FULL_PRIOR_HEAD=$PWD/checkpoints/camerahmr/camerahmr_full_prior_head.pt

# TokCap pretrained checkpoints (shared by single-person & multi-person)
export TOKCAP_TOKENIZER_CKPT=/path/to/checkpoints/tokcap_tokenizer.pt
export TOKCAP_STAGE1_CKPT=/path/to/checkpoints/tokcap_stage1.pt
export TOKCAP_STAGE2_CKPT=/path/to/checkpoints/tokcap_stage2.pt

# Evaluation datasets & preprocessed benchmark caches
export TOKCAP_EMDB_DIR=/path/to/datasets/EMDB
export TOKCAP_3DPW_DIR=/path/to/datasets/3DPW
export TOKCAP_TEST_DATA=/path/to/preprocessed/test_data
export TOKCAP_FIXED_TEST_PT=/path/to/preprocessed/fixed_test.pt
export TOKCAP_EMDB_LABELS=/path/to/preprocessed/emdb_gt_labels.pt
export TOKCAP_3DPW_LABELS=/path/to/preprocessed/pw3d_gt_labels.pt
export TOKCAP_3DPW_KP2D=/path/to/preprocessed/pw3d_kp2d.pt
export TOKCAP_VITPOSE_EMDB=/path/to/preprocessed/vitpose_h_emdb39.pt
export TOKCAP_CAMERAHMR_FEATURES=$PWD/outputs/preproc/camerahmr_features
export TOKCAP_MOGE2_PERSON=$PWD/outputs/preproc/moge2_person_metric.pt
# Point TOKCAP_VO_EMDB_DIR to the VO output directory matching your chosen upsampling mode:
export TOKCAP_VO_EMDB_DIR=$PWD/outputs/vo/metric_dpvo_s2_tightrect_causal_extrap
```

### Preparing prior heads and benchmark caches

1. **Export frozen CameraHMR prior heads** (`camerahmr_decpose_head.pt` and `camerahmr_full_prior_head.pt`, including the linear SMPL-to-SMPL-X shape transfer matrix) directly from the official CameraHMR checkpoint and body models:

```bash
python scripts/prepare_priors.py --output-dir checkpoints/camerahmr
```

2. **Prepare benchmark label caches**: `emdb_gt_labels.pt`, `pw3d_gt_labels.pt`, `pw3d_kp2d.pt`, `vitpose_h_emdb39.pt`, `fixed_test.pt`, and `test_data/{3DPW,EMDB}__*.pt` store standard per-sequence bounding boxes, CLIFF normalized coordinates, 2D keypoints, and ground-truth SMPL evaluation labels derived from the official 3DPW and EMDB releases (bundled evaluation cache metadata will be released alongside checkpoints).

3. **Extract CameraHMR visual features and 1.5 Hz MoGe-2 torso depths**:

```bash
python scripts/preprocess.py --task camerahmr --output-dir outputs/preproc --batch-size 32 --device cuda:0
python scripts/preprocess.py --task moge2 --output-dir outputs/preproc --device cuda:0
```

4. **Extract 15 Hz Stride-2 Metric-DPVO-P64 + 1.5 Hz MoGe-2 camera trajectories on EMDB**:

```bash
# Strictly 0-frame-lookahead upsampling (writes to outputs/vo/metric_dpvo_s2_tightrect_causal_extrap)
python tokcap/geometry/tokcap_metric_vo.py --gpu 0 --upsample-mode causal_extrap

# Chunk-bounded midpoint SLERP upsampling (writes to outputs/vo/metric_dpvo_s2_tightrect_chunk_interp_b68)
python tokcap/geometry/tokcap_metric_vo.py --gpu 0 --upsample-mode chunk_interp --chunk-size 68
# Then point TOKCAP_VO_EMDB_DIR to outputs/vo/metric_dpvo_s2_tightrect_chunk_interp_b68 if using chunk_interp.
```

</details>

## Inference

### Single-person chunked streaming inference (`B=68, H=12, R=3`)

```bash
python scripts/infer.py \
  --chunk-size 68 \
  --history-len 12 \
  --s2-rounds 3 \
  --ema-alpha 0.32 \
  --pnp-lam-w 0.12 \
  --output-dir outputs/inference/test \
  --device cuda:0
```

Add `--max-samples 5` for a quick smoke run or `--verbose` for per-sequence logs. Predictions (`3DPW__*.pt`, `EMDB__*.pt`) and timing summaries (`inference_summary.json`) are saved under `--output-dir`.

### Multi-person streaming demo

Runs the exact same single-person TokCap weights across batched tracks with shared in-process Metric-DPVO-P64 + MoGe-2 visual odometry:

```bash
python tokcap/multiperson/tokcap_multiperson.py \
  --input /path/to/video.mp4 \
  --name demo_clip \
  --out-dir outputs/multiperson \
  --gpu 0

python tokcap/multiperson/render_multiperson.py \
  --pt outputs/multiperson/demo_clip_multiperson.pt \
  --input /path/to/video.mp4 \
  --out-dir outputs/multiperson_vis \
  --gpu 0
```

## Evaluation

Evaluate `scripts/infer.py` outputs under the standard SMPL-X-to-SMPL protocol:

```bash
python scripts/evaluate.py \
  --input-dir outputs/inference/test \
  --output-dir outputs/evaluation/test \
  --device cuda:0
```

## Results

Streaming local and global reconstruction on 3DPW and EMDB. **Bold** / <u>underline</u>: best / second-best among streaming methods.

<table>
<tr><th rowspan="2">Method</th><th colspan="4">3DPW</th><th colspan="3">EMDB-1</th><th colspan="3">EMDB-2</th><th colspan="2">Throughput</th></tr>
<tr><th>PA ↓</th><th>MPJPE ↓</th><th>PVE ↓</th><th>Accel ↓</th><th>PA ↓</th><th>MPJPE ↓</th><th>Accel ↓</th><th>WA ↓</th><th>W ↓</th><th>RTE ↓</th><th>FPS ↑</th><th>GPU</th></tr>
<tr><td>TRACE</td><td>50.9</td><td>79.1</td><td>95.4</td><td>28.6</td><td>70.9</td><td>109.9</td><td>25.5</td><td>529.0</td><td>1702.3</td><td>17.7</td><td><u>24.6</u></td><td>4090</td></tr>
<tr><td>JOSH3R</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>220.0</td><td>661.7</td><td>13.1</td><td>15.4</td><td>4090</td></tr>
<tr><td>Human3R (ViT-S/672)</td><td>48.5</td><td>83.1</td><td>96.7</td><td>—</td><td>54.1</td><td>82.9</td><td>—</td><td>113.6</td><td>291.7</td><td>2.2</td><td>~15</td><td>A100</td></tr>
<tr><td>Human3R (ViT-L/896)</td><td>44.1</td><td>71.2</td><td>84.9</td><td>—</td><td>48.5</td><td><u>73.9</u></td><td>—</td><td>112.2</td><td>267.9</td><td>2.2</td><td>4.8</td><td>4090</td></tr>
<tr><td>UniCon3R (ViT-L/896)</td><td>—</td><td>72.5</td><td>86.8</td><td>—</td><td>—</td><td>—</td><td>—</td><td>113.7</td><td>285.6</td><td>2.3</td><td>2.40</td><td>A5000</td></tr>
<tr><td>OnlineHMR</td><td><u>43.7</u></td><td><u>69.9</u></td><td><u>83.7</u></td><td><u>6.4</u></td><td><u>46.0</u></td><td>74.0</td><td><u>9.0</u></td><td><u>93.5</u></td><td>310.4</td><td>2.2</td><td>3.3</td><td>4090</td></tr>
<tr><td>MoVelo</td><td>43.9</td><td>70.5</td><td>84.4</td><td>—</td><td>51.4</td><td>76.4</td><td>—</td><td>107.7</td><td><u>257.9</u></td><td><u>2.1</u></td><td>4.6</td><td>4090</td></tr>
<tr><td><b>TokCap (Ours)</b></td><td><b>37.42</b></td><td><b>61.89</b></td><td><b>73.41</b></td><td><b>6.25</b></td><td><b>45.37</b></td><td><b>73.11</b></td><td><b>5.01</b></td><td><b>79.87</b></td><td><b>217.51</b></td><td><b>1.46</b></td><td><b>52.11</b></td><td>4090</td></tr>
</table>

<sub>Errors in mm, Accel in m/s², RTE in %. TokCap: Test76, `B=68, H=12, R=3`.</sub>

## Repository layout

<details><summary>Show file tree</summary>

```text
.gitignore
CITATION.cff
LICENSE
README.md
requirements.txt
assets/                           README teaser figure
scripts/
├── prepare_priors.py             Export frozen CameraHMR prior heads from official checkpoints
├── preprocess.py                 Batched BF16 SDPA CameraHMR & 1.5 Hz MoGe-2 extraction
├── infer.py                      Single-person streaming TokCap inference CLI (B=68 / H=12 / R=3)
└── evaluate.py                   Standalone SMPL-X -> SMPL evaluator (3DPW, EMDB-1, EMDB-2)
tokcap/
├── __init__.py                   Unified TokCap package exports
├── paths.py                      Path registration & safe checkpoint/cache resolver
├── models/
│   ├── tokcap_tokenizer.py       TokCapTokenizer (1-level Block-4 FSQ, 22 bit/frame)
│   ├── tokcap_stage1.py          TokCapStage1 (CameraHMR-conditioned discrete body predictor)
│   ├── tokcap_stage2.py          TokCapStage2 (res3aa root + res_beta shape + translation)
│   ├── tokcap_translation.py     TokCapTranslationCodec & causal translation integrator
│   ├── tokcap_kinematics.py      TokCapJointFK (SMPL-X 22-joint forward kinematics)
│   └── camerahmr_frontend.py     CameraHMRFrontend (batched BF16 SDPA ViT-H wrapper)
├── geometry/
│   ├── tokcap_world.py           Causal 6-DoF PnP, gait-gated 1C calibration, root EMA, token commitment
│   └── tokcap_metric_vo.py       15 Hz Stride-2 DPVO-P64 + 1.5 Hz MoGe-2 VO
└── multiperson/
    ├── tokcap_multiperson.py     Multi-person streaming inference (same TokCap V4a + CameraHMR weights)
    └── render_multiperson.py     3-panel H.264 & keyframe visualization renderer
```

</details>

## Acknowledgements

This work builds upon [SMPL-X](https://smpl-x.is.tue.mpg.de/), [CameraHMR](https://github.com/pixelite1201/CameraHMR), [DPVO](https://github.com/princeton-vl/DPVO), [MoGe-2](https://github.com/microsoft/MoGe), [ViTPose](https://github.com/ViTAE-Transformer/ViTPose), [YOLOv8](https://github.com/ultralytics/ultralytics), and [GVHMR](https://github.com/zju3dv/GVHMR). We thank the authors for releasing their models, datasets, and evaluation protocols.

## Citation

If you use TokCap in your research, please cite [our paper](https://arxiv.org/abs/2612.19271).

```bibtex
@misc{dong2026tokcapallintokensrealtimeworldgrounded,
  title = {TokCap: All-in-Tokens Real-Time World-Grounded Video Motion Capture},
  author = {Jun Dong and Zhongyuan Hu and Ronghui Li and Jiazhi Shu and
    Yunqi Zhao and Yifei Zhu and Linchao Bao and Di Kang and
    Taku Komura and Xiu Li},
  year = {2026},
  eprint = {2612.19271},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.19271}
}
```
