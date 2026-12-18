<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:ffafcc,50:cdb4db,100:a2d2ff&height=170&section=header&text=Scoliosis%20from%20Gait&fontSize=46&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Can%20a%20model%20spot%20scoliosis%20just%20by%20watching%20kids%20walk%3F%20%F0%9F%9A%B6%E2%80%8D%E2%99%80%EF%B8%8F&descAlignY=60&descSize=16" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Paper-ScoNet%20(MICCAI%202024)-cdb4db?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Dataset-Scoliosis1K-ffafcc?style=for-the-badge" />
  <img src="https://img.shields.io/badge/PyTorch-OpenGait-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/GPU-RunPod%20%C2%B7%20Kaggle-a2d2ff?style=for-the-badge" />
</p>

## 🩺 Why this matters

Scoliosis screening usually needs an X-ray or a trained examiner. [ScoNet](https://github.com/ShiqiYu/OpenGait) (Zhou et al., *Gait Patterns as Biomarkers*, MICCAI 2024) showed that a model can classify scoliosis from **walking silhouettes alone**: cheap, fast, and radiation-free.

This repo is my research at the **Intelligent System Laboratory, FILKOM UB**, done in two checkpoints:

1. 🔁 **Reproduce** ScoNet faithfully.
2. 🔍 **Dig into why it fails**, and test whether the published fixes really help.

## ✨ Highlights

| | Finding | Numbers |
|:-:|---|---|
| ✅ | **ScoNet-MT reproduced** | acc / Sen / Spe **82.6 / 98.5 / 77.8** vs. paper 82.0 / 99.0 / 76.5 |
| 🧩 | **Mild (neutral) cases are the bottleneck** | Neutral recall is only 40.5%, yet the model *can* rank them (AUC 0.95). The problem is the decision border, not the features |
| 🎚️ | **One threshold fixes most of it** | A threshold chosen on a validation split lifts balanced accuracy from **76.0 → 87.3**, no retraining needed |
| 🏆 | **Only one fix still wins after that** | The class-stratified sampler reaches **89.7** balanced accuracy (+2.3, significant by bootstrap) |
| 🪞 | **Every model takes a shortcut** | They read the global body lean: mirroring the input flips the ranking (AUC **97 → 27**). Deskewed training halves this (mirror AUC 59) at about −2 points |

All tuning (checkpoint, threshold, auxiliary weights) is done on validation only. The official test set (749 children) is never used for tuning. Balanced accuracy is the main metric because the test set is 73% scoliosis.

## 🗺️ What's inside

```
self_learning/        # Checkpoint 1, learning: rebuilt each piece on 12 children
                      #   raw → pkl → ScoNet, plus the six Table 4 variants
reproduce/            # Checkpoint 1, reproduction: official OpenGait code + paper settings
  ├─ model_sconet/    #   ScoNet, ScoNet-Triplet, ScoNet-MT
  ├─ model_cnn/       #   CNN baselines (the paper does not publish this code)
  ├─ runpod.py        #   one command per step: setup, train, test, pack
  └─ result_*/        #   logs, per-checkpoint results, analysis notebooks
checkpoint_2/         # Checkpoint 2, why does ScoNet-MT miss mild cases?
  ├─ self_learning/   #   notebooks 01–08: imbalance, temporal pooling, ScoliGaitX,
  │                   #   TG-MILNet, flip / lean asymmetry
  └─ experiments/
      ├─ exp_1/       #   validation-split calibration
      └─ exp_2/       #   8 full runs: sampler, logit-adjusted loss, BAM & ordinal
                      #   heads, deskew, flip, temporal models, extra seeds
```

📖 **Best place to start:** [`checkpoint_2/experiments/exp_2/analysis/STORY.md`](checkpoint_2/experiments/exp_2/analysis/STORY.md), which tells the whole story in order. Every run is described in [`runs.md`](checkpoint_2/experiments/exp_2/analysis/runs.md).

## 🧪 The experiments in checkpoint 2

| Variant | What changes |
|---|---|
| A_base | ScoNet-MT as published |
| B_strat | Class-stratified sampler: every batch has all 3 classes |
| D_la | Logit-adjusted loss |
| E_bam | + balanced neutral-vs-rest head (as in TG-MILNet) |
| F_ord | + ordinal head (negative < neutral < positive) |
| G_deskew | Every frame sheared so the body axis is vertical |
| L_flip | Horizontal flip augmentation |

Trained on a lab RTX 3060, RunPod A40s, and Kaggle GPUs, about 3 hours per run.

## 🚀 Reproduce it yourself

1. Request **Scoliosis1K** from the [project page](https://zhouzi180.github.io/Scoliosis1K/). It is released under a signed agreement, so it is not in this repo. See `reproduce/datasets/README.md`.
2. Follow [`reproduce/README.md`](reproduce/README.md) to train any variant on a single 48 GB GPU:

   ```bash
   python runpod.py setup
   python runpod.py all sconet_mt     # train, test every checkpoint, zip results
   ```

> Checkpoints (`*.pt`) and TensorBoard files are too big for GitHub. Text logs, per-checkpoint results, and cached test logits are included, so every analysis notebook still runs.

## 🛠️ Built with

<p align="left"><img src="https://skillicons.dev/icons?i=python,pytorch" /></p>

PyTorch · OpenGait · NumPy · scikit-learn · Grad-CAM · RunPod · Kaggle

## 🙏 Credits

- ScoNet and OpenGait by Zhou et al. and the [OpenGait](https://github.com/ShiqiYu/OpenGait) team (code copied from commit `4d228e1`).
- CNN baseline notebooks in `reproduce/cnn_code/` by [Lycorixia](https://github.com/dindawijayanto/scoliosis-gait-reproduction/commits?author=Lycorixia).

<p align="center">Made with 💜 by <a href="https://github.com/dindawijayanto">Dinda</a> · Intelligent System Laboratory, FILKOM UB</p>
