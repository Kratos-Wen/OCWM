# OCWM: The Object Is the State

Code for *The Object Is the State: A Configuration World Model for Procedural Video Understanding*.

[Di Wen](https://diwen.ai)<sup>1</sup>, Wenhao Guo<sup>2</sup>, Kailun Yang<sup>3</sup>, Yufan Chen<sup>1</sup>,
Junwei Zheng<sup>1</sup>, Ruiping Liu<sup>1</sup>, Rainer Stiefelhagen<sup>1</sup>,
[Kunyu Peng](mailto:kunyu.peng@kit.edu)<sup>1,&dagger;</sup>

<sup>1</sup>Karlsruhe Institute of Technology, <sup>2</sup>Independent Researcher, <sup>3</sup>Hunan University.
<sup>&dagger;</sup>Corresponding author.

Contact: [di.wen@kit.edu](mailto:di.wen@kit.edu), [kunyu.peng@kit.edu](mailto:kunyu.peng@kit.edu)

<!-- Enable once the arXiv identifier exists:
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX)
-->
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

OCWM tracks a procedure by tracking the configuration of the object being worked on. Every component is *absent*,
*in progress* or *placed*; the admissible configurations and their dynamics are induced from training state tracks;
a frozen video encoder and a small observation network supply the evidence; exact inference gives one posterior from
which component states, completed steps, hand actions and mistakes are read. The same code runs on IMPACT, IndustReal
and CaptainCook4D; the dataset is a command-line argument.

<p align="center"><img src="assets/overview.png" width="100%" alt="OCWM overview"></p>

## Installation

```bash
git clone https://github.com/Kratos-Wen/OCWM.git && cd OCWM
pip install -e .                # decoding and evaluation (numpy, scipy, scikit-learn)
pip install -e ".[network]"     # + PyTorch, for the observation network
```

Frozen encoders: [V-JEPA 2.1](https://github.com/facebookresearch/vjepa2) ViT-G/16 (`vjepa2_1_vitG_384.pt`) and
[DINOv3](https://github.com/facebookresearch/dinov3) ViT-L/16 (`dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth`).

## Data

| Dataset | Source |
|---|---|
| IMPACT | https://github.com/Kratos-Wen/IMPACT |
| IndustReal | https://github.com/TimSchoonbeek/IndustReal |
| CaptainCook4D | https://captaincook4d.github.io |

Set three environment variables and copy the data template; every path in the configurations is derived from them.

```bash
export OCWM_DATA_ROOT=/path/to/datasets       # annotations and videos
export OCWM_FEATURE_ROOT=/path/to/features    # encoder tokens
export OCWM_RUN_ROOT=/path/to/runs            # observation-network outputs
cp configs/data.example.json data.json
```

## Quick start

```bash
# encoder tokens (one "<recording> <video>" per line in impact.txt)
ocwm features --encoder vjepa2_1 --repo vjepa2 --weights vjepa2_1_vitG_384.pt --list impact.txt --out $OCWM_FEATURE_ROOT/impact/vjepa2_1
ocwm features --encoder dinov3 --weights dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth --list impact.txt --out $OCWM_FEATURE_ROOT/impact/dinov3 \
              --clock-meta "$OCWM_FEATURE_ROOT/impact/vjepa2_1/{recording}.meta.json"

# observation network (or use a pretrained checkpoint below)
ocwm train   --config configs/model/impact_S1.json --out runs/impact_S1
ocwm predict --config configs/model/impact_S1.json --checkpoint runs/impact_S1/weights/weights_01500.pt --out $OCWM_RUN_ROOT/impact_S1

# configuration world model
ocwm decode   --data data.json --dataset impact --split S1 --out outputs/impact_S1 --workers 4
ocwm evaluate --data data.json --dataset impact --split S1 --decodes outputs/impact_S1
```

Other benchmarks: `--dataset impact --split S2`, `--dataset industreal --split official`,
`--dataset captaincook4d --split official`, with the matching file in `configs/model/`.
`ocwm <command> --help` lists every option.

## Pretrained observation networks

| Checkpoint | Dataset / split | Test recordings |
|---|---|---|
| [ocwm_impact_S1.pt](https://github.com/Kratos-Wen/OCWM/releases/download/v1.0.0/ocwm_impact_S1.pt) | IMPACT S1 | 18 |
| [ocwm_impact_S2.pt](https://github.com/Kratos-Wen/OCWM/releases/download/v1.0.0/ocwm_impact_S2.pt) | IMPACT S2 | 6 |
| [ocwm_industreal.pt](https://github.com/Kratos-Wen/OCWM/releases/download/v1.0.0/ocwm_industreal.pt) | IndustReal | 32 |
| [ocwm_captaincook4d.pt](https://github.com/Kratos-Wen/OCWM/releases/download/v1.0.0/ocwm_captaincook4d.pt) | CaptainCook4D | 109 |

Checksums: [SHA256SUMS](https://github.com/Kratos-Wen/OCWM/releases/download/v1.0.0/SHA256SUMS).

## Results

| Dataset | Assembly state mF1 / trF1 | Procedure steps POS / F1 / delay | Segmentation F1@50 / Edit / Acc |
|---|---|---|---|
| IMPACT S1 | 89.0 / 57.7 | 0.907 / 0.895 / 6.8 s | |
| IMPACT S2 | 89.4 / 53.1 | 0.991 / 0.974 / 3.9 s | |
| IndustReal | 64.6 / 29.0 | 0.783 / 0.808 / 20.6 s | |
| CaptainCook4D | | | 52.7 / 66.0 / 61.3 |

The pipeline above reproduces these numbers with the released checkpoints. Decoding is deterministic; run it with
`OMP_NUM_THREADS=1` and parallelise over recordings with `--workers`.

Further commands: `ocwm ablations` (alternative dynamics of the ablation study, rows in `configs/ablations_impact.json`)
and `ocwm hands` (hand read-outs on IMPACT, configuration in `configs/hands.example.json`). Baseline adapters are in
[`baselines/`](baselines/README.md).

## Layout

```
ocwm/
  dynamics.py  detector.py  potentials.py  inference.py  completion.py   # the world model
  model.py  pipeline.py  datasets/  evaluation/  hands.py  hands_eval.py  # per-dataset glue and metrics
  network/  features/  train.py                                           # observation network
  commands/  cli.py                                                       # the ocwm command line
configs/   model/  decoding/  ablations_impact.json  data.example.json  hands.example.json
baselines/ adapters for MS-TCN++, DiffAct, LTContext, FACT, ASQuery, ActFusion and two latent world models
```

## Citation

```bibtex
@misc{wen2026ocwm,
  title  = {The Object Is the State: A Configuration World Model for Procedural Video Understanding},
  author = {Di Wen and Wenhao Guo and Kailun Yang and Yufan Chen and Junwei Zheng and Ruiping Liu and Rainer Stiefelhagen and Kunyu Peng},
  year   = {2026}
}
```

## Licence

Apache License 2.0. Vendored third-party code in `ocwm/third_party/` keeps its own licence (MIT, Apache-2.0); datasets
and encoder weights are distributed by their authors under their own terms.
