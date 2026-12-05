# Baselines

Thin adapters that run the official code of six temporal action segmentation models and two adapted world models on our
features and labels. Upstream code is not part of this repository: `apply_patches.py` checks out the pinned commits of
`upstream.json` and applies the patches of `patches/`.

| Method | Code | Our patch |
|---|---|---|
| MS-TCN++ | IMPACT benchmark `third_party/ms_tcn2` | `impact_mstcn2.patch`: input dimension from the command line, state annotation found from the stream name |
| DiffAct | IMPACT benchmark `third_party/diffact` | `impact_diffact.patch`: `Trainer.train(..., evaluate=False)` (the released rule uses the final epoch) |
| LTContext | IMPACT benchmark `third_party/ltcontext` | `impact_ltcontext.patch`: `--keep-data-paths` (generic bench paths) |
| FACT | IMPACT benchmark `third_party/fact` | none; multi-task rows: `impact_fact_multitask.patch` |
| ASQuery | upstream commit prepared by the benchmark's `third_party/asquery/scripts/setup.sh` | none |
| ActFusion | official repository | `actfusion.patch` (validation and held-out lists, best-TAS checkpoint, `--tas-only`); multi-task rows: `actfusion_multitask.patch` on a separate checkout |
| Latent predictor, RSSM | `world_models/` (ours) | |

```bash
python baselines/apply_patches.py --dest third_party_code        # needs network access (git fetch of the pinned commits)
pip install -r third_party_code/actfusion/requirements.txt distinctipy pyyaml
```

## Data

`prepare.py` writes one bench per dataset, split and input (layout in `common.py`):

```bash
# features: pooled V-JEPA 2.1 (vjepa) or V-JEPA 2.1 + DINOv3 means (vjepa+dino), one (D, T) file per stream
python baselines/prepare.py features --dataset impact --input vjepa --streams streams.txt --pooled $VJEPA_POOLED --out feats/impact_vjepa
python baselines/prepare.py features --dataset impact --input vjepa+dino --streams streams.txt --pooled $VJEPA_POOLED \
       --dense $VJEPA_DENSE --dino $DINOV3 --out feats/impact_vjepa_dino
# labels
python baselines/prepare.py impact --split S1 --annotations $IMPACT/annotations/ASR/annotations --lists $IMPACT_REPO/dataset/ASR/splits \
       --features feats/impact_vjepa --out bench/impact_S1_vjepa
python baselines/prepare.py impact-multitask --split S1 --joint bench/impact_S1_vjepa --benchmark $IMPACT_REPO/dataset \
       --train-list train_streams_S1.txt --features feats/impact_vjepa --out bench/impact_S1_multitask
python baselines/prepare.py industreal --annotations $IR/annotations --labels $IR/labels --features feats/industreal_vjepa --out bench/industreal_vjepa
python baselines/prepare.py captaincook4d --annotations $CC4D/annotations --features feats/cc4d_vjepa --out bench/cc4d_vjepa
```

* IMPACT single-label rows predict the 17-component configuration as one class (`s` + `e`/`0`/`1` per component), with the
  vocabulary of the training and validation configurations, an unused `background` class and `unseen_label`. S2 has no
  validation split; its validation list repeats the training list and is never used for selection.
* The multi-task benches carry one label family per head (configuration, hand actions, phases, error types) on the front
  training streams of the observation network (`--train-list`); every family is used where a stream has it.
* The MS-TCN++ hand rows (IMPACT action and error-type tasks) read the benchmark's own split-2 TAS / ATR lists and labels (`dataset/TAS`,
  `dataset/ATR` of the IMPACT repository) next to a `features/` directory.

## Training and prediction

One configuration per reported row is in `configs/` (method, dataset, split, input, selection rule, schedule):

```bash
python baselines/run_fact.py train --config baselines/configs/fact_vjepa_impact_S1.json --bench bench/impact_S1_vjepa \
       --impact third_party_code/impact --out runs/fact_vjepa_impact_S1
python baselines/run_actfusion.py train   --config baselines/configs/actfusion_vjepa_impact_S1.json --bench bench/impact_S1_vjepa \
       --code third_party_code/actfusion --out runs/actfusion_vjepa_impact_S1
python baselines/run_actfusion.py predict --config ... --parts val test
python baselines/run_diffact.py   train|predict ...   --impact third_party_code/impact
python baselines/run_ltcontext.py train|predict ...   --impact third_party_code/impact
python baselines/run_asquery.py   train|predict ...   --impact third_party_code/impact
python baselines/run_mstcn.py     state-train|state-select|state-predict|classes ... --impact third_party_code/impact
python baselines/world_models/run.py train --model latent --data wm_data.json --split S1 --updates 24000 --out runs/latent_S1_u24000
```

Every adapter writes the predictions of the validation and test streams (`pred_val/`, `pred_test/`: class ids per frame;
MS-TCN++ state model: `pred_state17_<part>/` with the 17 component values; world models: per-bin component values and
posterior marginals). `run_fact.py posteriors` and `run_actfusion.py posteriors` write the per-frame class posteriors that
OCWM decodes in place of its own classifier (segmenter rows of the ablation study).

Seeds are fixed (2027) where the released code allows it; the single-task ActFusion code leaves its seeding disabled.
DiffAct and ActFusion are trained with their boundary losses on the changes of the configuration label.

## Scoring

Baselines are scored as OCWM: class ids are converted to component state tracks, the completion rule (selected on each
row's own validation predictions, inherited on IMPACT S2) gives the steps, and the evaluators of `ocwm/evaluation` give
every number.
