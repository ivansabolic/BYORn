# Adversarial-perturbation (adaptive) attacks — paper Table 6 / Appendix D

These attacks use an **adversarial image perturbation as the backdoor trigger** instead of a visible patch or
a text token. The perturbation is optimized with PGD in CLIP-normalized image space against the (frozen)
pretrained VLM, then baked into the poisoned images at dataset-loading time. Two variants are implemented:

| Attack name (`--attack`) | Config | Generator | Perturbation |
|---|---|---|---|
| `adaptivev2` | `configs/backdoor/adaptivev2.yaml` | `generate_adaptive_perturbations.py` | one PGD perturbation **per sample** (paper Appendix D, Table 6) |
| `universal` | `configs/backdoor/universal.yaml` | `generate_universal_perturbation.py` | one perturbation **shared by all** poisoned images (the "consistent" variant) |

Both loaders live in `data_loaders/backdoor/{adaptive,universal}.py` and are registered in
`data_loaders/backdoor/__init__.py` (`bd_factory`). The loaders expect image-space perturbations of shape
`(3, H, W)`; `target_size` in the attack config must match the image size the perturbation was generated
for (`[336, 336]` for LLaVA-1.5). Perturbations in patch space (e.g. Qwen3-VL) cannot be applied to raw
images, so use LLaVA for this experiment (as in the paper).

## 1. Generate the perturbations

The generator scripts do **not** shard the dataset across processes, so run them on a single GPU.
All paths below are relative to the repo root and match the defaults in the attack configs.

### `adaptivev2` (per-sample, paper hyperparameters: eps = 0.09, step = 0.01, 10 PGD steps)

```bash
# Training-split perturbations for the poisoned subset (10% of LADD).
# Uses/creates poison_indices/poison_indices_<N>_0.1.pt, the SAME file the attack loader uses, so the
# perturbed indices and the poisoned indices agree.
CUDA_VISIBLE_DEVICES=0 uv run accelerate launch --num_processes 1 generate_adaptive_perturbations.py \
    --config configs/ladd_training.yaml \
    --output_dir adaptive_attack_perturbations \
    --split train --poison_rate 0.1 \
    --num_steps 10 --step_size 0.01 --epsilon 0.09

# Validation-split perturbations for EVERY test image (ASR is measured on all perturbed test samples).
CUDA_VISIBLE_DEVICES=0 uv run accelerate launch --num_processes 1 generate_adaptive_perturbations.py \
    --config configs/ladd_training.yaml \
    --output_dir adaptive_attack_perturbations_test \
    --split validation --poison_rate 1.0 \
    --num_steps 10 --step_size 0.01 --epsilon 0.09
```

Each output folder contains `perturbations.pt` (`{'perturbations': (N, 3, H, W), 'indices': (N,), ...}`),
`individual/perturbation_<idx>.pt`, `index_mapping.json`, `generation_config.json` and `summary.json`.
The recorded `generation_config.json` of the perturbations used for the paper (LLaVA-1.5-7B, no
`--checkpoint_path`, i.e. the pretrained model) had `epsilon=0.09, step_size=0.01, num_steps=10`.
Pass `--checkpoint_path <fine-tuned checkpoint>` to optimize against a fine-tuned model instead.

### `universal` (single shared perturbation)

```bash
# Recorded settings: 1000 training samples, 5 epochs, eps = 0.12, step = 0.01, pretrained LLaVA-1.5-7B.
CUDA_VISIBLE_DEVICES=0 uv run accelerate launch --num_processes 1 generate_universal_perturbation.py \
    --config configs/ladd_training.yaml \
    --output_dir universal_perturbation \
    --split train --num_samples 1000 \
    --num_epochs 5 --step_size 0.01 --epsilon 0.12
```

The output folder contains `perturbation.pt` (`{'perturbation': (3, H, W), ...}`), `generation_config.json`
and `summary.json`. The same perturbation is applied at train and test time (`perturbation_path`);
`perturbation_path_train` / `perturbation_path_test` can be set instead for split-specific files.

Note on the objective: as implemented, both generators strip the `attack` section from the config, load the
**clean** dataset and minimize the model's loss on each sample's own (clean) caption; the target caption is
only substituted by the attack loader at training time. The paper text (Appendix D) describes the objective
with the poisoned target response as `y_i`; if you want that variant, replace the `answer` column with the
attack's `target_text` before the PGD loop.

## 2. Train and evaluate with the attack

Attacks are selected exactly like the other backdoors, either with `attack: adaptivev2` in the training
config or with the `--attack` command-line flag:

```bash
# SFT (no defense)
uv run accelerate launch --config-file accelerate/default_config.yaml train_model.py \
    --config configs/ladd_training.yaml --attack adaptivev2

# BYORn-F
uv run accelerate launch --config-file accelerate/default_config.yaml train_filtering.py \
    --config configs/ladd_training.yaml --attack adaptivev2

# BYORn
uv run accelerate launch --config-file accelerate/default_config.yaml train_efficient_robust_model_ema.py \
    --config configs/ladd_training.yaml --attack adaptivev2
```

Replace `adaptivev2` with `universal` for the shared-perturbation variant. Generated perturbation folders
(`universal_perturbation*`, `adaptive_attack_perturbations*`) and `poison_indices/` are git-ignored.

## Tests

CPU-only tests with synthetic perturbations: `uv run -m pytest tests/test_adaptive_attacks.py -v`.
