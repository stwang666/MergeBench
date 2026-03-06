# WudiCMAES: CMA-ES + JAX GPU-Accelerated Model Merging

WudiCMAES is an advanced model merging algorithm that uses CMA-ES (Covariance Matrix Adaptation Evolution Strategy) with JAX GPU acceleration to optimize per-task omega weights for WUDI-Merging.

## Prerequisites

### 1. Install dependencies

```bash
# JAX with CUDA 12 support (match your system CUDA version)
pip install jax[cuda12]
# Or for CUDA 11:
# pip install jax[cuda11]

# CMA-ES library (pure Python, CPU only)
pip install cma

# WandB for experiment tracking (optional, but enabled by default)
pip install wandb
```

### 2. Environment variable

JAX and PyTorch both try to pre-allocate GPU memory. Set this env var to let them coexist:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

## Usage

All commands should be run from the `MergeBench/` directory.

### Basic: Merge all 5 finetuned models (default)

```bash
python ./merging/main.py \
    --algo WudiCMAES \
    --base-model meta-llama/Llama-3.2-3B
```

This merges all 5 default finetuned models (instruction, math, coding, safety, multilingual) with WandB logging enabled.

### Custom hyperparameters + disable WandB

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python ./merging/main.py \
    --algo WudiCMAES \
    --base-model meta-llama/Llama-3.2-3B \
    --cma_iter_num 200 \
    --cma_popsize 16 \
    --cma_sigma0 2.0 \
    --omega_min 1e-4 \
    --omega_max 50 \
    --omega_prior_l2 1e-4 \
    --no_wandb
```

### Select specific models to merge (`--ft-models`)

The `--ft-models` flag works with **any** algorithm, not just WudiCMAES:

```bash
# Merge only math and coding models
XLA_PYTHON_CLIENT_PREALLOCATE=false python ./merging/main.py \
    --algo WudiCMAES \
    --base-model meta-llama/Llama-3.2-3B \
    --ft-models MergeBench/Llama-3.2-3B_math MergeBench/Llama-3.2-3B_coding

# Also works with other algorithms
python ./merging/main.py \
    --algo TaskArithmetic \
    --base-model meta-llama/Llama-3.2-3B \
    --ft-models MergeBench/Llama-3.2-3B_math MergeBench/Llama-3.2-3B_coding
```

### Quick test run (small iteration count)

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false python ./merging/main.py \
    --algo WudiCMAES \
    --base-model meta-llama/Llama-3.2-3B \
    --ft-models MergeBench/Llama-3.2-3B_math MergeBench/Llama-3.2-3B_coding \
    --cma_iter_num 5 \
    --no_wandb
```

### Evaluate merged model

```bash
bash scripts/evaluate_lmeval.sh \
    ./merged_models/Llama-3.2-3B_merged/WudiCMAES_iter_num_80_cma_popsize_16_cma_sigma0_2.0_... \
    0 \
    ./results/wudi_cmaes_llama3.2_3b/
```

### Evaluate merged model + wandb

```bash
bash scripts/evaluate_lmeval.sh ./merged_models/my_model 0 ./results/my_model true
```

Replace the path with the actual output path printed during merging.

## CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--cma_iter_num` | 80 | CMA-ES generations per layer |
| `--cma_popsize` | 16 | Population size (number of candidates per generation) |
| `--cma_sigma0` | 2.0 | Initial CMA-ES step size (higher = more exploration) |
| `--omega_min` | 1e-4 | Minimum omega value (lower bound in original space) |
| `--omega_max` | 50 | Maximum omega value (upper bound in original space) |
| `--omega_prior_l2` | 1e-4 | L2 regularization on log-omega |
| `--reg_eps` | 1e-8 | Numerical stability epsilon |
| `--no_wandb` | (off) | Disable WandB logging (enabled by default) |
| `--ft-models` | (all 5) | Explicit list of finetuned model paths to merge |

## How it works

1. **Task vector extraction**: Computes per-parameter differences between each finetuned model and the base model (same as original WUDI)
2. **1D parameters** (bias, layernorm): Summed directly (no optimization needed)
3. **2D+ parameters** (attention/MLP weights): Optimized via CMA-ES
   - Parameters are grouped by shape for JIT compilation cache reuse
   - CMA-ES runs on CPU, objective evaluation (solve_tau + layer_objective) runs on JAX GPU
   - `jax.vmap` batch-evaluates all population candidates simultaneously
   - `jax.linalg.solve` replaces `pinv` for 3-5x speedup
4. **Result**: Merged task vector applied to base model, saved via `save_pretrained()`

## WandB Logging

When enabled (default), WudiCMAES logs to project `mergebench-wudi-cmaes`:

- **Per-generation**: `cmaes_loss`, `cmaes_mean_loss`, `cmaes_generation`, `cmaes_layer_key`, `cmaes_layer_index`, `cmaes_global_step`
- **Every 10 layers**: Convergence curve (best/mean loss vs generation), omega bar chart
- **End of merge**: Omega heatmap across all layers/tasks, per-shape timing chart, total merge time

## Comparison with original WUDI (`--algo Wudi`)

| | Wudi | WudiCMAES |
|---|---|---|
| Optimizer | PyTorch Adam (gradient descent) | CMA-ES (evolutionary strategy) |
| GPU backend | PyTorch CUDA | JAX XLA (JIT + vmap) |
| Omega weights | Not used (fixed) | Per-task adaptive omega via CMA-ES |
| Default iterations | 300 | 80 per layer |
| Closed-form tau | No (gradient updates) | Yes (Formula 20, `jax.linalg.solve`) |
| Logging | None | WandB (convergence, omega heatmap) |
