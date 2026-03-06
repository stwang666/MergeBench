"""
WUDI-Merging CMA-ES implementation — JAX GPU accelerated.

Architecture:
- PyTorch: model loading, task vector extraction, final save
- JAX:     CMA-ES objective evaluation (solve_tau + layer_objective), JIT + vmap acceleration

Acceleration sources:
1. jax.jit: XLA compilation, eliminates Python interpreter overhead
2. jax.vmap over population: batch-evaluate all candidates (replaces Python for-loop)
3. jax.linalg.solve: faster and more stable than pinv
4. Vectorized matrix ops: einsum eliminates task-dimension for-loops

Dependencies (lazy-imported):
- jax[cuda12] (or jax[cuda11]) — match your system CUDA
- cma — CMA-ES library (pure Python, CPU only)
"""

import os
import gc
import time
import datetime
import numpy as np
import torch
from tqdm import tqdm
from functools import partial
from merging_methods.merger import Merger


# ============================================================
# Lazy imports for JAX and CMA-ES
# ============================================================

def _import_jax():
    try:
        # Prevent JAX from pre-allocating all GPU memory (needed for PyTorch coexistence)
        os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
        import jax
        import jax.numpy as jnp
        return jax, jnp
    except ImportError:
        raise ImportError(
            "JAX is required for WudiCMAES. Install with:\n"
            "  pip install jax[cuda12]   # for CUDA 12\n"
            "  pip install jax[cuda11]   # for CUDA 11\n"
            "  pip install jax           # CPU only"
        )


def _import_cma():
    try:
        import cma
        return cma
    except ImportError:
        raise ImportError(
            "CMA-ES library is required for WudiCMAES. Install with:\n"
            "  pip install cma"
        )


def _import_wandb():
    try:
        import wandb
        return wandb
    except ImportError:
        raise ImportError(
            "wandb is required for WudiCMAES logging (use --no_wandb to disable). Install with:\n"
            "  pip install wandb"
        )


# ============================================================
# JAX core functions (JIT compiled, run on GPU)
# ============================================================

def _build_jax_functions():
    """
    Build JAX-accelerated functions with automatic backend selection.

    Tries cuSOLVER (jnp.linalg.solve) first for maximum GPU speed.
    Falls back to hybrid GPU+CPU if cuSOLVER is unavailable:
      - GPU: einsum operations (compute left/right matrices, objective)
      - CPU: numpy linear solve (LAPACK, no cuSOLVER needed)
    """
    jax, jnp = _import_jax()

    # --- Probe cuSOLVER availability ---
    cusolver_ok = False
    try:
        _test = jnp.linalg.solve(jnp.eye(2, dtype=jnp.float32),
                                  jnp.ones(2, dtype=jnp.float32))
        _test.block_until_ready()
        cusolver_ok = True
    except Exception:
        pass

    if cusolver_ok:
        print("[WudiCMAES] cuSOLVER available — full GPU acceleration")
        return _build_cusolver_path(jax, jnp)
    else:
        print("[WudiCMAES] cuSOLVER unavailable — using hybrid GPU einsum + CPU solve")
        return _build_hybrid_path(jax, jnp)


def _build_cusolver_path(jax, jnp):
    """Full GPU path: all computation on GPU including jnp.linalg.solve."""

    @jax.jit
    def solve_tau(vectors, log_omegas, alpha, reg_eps=1e-8):
        omegas = jnp.exp(log_omegas)
        _M, _r, c = vectors.shape
        eye = jnp.eye(c, dtype=vectors.dtype)
        vtv = jnp.einsum('mri,mrj->mij', vectors, vectors)
        S = vtv + omegas[:, None, None] * eye
        VS = jnp.einsum('mri,mij->mrj', vectors, S)
        left = jnp.einsum('m,mri->ri', alpha, VS)
        right = jnp.einsum('m,mij->ij', alpha, S) + reg_eps * eye
        tau = jnp.linalg.solve(right.T, left.T).T
        return tau

    @jax.jit
    def objective(vectors, tau, log_omegas, alpha, omega_prior_l2):
        omegas = jnp.exp(log_omegas)
        diff = tau[None] - vectors
        proj = jnp.einsum('mri,mji->mrj', diff, vectors)
        term1 = jnp.sum(proj ** 2, axis=(1, 2))
        term2 = jnp.sum(diff ** 2, axis=(1, 2))
        total = jnp.sum(alpha * (term1 + omegas * term2))
        return total + omega_prior_l2 * jnp.sum(log_omegas ** 2)

    _solve_batch = jax.vmap(solve_tau, in_axes=(None, 0, None))
    _obj_batch = jax.vmap(objective, in_axes=(None, 0, 0, None, None))

    @partial(jax.jit, static_argnums=(3,))
    def evaluate_population(vectors, log_omegas_batch, alpha, omega_prior_l2):
        tau_batch = _solve_batch(vectors, log_omegas_batch, alpha)
        losses = _obj_batch(vectors, tau_batch, log_omegas_batch, alpha, omega_prior_l2)
        return losses, tau_batch

    return evaluate_population


def _build_hybrid_path(jax, jnp):
    """
    Hybrid GPU+CPU path: einsum on GPU (JIT+vmap), linear solve on CPU (numpy).
    Avoids cuSOLVER entirely while keeping GPU acceleration for the heavy compute.
    """

    @jax.jit
    def _compute_lr_single(vectors, log_omegas, alpha, reg_eps=1e-8):
        """Compute left/right matrices on GPU (einsum only)."""
        omegas = jnp.exp(log_omegas)
        _M, _r, c = vectors.shape
        eye = jnp.eye(c, dtype=vectors.dtype)
        vtv = jnp.einsum('mri,mrj->mij', vectors, vectors)
        S = vtv + omegas[:, None, None] * eye
        VS = jnp.einsum('mri,mij->mrj', vectors, S)
        left = jnp.einsum('m,mri->ri', alpha, VS)
        right = jnp.einsum('m,mij->ij', alpha, S) + reg_eps * eye
        return left, right

    _compute_lr_batch = jax.vmap(_compute_lr_single, in_axes=(None, 0, None))

    @jax.jit
    def compute_left_right_batch(vectors, log_omegas_batch, alpha):
        """Batch compute left/right for all population members on GPU."""
        return _compute_lr_batch(vectors, log_omegas_batch, alpha)

    @jax.jit
    def _obj_single(vectors, tau, log_omegas, alpha, omega_prior_l2):
        """Compute objective for single candidate on GPU."""
        omegas = jnp.exp(log_omegas)
        diff = tau[None] - vectors
        proj = jnp.einsum('mri,mji->mrj', diff, vectors)
        term1 = jnp.sum(proj ** 2, axis=(1, 2))
        term2 = jnp.sum(diff ** 2, axis=(1, 2))
        total = jnp.sum(alpha * (term1 + omegas * term2))
        return total + omega_prior_l2 * jnp.sum(log_omegas ** 2)

    _obj_batch = jax.vmap(_obj_single, in_axes=(None, 0, 0, None, None))

    @partial(jax.jit, static_argnums=(4,))
    def compute_losses_batch(vectors, tau_batch, log_omegas_batch, alpha, omega_prior_l2):
        """Batch compute objectives for all population members on GPU."""
        return _obj_batch(vectors, tau_batch, log_omegas_batch, alpha, omega_prior_l2)

    def evaluate_population(vectors, log_omegas_batch, alpha, omega_prior_l2):
        """
        Hybrid evaluate: GPU einsum → CPU numpy solve → GPU objective.

        Same interface as the full-GPU version.
        """
        # Step 1: GPU — compute left/right matrices via einsum (JIT + vmap)
        left_batch, right_batch = compute_left_right_batch(vectors, log_omegas_batch, alpha)

        # Step 2: CPU — solve right @ tau^T = left^T via numpy LAPACK
        left_np = np.array(left_batch)      # [pop, r, c]
        right_np = np.array(right_batch)    # [pop, c, c]
        # right is symmetric, solve: right @ X = left^T  →  X = right^{-1} left^T
        # then tau = X^T
        tau_T_np = np.linalg.solve(right_np, left_np.transpose(0, 2, 1))  # [pop, c, r]
        tau_batch = jnp.array(tau_T_np.transpose(0, 2, 1))                # [pop, r, c]

        # Step 3: GPU — compute objectives via einsum (JIT + vmap)
        losses = compute_losses_batch(vectors, tau_batch, log_omegas_batch, alpha, omega_prior_l2)

        return losses, tau_batch

    return evaluate_population


# Module-level cache for JAX functions
_jax_fns = {}


def _get_evaluate_population():
    if 'fn' not in _jax_fns:
        _jax_fns['fn'] = _build_jax_functions()
    return _jax_fns['fn']


# ============================================================
# Per-layer CMA-ES optimization
# ============================================================

def get_redundant_task_vector_jax(
    key,  # noqa: ARG001 — kept for API compatibility with reference
    vectors_np,
    iter_num=80,
    cma_popsize=16,
    cma_sigma0=2.0,
    omega_min=1e-4,
    omega_max=50,
    omega_prior_l2=1e-4,
    reg_eps=1e-8,
    use_wandb=True,
    wandb_mod=None,
    layer_key="",
    layer_index=0,
    global_step_offset=0,
):
    """
    CMA-ES layer optimization with JAX GPU acceleration.

    CMA-ES strategy (cma library) runs on CPU;
    objective evaluation (solve_tau + layer_objective) runs on JAX GPU in batch.

    Args:
        key:               parameter name
        vectors_np:        [M, r, c] numpy float32 — stacked task vectors
        iter_num:          CMA-ES generations per layer
        cma_popsize:       population size
        cma_sigma0:        initial step size
        omega_min/max:     bounds for omega (in original space)
        omega_prior_l2:    L2 regularization on log-omega
        reg_eps:           numerical stability
        use_wandb:         whether to log to WandB
        wandb_mod:         wandb module (passed to avoid re-import)
        layer_key:         parameter name for logging
        layer_index:       global layer index for logging
        global_step_offset: step offset for WandB x-axis

    Returns:
        (best_tau_np, best_omegas_np) as numpy arrays
    """
    jax, jnp = _import_jax()
    cma = _import_cma()
    evaluate_population = _get_evaluate_population()

    M = vectors_np.shape[0]

    # Compute alpha on numpy side
    l2_norms_sq = np.sum(vectors_np.reshape(M, -1) ** 2, axis=-1)
    alpha_np = (1.0 / (l2_norms_sq + reg_eps)).astype(np.float32)

    # Transfer to JAX arrays (upload to GPU)
    vectors_jax = jnp.array(vectors_np.astype(np.float32))
    alpha_jax = jnp.array(alpha_np)

    # Warm up JIT and probe max batch size that fits in GPU memory.
    # Large shapes (e.g. 8192x3072) can OOM when vmapping over all candidates at once.
    chunk_size = cma_popsize
    while chunk_size >= 1:
        try:
            dummy = jnp.zeros((chunk_size, M), dtype=jnp.float32)
            _ = evaluate_population(vectors_jax, dummy, alpha_jax, omega_prior_l2)
            del dummy
            break
        except Exception:
            old = chunk_size
            chunk_size = max(1, chunk_size // 2)
            print(f"  [WudiCMAES] OOM with batch {old}, retrying with {chunk_size}")
            jax.clear_caches()
            if old == 1:
                raise RuntimeError(
                    f"[WudiCMAES] Cannot evaluate even 1 candidate for shape "
                    f"{vectors_np.shape[1:]}. GPU memory insufficient."
                )

    if chunk_size < cma_popsize:
        print(f"  [WudiCMAES] Using chunked eval: {chunk_size} candidates/batch")

    # CMA-ES initialization
    log_min = float(np.log(omega_min))
    log_max = float(np.log(omega_max))
    x0 = np.zeros(M, dtype=np.float64)
    cma_opts = {
        'bounds': [log_min, log_max],
        'popsize': cma_popsize,
        'verbose': -1,
        'seed': 42,
    }
    es = cma.CMAEvolutionStrategy(x0, cma_sigma0, cma_opts)

    best_loss = float('inf')
    best_tau_np = None
    best_omegas_np = None
    loss_history = []
    mean_loss_history = []

    for generation in tqdm(range(iter_num), desc=f"CMA-ES(JAX) {layer_key}", leave=False):
        solutions = es.ask()  # list of [M] numpy arrays, len = pop

        # Pack entire population -> JAX GPU batch evaluation
        log_omegas_batch = jnp.array(
            np.array(solutions, dtype=np.float32)
        )  # [pop, M]

        if chunk_size >= cma_popsize:
            losses_jax, tau_batch_jax = evaluate_population(
                vectors_jax, log_omegas_batch, alpha_jax, omega_prior_l2
            )
        else:
            loss_chunks, tau_chunks = [], []
            for ci in range(0, cma_popsize, chunk_size):
                chunk = log_omegas_batch[ci:ci + chunk_size]
                l, t = evaluate_population(vectors_jax, chunk, alpha_jax, omega_prior_l2)
                loss_chunks.append(l)
                tau_chunks.append(t)
            losses_jax = jnp.concatenate(loss_chunks)
            tau_batch_jax = jnp.concatenate(tau_chunks)

        # Transfer back to CPU numpy
        losses_list = np.array(losses_jax).tolist()
        tau_batch_np = np.array(tau_batch_jax)  # [pop, r, c]

        # Update best solution
        best_idx = int(np.argmin(losses_list))
        if losses_list[best_idx] < best_loss:
            best_loss = losses_list[best_idx]
            best_tau_np = tau_batch_np[best_idx]
            best_omegas_np = np.exp(np.array(solutions[best_idx], dtype=np.float32))

        es.tell(solutions, losses_list)

        loss_history.append(best_loss)
        mean_loss_history.append(float(np.mean(losses_list)))

        if use_wandb and wandb_mod is not None:
            wandb_mod.log({
                "cmaes_loss": best_loss,
                "cmaes_mean_loss": float(np.mean(losses_list)),
                "cmaes_generation": generation,
                "cmaes_layer_index": layer_index,
                "cmaes_layer_key": layer_key,
                "cmaes_global_step": global_step_offset + generation,
            }, step=global_step_offset + generation)

    # Upload convergence plot every 10 layers
    if use_wandb and wandb_mod is not None and layer_index % 10 == 0 and best_omegas_np is not None:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        axes[0].plot(loss_history, label='best loss', color='blue')
        axes[0].plot(mean_loss_history, label='mean loss', color='orange', alpha=0.6)
        axes[0].set_xlabel('Generation')
        axes[0].set_ylabel('Loss')
        axes[0].set_title(f'Convergence: {layer_key}')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        axes[1].bar(range(len(best_omegas_np)), best_omegas_np)
        axes[1].set_xlabel('Task Index')
        axes[1].set_ylabel('Omega')
        axes[1].set_title(f'Final Omega: {layer_key}')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        wandb_mod.log(
            {f"layer_convergence/layer_{layer_index:03d}": wandb_mod.Image(fig)},
            step=global_step_offset + iter_num,
        )
        plt.close(fig)

    return best_tau_np, best_omegas_np


# ============================================================
# WudiCMAES Merger class
# ============================================================

class WudiCMAES(Merger):
    def __init__(self, base_model, ft_models, save_path):
        super().__init__(base_model, ft_models, save_path)

    def merge(self, **kwargs):
        iter_num = kwargs.get('iter_num', 80)
        cma_popsize = kwargs.get('cma_popsize', 16)
        cma_sigma0 = kwargs.get('cma_sigma0', 2.0)
        omega_min = kwargs.get('omega_min', 1e-4)
        omega_max = kwargs.get('omega_max', 50)
        omega_prior_l2 = kwargs.get('omega_prior_l2', 1e-4)
        reg_eps = kwargs.get('reg_eps', 1e-8)
        use_wandb = kwargs.get('use_wandb', True)

        # Lazy-import JAX to confirm availability early
        jax, _ = _import_jax()
        print(f"JAX version: {jax.__version__}")
        print(f"JAX devices: {jax.devices()}")
        if any('gpu' in str(d).lower() or 'cuda' in str(d).lower() for d in jax.devices()):
            print("GPU acceleration enabled")
        else:
            print("WARNING: No GPU detected, JAX will run on CPU")

        # Initialize WandB
        wandb_mod = None
        if use_wandb:
            wandb_mod = _import_wandb()
            wandb_mod.init(
                project="mergebench-wudi-cmaes",
                name=f"wudi-cmaes-{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}",
                config={
                    "iter_num": iter_num,
                    "cma_popsize": cma_popsize,
                    "cma_sigma0": cma_sigma0,
                    "omega_min": omega_min,
                    "omega_max": omega_max,
                    "omega_prior_l2": omega_prior_l2,
                    "reg_eps": reg_eps,
                    "base_model": self.base_model_name,
                    "num_ft_models": len(self.ft_ckpts),
                },
                save_code=False,
            )

        start = time.time()

        base_params = dict(self.base_model.named_parameters())

        # Compute per-parameter task vectors for all finetuned models
        param_task_vectors = {}
        for name in base_params:
            if 'embed' in name.lower() or 'lm_head' in name:
                continue
            vectors = []
            for ft_model in self.ft_ckpts:
                ft_params = dict(ft_model.named_parameters())
                tv = ft_params[name].data.cpu() - base_params[name].data.cpu()
                vectors.append(tv)
            param_task_vectors[name] = torch.stack(vectors)

        # Free finetuned model memory (avoid torch.cuda.empty_cache() which
        # initializes PyTorch CUDA context and conflicts with JAX cuSOLVER)
        del self.ft_ckpts
        gc.collect()

        # Separate 1D params (bias/layernorm -> sum directly) from 2D+ params (-> CMA-ES)
        params_1d = {}
        params_nd = {}
        for name, stacked_tvs in param_task_vectors.items():
            if len(stacked_tvs.shape) <= 2:
                params_1d[name] = stacked_tvs
            else:
                params_nd[name] = stacked_tvs

        print(f"Parameters: {len(params_1d)} 1D (sum directly), {len(params_nd)} 2D+ (CMA-ES)")

        if use_wandb and wandb_mod is not None:
            wandb_mod.config.update({
                "num_params_summed": len(params_1d),
                "num_params_optimized": len(params_nd),
            })

        # Apply 1D parameters: just sum
        merged_state_dict = self.base_model.state_dict()
        for name, stacked_tvs in params_1d.items():
            merged_tv = torch.sum(stacked_tvs, dim=0)
            merged_state_dict[name] = merged_state_dict[name].cpu() + merged_tv.to(merged_state_dict[name].dtype)
        del params_1d

        # Group 2D+ params by shape for JIT cache reuse
        shape_groups = {}
        for name, stacked_tvs in params_nd.items():
            shape = tuple(stacked_tvs.shape[1:])  # shape excluding M dimension
            shape_groups.setdefault(shape, []).append(name)

        # Build global index for each parameter (for WandB logging)
        all_nd_keys = list(params_nd.keys())
        key_to_global_idx = {key: idx for idx, key in enumerate(all_nd_keys)}

        print(f"\nJAX layer grouping: {len(shape_groups)} shapes, {len(all_nd_keys)} layers total")
        for shape, grp in shape_groups.items():
            print(f"  Shape {shape}: {len(grp)} layers")

        all_omega_matrix = []  # [(global_idx, omega_array), ...]
        shape_timings = {}

        processed_layers = 0
        for shape, group_keys in tqdm(shape_groups.items(), desc="Shape groups"):
            shape_start = time.time()
            for name in group_keys:
                global_idx = key_to_global_idx[name]
                stacked_tvs = params_nd[name]

                # Convert bfloat16 -> float32 numpy for JAX
                vectors_np = stacked_tvs.float().numpy()  # [M, r, c]

                best_tau_np, best_omegas_np = get_redundant_task_vector_jax(
                    key=name,
                    vectors_np=vectors_np,
                    iter_num=iter_num,
                    cma_popsize=cma_popsize,
                    cma_sigma0=cma_sigma0,
                    omega_min=omega_min,
                    omega_max=omega_max,
                    omega_prior_l2=omega_prior_l2,
                    reg_eps=reg_eps,
                    use_wandb=use_wandb,
                    wandb_mod=wandb_mod,
                    layer_key=name,
                    layer_index=global_idx,
                    global_step_offset=processed_layers * iter_num,
                )

                if best_tau_np is not None:
                    merged_tv = torch.from_numpy(best_tau_np)
                    merged_state_dict[name] = (
                        merged_state_dict[name].cpu()
                        + merged_tv.to(merged_state_dict[name].dtype)
                    )
                if best_omegas_np is not None:
                    all_omega_matrix.append((global_idx, best_omegas_np))

                processed_layers += 1

                # Free processed task vectors to save memory
                del params_nd[name]

            shape_timings[str(shape)] = time.time() - shape_start

        total_time = time.time() - start

        # Global WandB visualizations
        if use_wandb and wandb_mod is not None:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            # Omega heatmap across all layers
            if len(all_omega_matrix) > 0:
                all_omega_matrix.sort(key=lambda x: x[0])
                omega_mat = np.array([om for _, om in all_omega_matrix])  # [L, M]
                M = omega_mat.shape[1]
                fig, ax = plt.subplots(figsize=(max(6, M), max(4, len(all_nd_keys) // 8 + 2)))
                im = ax.imshow(omega_mat, aspect='auto', cmap='viridis')
                ax.set_xlabel('Task Index')
                ax.set_ylabel('Layer Index')
                ax.set_title('Omega per Layer (WudiCMAES)')
                plt.colorbar(im, ax=ax, label='omega value')
                plt.tight_layout()
                wandb_mod.log({"omega_heatmap": wandb_mod.Image(fig)})
                plt.close(fig)

            # Per-shape timing bar chart
            if len(shape_timings) > 0:
                fig, ax = plt.subplots(figsize=(max(6, len(shape_timings)), 5))
                shapes = list(shape_timings.keys())
                times = list(shape_timings.values())
                ax.bar(range(len(shapes)), times, color='steelblue')
                ax.set_xticks(range(len(shapes)))
                ax.set_xticklabels(shapes, rotation=45, ha='right', fontsize=8)
                ax.set_ylabel('Time (s)')
                ax.set_title('Time per Shape Group')
                plt.tight_layout()
                wandb_mod.log({"shape_timing": wandb_mod.Image(fig)})
                plt.close(fig)

            wandb_mod.log({"total_merge_time_s": total_time})
            wandb_mod.finish()

        self.base_model.load_state_dict(merged_state_dict)

        print(f"WudiCMAES merging completed in {total_time:.1f}s")

        self.base_model.save_pretrained(self.save_path)
        self.tokenizer.save_pretrained(self.save_path)
