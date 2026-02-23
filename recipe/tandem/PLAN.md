# Tandem Training Implementation Plan

## Context

**Problem**: verl currently supports single-model rollout for RL training (PPO/GRPO). We want to implement "tandem training" where two models (possibly different sizes, same family) jointly generate rollouts with token-level interleaving. One model (primary) is always trainable; the other (tandem) can be frozen or trainable. This enables novel training paradigms like guided exploration, collaborative generation, and curriculum-based RL.

**Constraints from user**: Same architecture family but potentially different sizes (e.g., Llama-7B + Llama-1B). Configurable token selection strategies (per-token Bernoulli, per-chunk, alternating). Configurable loss scope (own tokens only vs all tokens). Support both GRPO and PPO. Must be scalable on many GPUs.

## Architecture Overview

**Key insight**: Token-level model switching is incompatible with vLLM/SGLang (they manage their own generation loops). We use a custom HuggingFace-style generation loop with KV caching, with both models FSDP-wrapped in the same worker process.

**Key insight**: No core algorithm changes needed. The existing loss functions all respect `response_mask`. By multiplying `response_mask * model_mask` before it enters the loss computation, we achieve masked loss without touching `core_algos.py`.

### File Layout

```
recipe/tandem/
    __init__.py
    main_tandem.py              # Entry point (Hydra + Ray TaskRunner)
    ray_trainer.py              # TandemTrainer extends RayPPOTrainer
    tandem_worker.py            # TandemActorRolloutRefWorker (FSDP, manages 2 models)
    tandem_rollout.py           # TandemRollout: generation with token interleaving + KV cache
    token_selection.py          # Pluggable token selection strategies
    config/
        tandem_trainer.yaml     # Hydra config
```

Zero modifications to core verl files.

---

## Component 1: Token Selection Strategies

**File**: `recipe/tandem/token_selection.py`

```python
class TokenSelectionStrategy(ABC):
    def select(self, batch_size, step, response_length, device) -> torch.BoolTensor:
        """Return (batch_size,) bool tensor. True = use primary model."""
    def reset(self):
        """Reset state between batches."""

class BernoulliStrategy(TokenSelectionStrategy):
    # Per-token independent coin flip with configurable p_primary

class ChunkStrategy(TokenSelectionStrategy):
    # Precompute random chunk assignments on first call
    # Chunks of configurable size assigned to primary/tandem

class AlternatingStrategy(TokenSelectionStrategy):
    # Strict alternation between models
```

Each strategy returns a `(batch_size,)` bool tensor per step (one token per sample per step). The full `model_mask` of shape `(batch_size, response_length)` is assembled step by step in the rollout loop.

---

## Component 2: Tandem Rollout Engine

**File**: `recipe/tandem/tandem_rollout.py`

Custom generation engine with two models and KV caching. Extends the pattern from `verl/workers/rollout/naive/naive_rollout.py` but adds:
- Dual model forwarding with `past_key_values` (KV cache)
- Token selection at each step via strategy
- Recording of log probs from both models for every generated token

### Generation Loop (pseudocode)

```python
@torch.no_grad()
def generate_sequences(self, prompts: DataProto) -> DataProto:
    # 1. Prefill: run full prompt through BOTH models to build KV caches
    primary_out = primary_model(input_ids, attn_mask, position_ids, use_cache=True)
    tandem_out = tandem_model(input_ids, attn_mask, position_ids, use_cache=True)
    primary_past = primary_out.past_key_values
    tandem_past = tandem_out.past_key_values

    for step in range(response_length):
        # 2. Get logits from both models (single token decode with KV cache)
        if step == 0:
            primary_logits = primary_out.logits[:, -1, :] / temperature
            tandem_logits = tandem_out.logits[:, -1, :] / temperature
        else:
            primary_step = primary_model(prev_token, past_key_values=primary_past, use_cache=True)
            tandem_step = tandem_model(prev_token, past_key_values=tandem_past, use_cache=True)
            primary_logits = primary_step.logits[:, -1, :] / temperature
            tandem_logits = tandem_step.logits[:, -1, :] / temperature
            primary_past = primary_step.past_key_values
            tandem_past = tandem_step.past_key_values

        # 3. Apply top-k/top-p filtering

        # 4. Token selection strategy
        use_primary = strategy.select(batch_size, step, response_length, device)  # (batch,)

        # 5. Sample from EACH model, then select based on mask
        primary_tokens = torch.multinomial(softmax(primary_logits), 1)
        tandem_tokens = torch.multinomial(softmax(tandem_logits), 1)
        selected = torch.where(use_primary.unsqueeze(-1), primary_tokens, tandem_tokens)

        # 6. Compute log probs of selected token under BOTH models
        primary_lp = log_softmax(primary_logits).gather(-1, selected).squeeze(-1)
        tandem_lp = log_softmax(tandem_logits).gather(-1, selected).squeeze(-1)

        # 7. Track EOS, update prev_token, advance position

    # Return DataProto with:
    #   prompts, responses, input_ids, attention_mask, position_ids (standard)
    #   primary_log_probs, tandem_log_probs, model_mask (tandem-specific)
```

### Output DataProto batch keys (in addition to standard):

| Key | Shape | Description |
|-----|-------|-------------|
| `model_mask` | (batch, response_len) | Float: 1.0 = primary, 0.0 = tandem |
| `primary_log_probs` | (batch, response_len) | Log prob of each token under primary |
| `tandem_log_probs` | (batch, response_len) | Log prob of each token under tandem |

### Reused utilities:
- `get_response_mask()` from `verl/utils/torch_functional.py:226` - for building attention mask over response tokens
- `logprobs_from_logits()` from `verl/utils/torch_functional.py:64` - or inline `F.log_softmax + gather` per step

---

## Component 3: Tandem Worker

**File**: `recipe/tandem/tandem_worker.py`

Extends the `ActorRolloutRefWorker` pattern from `verl/workers/fsdp_workers.py:134`. Manages two FSDP-wrapped models.

### Class: `TandemActorRolloutRefWorker(Worker)`

**`init_model()`** - dispatched `ONE_TO_ALL`:
1. Build primary model + optimizer using the same logic as `ActorRolloutRefWorker._build_model_optimizer()` (`fsdp_workers.py:269`)
2. Build tandem model:
   - If frozen: FSDP with `CPUOffload(offload_params=True)` (saves GPU mem)
   - If trainable: FSDP with optimizer (same as primary)
3. Wrap primary model with `DataParallelPPOActor` from `verl/workers/actor/dp_actor.py:49`
4. Build `TandemRollout` with both modules and token strategy
5. Initialize `FSDPCheckpointManager` for primary model

**`generate_sequences(prompts)`** - dispatched via `make_nd_compute_dataproto_dispatch_fn`:
1. Use `FSDP.summon_full_params()` on both models (matching `hf_rollout.py:110` pattern)
2. Call `self.tandem_rollout.generate_sequences(prompts)`
3. Move output to CPU, clear cache

**`compute_log_prob(data)`** - dispatched:
- Forward primary model through `DataParallelPPOActor.compute_log_prob()` (`dp_actor.py:336`)
- Returns `old_log_probs` and `entropys`

**`compute_ref_log_prob(data)`** - dispatched:
- Can use the tandem model as reference (frozen tandem = natural ref policy)
- Or use a separate initial checkpoint as reference

**`update_actor(data)`** - dispatched:
- Load primary model/optimizer to GPU (if offloaded)
- Call `DataParallelPPOActor.update_policy()` (`dp_actor.py:398`)
- Offload after update

**`update_tandem_actor(data)`** - dispatched (only if tandem trainable):
- Same pattern as `update_actor` but for tandem model

**`save_checkpoint` / `load_checkpoint`** - standard FSDP checkpoint for primary model

### Memory Management

| Phase | Primary Model | Tandem Model | Notes |
|-------|--------------|--------------|-------|
| Generation | `summon_full_params` | `summon_full_params` (CPU offload streams layer-by-layer) | Both need full params; tandem uses CPUOffload to save GPU mem |
| compute_log_prob | FSDP forward | Not needed | Only primary computes log probs |
| update_actor | FSDP + optimizer | Not needed | Can offload tandem entirely |
| update_tandem | Not needed | FSDP + optimizer | Only if tandem is trainable |

---

## Component 4: Tandem Trainer

**File**: `recipe/tandem/ray_trainer.py`

### Class: `TandemTrainer(RayPPOTrainer)`

Overrides `fit()` following the same pattern as GKD's `OnPolicyDistillTrainer` in `recipe/gkd/ray_trainer.py:110`.

### Training loop (differs from standard PPO at marked points):

```
for batch in dataloader:
    1. generate_sequences()       # TANDEM: uses TandemRollout, returns model_mask
    2. compute_response_mask()    # Standard
    3. compute_reward()           # Standard (sequence-level rewards)
    4. compute_old_log_probs()    # Standard (recompute primary model's log probs)
    5. compute_ref_log_probs()    # Optional: can use tandem model as ref
    6. compute_values()           # Standard (if using critic/GAE)
    7. apply_kl_penalty()         # Standard (if enabled)
    8. _apply_tandem_mask()       # TANDEM: modify response_mask based on loss_scope
    9. compute_advantage()        # Standard (uses modified response_mask)
   10. update_critic()            # Standard
   11. update_actor()             # Standard (primary model, masked loss via response_mask)
   12. update_tandem_actor()      # TANDEM: optional, for trainable tandem model
   13. log tandem metrics         # TANDEM: primary/tandem token fractions, KL divergence
```

### Key method: `_apply_tandem_mask(batch)`

```python
def _apply_tandem_mask(self, batch):
    if self.loss_scope == "own_tokens":
        # Save original mask for tandem update
        batch.batch["response_mask_original"] = batch.batch["response_mask"].clone()
        # Primary only trains on its own tokens
        batch.batch["response_mask"] = batch.batch["response_mask"] * batch.batch["model_mask"]
    # If "all_tokens": no modification needed
    return batch
```

This is the critical integration point. By modifying `response_mask` before it flows into `compute_advantage()` and `update_policy()`, the existing loss functions (`agg_loss()` at `core_algos.py:1004`) automatically zero out gradients for tandem-generated tokens.

### Tandem model update (if trainable):

When updating the tandem model, we:
1. Set `old_log_probs = tandem_log_probs` (from rollout)
2. If `loss_scope == "own_tokens"`: set `response_mask = response_mask_original * (1 - model_mask)`
3. Call `actor_rollout_wg.update_tandem_actor(tandem_batch)`

### Tandem-specific metrics:
- `tandem/primary_token_fraction`: fraction of response tokens from primary
- `tandem/tandem_token_fraction`: fraction from tandem
- `tandem/kl_primary_tandem`: KL divergence between the two models' distributions

---

## Component 5: Entry Point

**File**: `recipe/tandem/main_tandem.py`

Follows the pattern from `recipe/gkd/main_gkd.py`:

```python
@hydra.main(config_path="config", config_name="tandem_trainer")
def main(config):
    run_tandem(config)

@ray.remote(num_cpus=1)
class TaskRunner:
    def run(self, config):
        # Import TandemActorRolloutRefWorker
        # Role mapping: Role.ActorRollout -> TandemActorRolloutRefWorker
        # Optionally add CriticWorker (for PPO/GAE)
        # Resource pool: single "global_pool" with all GPUs
        # Create TandemTrainer, init_workers(), fit()
```

Reuses from verl core:
- `ResourcePoolManager` from `ray_trainer.py:70`
- `RayWorkerGroup` from `verl/single_controller/ray/base.py`
- `create_colocated_worker_cls` for co-locating actor+critic
- `RLHFDataset`, `collate_fn` from `verl/utils/dataset/rl_dataset.py`
- `create_rl_dataset`, `create_rl_sampler` from `verl/trainer/main_ppo.py`

---

## Component 6: Config

**File**: `recipe/tandem/config/tandem_trainer.yaml`

Extends the standard PPO config with a `tandem` section under `actor_rollout_ref`:

```yaml
actor_rollout_ref:
  hybrid_engine: true
  model:
    path: /path/to/primary/model
  rollout:
    name: tandem
    mode: sync
    temperature: 1.0
    response_length: ${data.max_response_length}
    do_sample: true
    top_k: 0
    top_p: 1.0

  tandem:
    model_path: /path/to/tandem/model    # null = same as primary
    trainable: false
    strategy: bernoulli                   # bernoulli | chunk | alternating
    strategy_kwargs:
      p_primary: 0.5                      # for bernoulli: P(primary)
      # chunk_size: 8                     # for chunk strategy
    loss_scope: own_tokens                # own_tokens | all_tokens
    fsdp_config:
      param_offload: true                 # CPU offload for frozen tandem
    optim:                                # only if trainable: true
      lr: 1e-6
      weight_decay: 0.01

algorithm:
  adv_estimator: grpo                     # works with grpo, gae (PPO), reinforce++, etc.
```

---

## Implementation Order

1. **`token_selection.py`** - Standalone, no dependencies. ~80 lines.
2. **`tandem_rollout.py`** - Depends on token_selection. Core generation engine. ~200 lines.
3. **`tandem_worker.py`** - Depends on tandem_rollout. FSDP model management. ~350 lines.
4. **`ray_trainer.py`** - Depends on tandem_worker. Training loop. ~300 lines.
5. **`main_tandem.py`** - Entry point. ~120 lines.
6. **`config/tandem_trainer.yaml`** - Config. ~80 lines.
7. **`__init__.py`** - Empty init files.

---

## Verification Plan

### Unit tests (can run without multi-GPU):
1. **Token selection**: Verify each strategy produces correct mask shapes and distributions
2. **Tandem rollout**: Load two small HuggingFace models (e.g., `gpt2`), verify:
   - Output shapes are correct
   - `model_mask` sums match expected proportions
   - `primary_log_probs` and `tandem_log_probs` are valid log probs
   - KV caching produces same results as without caching

### Integration test (requires GPUs):
1. Run `python -m recipe.tandem.main_tandem` with two small models on 2-4 GPUs
2. Verify: training loop completes, loss decreases, metrics are logged
3. Compare with standard PPO on same task to ensure no regressions

### Scalability test:
1. Run with Llama-7B + Llama-1B on 8 GPUs
2. Profile memory usage (should fit in 80GB per GPU)
3. Measure tokens/sec throughput vs standard single-model PPO

### Key invariants to verify:
- When `loss_scope=own_tokens`, gradients are zero for tandem-generated tokens
- When `loss_scope=all_tokens`, behavior matches standard PPO (if strategy always selects primary)
- When `strategy=bernoulli, p_primary=1.0`, output should match standard single-model rollout
