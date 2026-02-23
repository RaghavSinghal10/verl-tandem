# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP Worker that manages two models for tandem training.

Extends the ActorRolloutRefWorker pattern from verl/workers/fsdp_workers.py
to manage a primary model (always trainable) and a tandem model (optionally
trainable or frozen). Uses TandemRollout for token-interleaved generation.
"""

import contextlib
import datetime
import logging
import os
import warnings

import psutil
import torch
import torch.distributed
import torch.distributed as dist
from codetiming import Timer
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import CPUOffload, FullyShardedDataParallel as FSDP, MixedPrecision

from verl import DataProto
from verl.models.transformers.monkey_patch import apply_monkey_patch
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils import hf_processor, hf_tokenizer
from verl.utils.checkpoint.fsdp_checkpoint_manager import FSDPCheckpointManager
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import get_device_id, get_device_name, get_nccl_backend, get_torch_device
from verl.utils.flops_counter import FlopsCounter
from verl.utils.fs import copy_to_local
from verl.utils.fsdp_utils import (
    get_fsdp_wrap_policy,
    get_init_weight_context_manager,
    init_fn,
    load_fsdp_model_to_gpu,
    load_fsdp_optimizer,
    offload_fsdp_model_to_cpu,
    offload_fsdp_optimizer,
)
from verl.utils.import_utils import import_external_libs
from verl.utils.model import print_model_size, update_model_config
from verl.utils.profiler import log_gpu_memory_usage
from verl.utils.torch_dtypes import PrecisionType
from verl.workers.actor.dp_actor import DataParallelPPOActor
from verl.workers.config import FSDPEngineConfig
from verl.workers.config.optimizer import build_optimizer
from verl.workers.fsdp_workers import create_device_mesh, get_sharding_strategy

from recipe.tandem.tandem_rollout import TandemRollout
from recipe.tandem.token_selection import build_strategy

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

device_name = get_device_name()

__all__ = ["TandemActorRolloutRefWorker"]


class TandemActorRolloutRefWorker(Worker):
    """FSDP Worker managing two models for tandem training.

    Manages:
    - primary model: always trainable, FSDP-wrapped with optimizer
    - tandem model: optionally trainable, FSDP-wrapped (CPU offload when frozen)
    - TandemRollout: custom generation engine for token-level interleaving
    """

    def __init__(self, config: DictConfig, role: str, **kwargs):
        Worker.__init__(self)
        self.config = config

        # Initialize distributed
        if not torch.distributed.is_initialized():
            rank = int(os.environ.get("RANK", 0))
            world_size = int(os.environ.get("WORLD_SIZE", 1))
            torch.distributed.init_process_group(
                backend=f"cpu:gloo,{get_device_name()}:{get_nccl_backend()}",
                rank=rank,
                world_size=world_size,
                timeout=datetime.timedelta(seconds=config.get("nccl_timeout", 600)),
                init_method=os.environ.get("DIST_INIT_METHOD", None),
            )

        # Build device mesh for FSDP
        world_size = torch.distributed.get_world_size()
        fsdp_size = self.config.actor.fsdp_config.get("fsdp_size", -1)
        self.device_mesh = create_device_mesh(world_size=world_size, fsdp_size=fsdp_size)

        # Register dispatch for data parallelism
        self._register_dispatch_collect_info("actor", dp_rank=self.rank, is_collect=True)

        self.role = role

        # Tandem-specific config
        self.tandem_config = OmegaConf.to_container(config.get("tandem", OmegaConf.create({})), resolve=True)
        self.tandem_trainable = self.tandem_config.get("trainable", False)
        self.tandem_model_path = self.tandem_config.get("model_path", None)

        # Offload settings for primary model
        self._is_offload_param = self.config.actor.fsdp_config.get("param_offload", False)
        self._is_offload_optimizer = self.config.actor.fsdp_config.get("optimizer_offload", False)

        # Normalize mini-batch sizes
        self.config.actor.ppo_mini_batch_size *= self.config.rollout.get("n", 1)
        self.config.actor.ppo_mini_batch_size //= self.device_mesh.size()
        assert self.config.actor.ppo_mini_batch_size > 0

        if self.config.actor.get("ppo_micro_batch_size") is not None:
            self.config.actor.ppo_micro_batch_size //= self.device_mesh.size()
            self.config.actor.ppo_micro_batch_size_per_gpu = self.config.actor.ppo_micro_batch_size

        if self.config.actor.get("ppo_micro_batch_size_per_gpu") is not None:
            assert self.config.actor.ppo_mini_batch_size % self.config.actor.ppo_micro_batch_size_per_gpu == 0

        # Normalize rollout config
        if self.config.rollout.get("log_prob_micro_batch_size") is not None:
            self.config.rollout.log_prob_micro_batch_size //= self.device_mesh.size()
            self.config.rollout.log_prob_micro_batch_size_per_gpu = self.config.rollout.log_prob_micro_batch_size

    def _build_model_and_optimizer(self, model_path, fsdp_config_dict, optim_config, role="actor",
                                   override_model_config=None, trust_remote_code=False,
                                   enable_gradient_checkpointing=False):
        """Build a HuggingFace model, wrap in FSDP, and optionally create optimizer.

        Follows the pattern from ActorRolloutRefWorker._build_model_optimizer
        in verl/workers/fsdp_workers.py.

        Args:
            model_path: Path to pretrained model.
            fsdp_config_dict: FSDP config as dict (param_offload, dtype, etc).
            optim_config: Optimizer config. None for frozen models.
            role: "actor" (trainable) or "ref" (frozen with CPU offload).
            override_model_config: Dict to override model config fields.
            trust_remote_code: Whether to trust remote code in HF model.
            enable_gradient_checkpointing: Enable gradient checkpointing.

        Returns:
            Tuple of (fsdp_model, optimizer, lr_scheduler, model_config).
        """
        from transformers import AutoConfig, AutoModelForCausalLM
        from verl.utils.model import get_generation_config

        override_model_config = override_model_config or {}

        log_gpu_memory_usage(f"Before init {role} from HF AutoModel", logger=logger)
        local_path = copy_to_local(model_path, use_shm=self.config.model.get("use_shm", False))

        # Load tokenizer (only set on self for the primary model)
        tokenizer = hf_tokenizer(local_path, trust_remote_code=trust_remote_code)
        processor = hf_processor(local_path, trust_remote_code=trust_remote_code)

        # Determine dtype
        torch_dtype = fsdp_config_dict.get("model_dtype", None)
        if torch_dtype is None:
            # Prefer bf16 for both train and rollout paths by default.
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = PrecisionType.to_dtype(torch_dtype)

        # Load model config
        attn_implementation = override_model_config.get("attn_implementation", "flash_attention_2")
        model_config = AutoConfig.from_pretrained(
            local_path, trust_remote_code=trust_remote_code, attn_implementation=attn_implementation
        )

        # Apply overrides
        override_kwargs = {
            "bos_token_id": tokenizer.bos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
        }
        override_kwargs.update(override_model_config)
        update_model_config(model_config, override_config_kwargs=override_kwargs)

        # Build model
        init_context = get_init_weight_context_manager(
            use_meta_tensor=not model_config.tie_word_embeddings, mesh=self.device_mesh
        )

        with init_context(), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            actor_module = AutoModelForCausalLM.from_pretrained(
                pretrained_model_name_or_path=local_path,
                torch_dtype=torch_dtype,
                config=model_config,
                trust_remote_code=trust_remote_code,
                attn_implementation=attn_implementation,
            )

            apply_monkey_patch(model=actor_module)
            actor_module.to(torch_dtype)

            if enable_gradient_checkpointing and role == "actor":
                actor_module.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        torch.distributed.barrier()
        if self.rank == 0:
            print_model_size(actor_module)

        log_gpu_memory_usage(f"After init {role} from HF AutoModel", logger=logger)

        # FSDP wrapping
        fsdp_dtype = fsdp_config_dict.get("dtype", "bf16")
        param_dtype = PrecisionType.to_dtype(fsdp_dtype)
        reduce_dtype = torch.float32
        buffer_dtype = torch.float32
        mixed_precision = MixedPrecision(param_dtype=param_dtype, reduce_dtype=reduce_dtype, buffer_dtype=buffer_dtype)

        auto_wrap_policy = get_fsdp_wrap_policy(module=actor_module, config=fsdp_config_dict.get("wrap_policy", None))

        fsdp_mesh = self.device_mesh
        sharding_strategy = get_sharding_strategy(fsdp_mesh)

        # Frozen models use CPU offload to save GPU memory
        cpu_offload = None if role == "actor" else CPUOffload(offload_params=True)

        actor_module_fsdp = FSDP(
            actor_module,
            cpu_offload=cpu_offload,
            param_init_fn=init_fn,
            auto_wrap_policy=auto_wrap_policy,
            device_id=get_device_id(),
            sharding_strategy=sharding_strategy,
            mixed_precision=mixed_precision,
            sync_module_states=True,
            device_mesh=self.device_mesh,
            use_orig_params=fsdp_config_dict.get("use_orig_params", False),
            forward_prefetch=fsdp_config_dict.get("forward_prefetch", False),
        )

        log_gpu_memory_usage(f"After {role} FSDP init", logger=logger)

        # Optimizer and LR scheduler (only for trainable models)
        actor_optimizer = None
        actor_lr_scheduler = None
        if role == "actor" and optim_config is not None:
            from verl.utils.torch_functional import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

            actor_optimizer = build_optimizer(actor_module_fsdp.parameters(), optim_config)

            total_steps = optim_config.get("total_training_steps", 0)
            num_warmup_steps = int(optim_config.get("lr_warmup_steps", -1))
            lr_scheduler_type = optim_config.get("lr_scheduler_type", "constant")
            min_lr_ratio = optim_config.get("min_lr_ratio", 0.0)

            if num_warmup_steps < 0:
                num_warmup_steps_ratio = optim_config.get("lr_warmup_steps_ratio", 0.0)
                num_warmup_steps = int(num_warmup_steps_ratio * total_steps)

            if lr_scheduler_type == "cosine":
                actor_lr_scheduler = get_cosine_schedule_with_warmup(
                    optimizer=actor_optimizer,
                    num_warmup_steps=num_warmup_steps,
                    num_training_steps=total_steps,
                    min_lr_ratio=min_lr_ratio,
                )
            else:
                actor_lr_scheduler = get_constant_schedule_with_warmup(
                    optimizer=actor_optimizer, num_warmup_steps=num_warmup_steps
                )

            log_gpu_memory_usage(f"After {role} optimizer init", logger=logger)

        generation_config = get_generation_config(local_path, trust_remote_code=trust_remote_code)

        return actor_module_fsdp, actor_optimizer, actor_lr_scheduler, model_config, tokenizer, processor, generation_config

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        """Initialize both primary and tandem models."""
        import_external_libs(self.config.model.get("external_lib", None))

        override_model_config = OmegaConf.to_container(
            OmegaConf.create(self.config.model.get("override_config", {})), resolve=True
        )
        trust_remote_code = self.config.model.get("trust_remote_code", False)

        # === Build PRIMARY model (always trainable) ===
        primary_fsdp_config = OmegaConf.to_container(self.config.actor.fsdp_config, resolve=True)
        primary_optim_config = omega_conf_to_dataclass(self.config.actor.optim)

        (
            self.primary_module_fsdp,
            self.primary_optimizer,
            self.primary_lr_scheduler,
            self.primary_model_config,
            self.tokenizer,
            self.processor,
            self.generation_config,
        ) = self._build_model_and_optimizer(
            model_path=self.config.model.path,
            fsdp_config_dict=primary_fsdp_config,
            optim_config=primary_optim_config,
            role="actor",
            override_model_config=override_model_config,
            trust_remote_code=trust_remote_code,
            enable_gradient_checkpointing=self.config.model.get("enable_gradient_checkpointing", False),
        )

        # Wrap primary model with PPO actor
        actor_cfg = omega_conf_to_dataclass(self.config.actor)
        self.primary_actor = DataParallelPPOActor(
            config=actor_cfg, actor_module=self.primary_module_fsdp, actor_optimizer=self.primary_optimizer
        )

        # === Build TANDEM model ===
        tandem_path = self.tandem_model_path or self.config.model.path
        tandem_fsdp_config = self.tandem_config.get("fsdp_config", primary_fsdp_config)
        tandem_role = "actor" if self.tandem_trainable else "ref"

        if self.tandem_trainable:
            tandem_optim_cfg = self.tandem_config.get("optim", None)
            tandem_optim_config = (
                omega_conf_to_dataclass(self.config.actor.optim)
                if tandem_optim_cfg is None
                else omega_conf_to_dataclass(OmegaConf.create(tandem_optim_cfg))
            )
        else:
            tandem_optim_config = None

        (
            self.tandem_module_fsdp,
            self.tandem_optimizer,
            self.tandem_lr_scheduler,
            _tandem_model_config,
            _tandem_tokenizer,
            _,
            _,
        ) = self._build_model_and_optimizer(
            model_path=tandem_path,
            fsdp_config_dict=tandem_fsdp_config,
            optim_config=tandem_optim_config,
            role=tandem_role,
            override_model_config=override_model_config,
            trust_remote_code=trust_remote_code,
        )

        # Wrap tandem with PPO actor (if trainable, for update_policy; always needed for compute_log_prob)
        tandem_actor_cfg = omega_conf_to_dataclass(self.tandem_config.get("actor", self.config.actor))
        self.tandem_actor = DataParallelPPOActor(
            config=tandem_actor_cfg,
            actor_module=self.tandem_module_fsdp,
            actor_optimizer=self.tandem_optimizer if self.tandem_trainable else None,
        )

        # === Build TandemRollout ===
        strategy_name = self.tandem_config.get("strategy", "bernoulli")
        strategy_kwargs = self.tandem_config.get("strategy_kwargs", {})
        strategy = build_strategy(strategy_name, **strategy_kwargs)

        rollout_config = omega_conf_to_dataclass(self.config.rollout)
        self.tandem_rollout = TandemRollout(
            primary_module=self.primary_module_fsdp,
            tandem_module=self.tandem_module_fsdp,
            strategy=strategy,
            config=rollout_config,
        )

        # Checkpoint manager for primary model
        self.flops_counter = FlopsCounter(self.primary_model_config)
        self.checkpoint_manager = FSDPCheckpointManager(
            model=self.primary_module_fsdp,
            optimizer=self.primary_optimizer,
            lr_scheduler=self.primary_lr_scheduler,
            processing_class=self.processor if self.processor is not None else self.tokenizer,
            checkpoint_config=self.config.actor.get("checkpoint", OmegaConf.create({})),
        )

        if self.rank == 0:
            print(f"[TandemWorker] Primary model loaded from: {self.config.model.path}")
            print(f"[TandemWorker] Tandem model loaded from: {tandem_path}")
            print(f"[TandemWorker] Tandem trainable: {self.tandem_trainable}")
            print(f"[TandemWorker] Strategy: {strategy_name} {strategy_kwargs}")
            print(f"[TandemWorker] Loss scope: {self.tandem_config.get('loss_scope', 'own_tokens')}")

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def generate_sequences(self, prompts: DataProto):
        """Generate tandem sequences using both models with token interleaving."""
        prompts = prompts.to(get_device_id())

        meta_info = {
            "eos_token_id": self.generation_config.eos_token_id if self.generation_config else self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        prompts.meta_info.update(meta_info)

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.primary_module_fsdp)

        # Keep parameters sharded during generation to avoid FSDP full-param
        # unshard assertions when both models are active in multi-GPU setups.
        primary_ctx = contextlib.nullcontext()
        tandem_ctx = contextlib.nullcontext()

        with primary_ctx, tandem_ctx, torch.autocast(device_type=get_device_name(), dtype=torch.bfloat16):
            output = self.tandem_rollout.generate_sequences(prompts=prompts)

        output.meta_info.setdefault("timing", {})
        output = output.to("cpu")
        get_torch_device().empty_cache()

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.primary_module_fsdp)

        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def compute_log_prob(self, data: DataProto):
        """Compute log probs and entropy for the primary model."""
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.primary_module_fsdp)

        data.meta_info["micro_batch_size"] = self.config.rollout.get("log_prob_micro_batch_size_per_gpu", None)
        data.meta_info["max_token_len"] = self.config.rollout.get("log_prob_max_token_len_per_gpu", None)
        data.meta_info["use_dynamic_bsz"] = self.config.rollout.get("log_prob_use_dynamic_bsz", False)
        data.meta_info["temperature"] = self.config.rollout.temperature

        output, entropys = self.primary_actor.compute_log_prob(data=data, calculate_entropy=True)
        output = DataProto.from_dict(
            tensors={"old_log_probs": output, "entropys": entropys},
            meta_info={"temperature": self.config.rollout.temperature},
        )
        output = output.to("cpu")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.primary_module_fsdp)
            log_gpu_memory_usage("After offload primary model during compute_log_prob", logger=logger)

        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def compute_ref_log_prob(self, data: DataProto):
        """Compute reference log probs using the tandem model."""
        data.meta_info["micro_batch_size"] = self.config.rollout.get("log_prob_micro_batch_size_per_gpu", None)
        data.meta_info["max_token_len"] = self.config.rollout.get("log_prob_max_token_len_per_gpu", None)
        data.meta_info["use_dynamic_bsz"] = self.config.rollout.get("log_prob_use_dynamic_bsz", False)
        data.meta_info["temperature"] = self.config.rollout.temperature

        data = data.to("cpu")
        output, _ = self.tandem_actor.compute_log_prob(data=data, calculate_entropy=False)
        output = DataProto.from_dict(tensors={"ref_log_prob": output})
        output = output.to("cpu")

        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_actor(self, data: DataProto):
        """Update the primary model with PPO."""
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.primary_module_fsdp)
        if self._is_offload_optimizer:
            load_fsdp_optimizer(optimizer=self.primary_optimizer, device_id=get_device_id())

        data = data.to("cpu")  # data moves to device in micro-batches inside update_policy

        with Timer(name="update_policy", logger=None) as timer:
            metrics = self.primary_actor.update_policy(data=data)
        delta_time = timer.last
        global_num_tokens = data.meta_info.get("global_token_num", [0])
        estimated_flops, promised_flops = self.flops_counter.estimate_flops(global_num_tokens, delta_time)
        metrics["perf/mfu/actor"] = (
            estimated_flops * self.config.actor.ppo_epochs / promised_flops / self.world_size
        )
        metrics["perf/max_memory_allocated_gb"] = get_torch_device().max_memory_allocated() / (1024**3)
        metrics["perf/max_memory_reserved_gb"] = get_torch_device().max_memory_reserved() / (1024**3)

        lr = self.primary_lr_scheduler.get_last_lr()[0]
        metrics["actor/lr"] = lr.item() if torch.is_tensor(lr) else lr
        self.primary_lr_scheduler.step()

        output = DataProto(meta_info={"metrics": metrics})
        output = output.to("cpu")

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.primary_module_fsdp)
            log_gpu_memory_usage("After offload primary model during update_actor", logger=logger)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(optimizer=self.primary_optimizer)

        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_tandem_actor(self, data: DataProto):
        """Update the tandem model (only if trainable)."""
        assert self.tandem_trainable, "Tandem model is frozen, cannot update"

        data = data.to("cpu")

        with Timer(name="update_tandem_policy", logger=None) as timer:
            metrics = self.tandem_actor.update_policy(data=data)

        if self.tandem_lr_scheduler is not None:
            self.tandem_lr_scheduler.step()

        output = DataProto(meta_info={"metrics": metrics})
        output = output.to("cpu")
        return output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        """Save primary model checkpoint."""
        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.primary_module_fsdp)

        self.checkpoint_manager.save_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, global_step=global_step, max_ckpt_to_keep=max_ckpt_to_keep
        )
        dist.barrier()

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.primary_module_fsdp)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        """Load primary model checkpoint."""
        if local_path is None:
            if self._is_offload_param:
                offload_fsdp_model_to_cpu(self.primary_module_fsdp)
            if self._is_offload_optimizer:
                offload_fsdp_optimizer(self.primary_optimizer)
            return

        if self._is_offload_param:
            load_fsdp_model_to_gpu(self.primary_module_fsdp)

        self.checkpoint_manager.load_checkpoint(
            local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load
        )

        if self._is_offload_param:
            offload_fsdp_model_to_cpu(self.primary_module_fsdp)
        if self._is_offload_optimizer:
            offload_fsdp_optimizer(self.primary_optimizer)
