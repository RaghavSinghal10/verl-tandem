import torch
from codetiming import Timer
from omegaconf import OmegaConf, open_dict

from verl import DataProto
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import get_device_id, get_torch_device
from verl.utils.flops_counter import FlopsCounter
from verl.utils.fsdp_utils import load_fsdp_model_to_gpu, load_fsdp_optimizer, offload_fsdp_model_to_cpu, offload_fsdp_optimizer
from verl.workers.actor import DataParallelPPOActor
from verl.workers.fsdp_workers import AsyncActorRolloutRefWorker

from recipe.tandem.token_selection import build_strategy


class InferenceBackedTandemActorRolloutRefWorker(AsyncActorRolloutRefWorker):
    """Tandem worker that uses async inference rollout (e.g. vLLM) for generation."""

    def __init__(self, config, role: str, **kwargs):
        super().__init__(config=config, role=role, **kwargs)
        tandem_cfg = config.get("tandem", OmegaConf.create({}))
        self.tandem_config = OmegaConf.to_container(tandem_cfg, resolve=True)
        self.tandem_trainable = bool(self.tandem_config.get("trainable", False))
        self.tandem_model_path = self.tandem_config.get("model_path", None)
        self._strategy = build_strategy(
            self.tandem_config.get("strategy", "bernoulli"),
            **self.tandem_config.get("strategy_kwargs", {}),
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        super().init_model()

        # Build tandem policy (frozen or trainable) for log-prob annotation/update.
        tandem_path = self.tandem_model_path or self.config.model.path
        tandem_role = "actor" if self.tandem_trainable else "ref"
        tandem_fsdp_cfg = self.tandem_config.get("fsdp_config", {})
        tandem_optim_cfg = None
        if self.tandem_trainable:
            tandem_optim_cfg = self.tandem_config.get("optim", None)
            if tandem_optim_cfg is None:
                tandem_optim_cfg = self.config.actor.optim
            else:
                tandem_optim_cfg = OmegaConf.create(tandem_optim_cfg)

        # _build_model_optimizer mutates tokenizer/processor on self; preserve primary references.
        primary_tokenizer = self.tokenizer
        primary_processor = self.processor
        primary_generation_config = self.generation_config

        if tandem_optim_cfg is not None:
            with open_dict(tandem_optim_cfg):
                tandem_optim_cfg.total_training_steps = self.config.actor.optim.total_training_steps

        tandem_fsdp_dict = OmegaConf.to_container(self.config.actor.fsdp_config, resolve=True)
        tandem_fsdp_dict.update(tandem_fsdp_cfg)
        tandem_fsdp_config = omega_conf_to_dataclass(OmegaConf.create(tandem_fsdp_dict))

        (
            self.tandem_module_fsdp,
            self.tandem_optimizer,
            self.tandem_lr_scheduler,
            tandem_model_config,
        ) = self._build_model_optimizer(
            model_path=tandem_path,
            fsdp_config=tandem_fsdp_config,
            optim_config=tandem_optim_cfg,
            override_model_config=OmegaConf.to_container(OmegaConf.create(self.config.model.get("override_config", {}))),
            use_remove_padding=self.config.model.get("use_remove_padding", False),
            use_fused_kernels=self.config.model.get("use_fused_kernels", False),
            enable_gradient_checkpointing=False,
            trust_remote_code=self.config.model.get("trust_remote_code", False),
            use_liger=self.config.model.get("use_liger", False),
            role=tandem_role,
        )
        self.tokenizer = primary_tokenizer
        self.processor = primary_processor
        self.generation_config = primary_generation_config

        tandem_actor_cfg = omega_conf_to_dataclass(OmegaConf.create(self.tandem_config.get("actor", self.config.actor)))
        self.tandem_actor = DataParallelPPOActor(
            config=tandem_actor_cfg,
            actor_module=self.tandem_module_fsdp,
            actor_optimizer=self.tandem_optimizer if self.tandem_trainable else None,
        )
        self.tandem_flops_counter = FlopsCounter(tandem_model_config)

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def annotate_tandem_rollout(self, data: DataProto):
        """Attach model_mask and tandem_log_probs to rollout output."""
        responses = data.batch["responses"]
        batch_size, response_length = responses.shape

        self._strategy.reset()
        model_mask = []
        for step in range(response_length):
            step_mask = self._strategy.select(batch_size, step, response_length, responses.device)
            model_mask.append(step_mask.float())
        model_mask = torch.stack(model_mask, dim=1)

        data.meta_info["micro_batch_size"] = self.config.rollout.log_prob_micro_batch_size_per_gpu
        data.meta_info["max_token_len"] = self.config.rollout.log_prob_max_token_len_per_gpu
        data.meta_info["use_dynamic_bsz"] = self.config.rollout.log_prob_use_dynamic_bsz
        data.meta_info["temperature"] = self.config.rollout.temperature
        data = data.to("cpu")
        tandem_log_probs, _ = self.tandem_actor.compute_log_prob(data=data, calculate_entropy=False)
        mutable_batch = data.batch.clone()
        mutable_batch["model_mask"] = model_mask
        mutable_batch["tandem_log_probs"] = tandem_log_probs
        data.batch = mutable_batch
        return data.to("cpu")

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    def update_tandem_actor(self, data: DataProto):
        assert self.tandem_trainable, "Tandem model is frozen, cannot update"

        load_fsdp_model = self.tandem_config.get("fsdp_config", {}).get("param_offload", False)
        load_fsdp_opt = self.tandem_config.get("fsdp_config", {}).get("optimizer_offload", False)
        if load_fsdp_model:
            load_fsdp_model_to_gpu(self.tandem_module_fsdp)
        if load_fsdp_opt and self.tandem_optimizer is not None:
            load_fsdp_optimizer(optimizer=self.tandem_optimizer, device_id=get_device_id())

        data = data.to("cpu")
        with Timer(name="update_tandem_policy", logger=None) as timer:
            metrics = self.tandem_actor.update_policy(data=data)
        delta_time = timer.last
        global_num_tokens = data.meta_info.get("global_token_num", [0])
        estimated_flops, promised_flops = self.tandem_flops_counter.estimate_flops(global_num_tokens, delta_time)
        metrics["perf/mfu/actor"] = estimated_flops * self.config.actor.ppo_epochs / promised_flops / self.world_size
        metrics["perf/max_memory_allocated_gb"] = get_torch_device().max_memory_allocated() / (1024**3)
        metrics["perf/max_memory_reserved_gb"] = get_torch_device().max_memory_reserved() / (1024**3)

        if self.tandem_lr_scheduler is not None:
            lr = self.tandem_lr_scheduler.get_last_lr()[0]
            metrics["actor/lr"] = lr.item() if torch.is_tensor(lr) else lr
            self.tandem_lr_scheduler.step()

        if load_fsdp_model:
            offload_fsdp_model_to_cpu(self.tandem_module_fsdp)
        if load_fsdp_opt and self.tandem_optimizer is not None:
            offload_fsdp_optimizer(optimizer=self.tandem_optimizer)

        return DataProto(meta_info={"metrics": metrics}).to("cpu")
