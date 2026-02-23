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
"""Tandem trainer built on top of the standard RayPPOTrainer."""

from __future__ import annotations

from verl import DataProto
from verl.trainer.ppo.ray_trainer import RayPPOTrainer


class TandemTrainer(RayPPOTrainer):
    """PPO trainer with tandem-specific response masking and optional tandem updates."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tandem_cfg = self.config.actor_rollout_ref.get("tandem", {})
        self.tandem_trainable = bool(tandem_cfg.get("trainable", False))
        self.loss_scope = str(tandem_cfg.get("loss_scope", "own_tokens"))
        if self.loss_scope not in {"own_tokens", "all_tokens"}:
            raise ValueError(f"Invalid tandem.loss_scope={self.loss_scope}, expected one of: own_tokens, all_tokens")

    def fit(self):
        # We patch response mask computation for the primary update path only.
        # This keeps core PPO loss logic unchanged while enabling masked tandem loss.
        from verl.trainer.ppo import ray_trainer as ppo_ray_trainer

        original_compute_response_mask = ppo_ray_trainer.compute_response_mask

        def _tandem_compute_response_mask(data: DataProto):
            mask = original_compute_response_mask(data)
            if self.loss_scope == "own_tokens" and "model_mask" in data.batch.keys():
                data.batch["response_mask_original"] = mask.clone()
                return mask * data.batch["model_mask"].to(mask.dtype)
            return mask

        original_async_generate = None
        wrapped_async_generate = None
        if getattr(self, "async_rollout_mode", False) and hasattr(self, "async_rollout_manager"):
            original_async_generate = self.async_rollout_manager.generate_sequences

            def _tandem_async_generate_sequences(data: DataProto):
                from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

                output = original_async_generate(data)
                if hasattr(self.actor_rollout_wg, "annotate_tandem_rollout"):
                    padded_output, pad_size = pad_dataproto_to_divisor(output, self.actor_rollout_wg.world_size)
                    padded_output = self.actor_rollout_wg.annotate_tandem_rollout(padded_output)
                    output = unpad_dataproto(padded_output, pad_size=pad_size)
                return output

            wrapped_async_generate = _tandem_async_generate_sequences

        ppo_ray_trainer.compute_response_mask = _tandem_compute_response_mask
        if wrapped_async_generate is not None:
            self.async_rollout_manager.generate_sequences = wrapped_async_generate
        try:
            return super().fit()
        finally:
            ppo_ray_trainer.compute_response_mask = original_compute_response_mask
            if original_async_generate is not None:
                self.async_rollout_manager.generate_sequences = original_async_generate

    def _update_actor(self, batch: DataProto) -> DataProto:
        actor_output = super()._update_actor(batch)
        actor_metrics = actor_output.meta_info.setdefault("metrics", {})

        # Always log tandem token usage when available.
        if "model_mask" in batch.batch:
            model_mask = batch.batch["model_mask"].float()
            primary_frac = model_mask.mean().item()
            tandem_frac = 1.0 - primary_frac
            actor_metrics["tandem/primary_token_fraction"] = primary_frac
            actor_metrics["tandem/tandem_token_fraction"] = tandem_frac

        if not self.tandem_trainable:
            return actor_output

        if "tandem_log_probs" not in batch.batch or "model_mask" not in batch.batch:
            return actor_output

        original_old_log_probs = batch.batch["old_log_probs"]
        original_response_mask = batch.batch["response_mask"]

        response_length = batch.batch["responses"].size(1)
        full_response_mask = batch.batch["attention_mask"][:, -response_length:].to(original_response_mask.dtype)
        if self.loss_scope == "own_tokens":
            tandem_response_mask = full_response_mask * (1.0 - batch.batch["model_mask"])
        else:
            tandem_response_mask = full_response_mask

        # Reuse the same PPO update path while swapping old_log_probs/mask for tandem model.
        batch.batch["old_log_probs"] = batch.batch["tandem_log_probs"]
        batch.batch["response_mask"] = tandem_response_mask
        try:
            tandem_output = self.actor_rollout_wg.update_tandem_actor(batch)
        finally:
            batch.batch["old_log_probs"] = original_old_log_probs
            batch.batch["response_mask"] = original_response_mask

        tandem_metrics = tandem_output.meta_info.get("metrics", {})
        for key, value in tandem_metrics.items():
            actor_metrics[f"tandem_actor/{key}"] = value
        return actor_output
