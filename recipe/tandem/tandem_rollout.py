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
Tandem rollout engine: token-by-token generation with two models.

At each generation step:
1. Forward BOTH models to get logits (using KV cache for efficiency)
2. Apply token selection strategy to determine which model provides the token
3. Sample token from the selected model's distribution
4. Feed the SAME sampled token to BOTH models' KV caches for the next step
5. Record log probabilities from BOTH models for the sampled token
"""

import torch
import torch.nn.functional as F
from tensordict import TensorDict
from torch import nn

from verl import DataProto
from verl.utils.torch_functional import get_response_mask

from recipe.tandem.token_selection import TokenSelectionStrategy

__all__ = ["TandemRollout"]


def _top_k_top_p_filtering(logits: torch.Tensor, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    """Apply top-k and/or top-p (nucleus) filtering to logits.

    Args:
        logits: (batch_size, vocab_size) logits tensor.
        top_k: Keep only top-k tokens. 0 or negative means no filtering.
        top_p: Keep smallest set of tokens with cumulative prob >= top_p.
               1.0 means no filtering.

    Returns:
        Filtered logits with -inf for removed tokens.
    """
    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, top_k)[0][..., -1, None]
        logits = logits.masked_fill(indices_to_remove, -float("Inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        # Remove tokens with cumulative probability above the threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift to keep the first token above the threshold
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        # Scatter back to original indices
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits = logits.masked_fill(indices_to_remove, -float("Inf"))

    return logits


def _maybe_filter_logits(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    """Fast-path: skip filtering when top-k/top-p are disabled."""
    if top_k <= 0 and top_p >= 1.0:
        return logits
    return _top_k_top_p_filtering(logits, top_k=top_k, top_p=top_p)


class TandemRollout:
    """Custom generation engine that interleaves tokens from two models.

    Both models maintain KV caches throughout generation. At each step,
    the token selection strategy determines which model provides the token.
    Both models are fed the same selected token to keep their KV caches
    synchronized.

    Args:
        primary_module: The primary model (always trainable).
        tandem_module: The tandem model (frozen or trainable).
        strategy: Token selection strategy instance.
        config: Rollout configuration (temperature, response_length, top_k, top_p, do_sample).
    """

    def __init__(
        self,
        primary_module: nn.Module,
        tandem_module: nn.Module,
        strategy: TokenSelectionStrategy,
        config,
    ):
        self.primary_module = primary_module
        self.tandem_module = tandem_module
        self.strategy = strategy
        self.config = config

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        """Generate sequences with token-level model interleaving.

        Args:
            prompts: DataProto containing input_ids, attention_mask, position_ids,
                     and meta_info with eos_token_id and pad_token_id.

        Returns:
            DataProto with batch containing:
                - prompts: (batch, prompt_length)
                - responses: (batch, response_length)
                - input_ids: (batch, prompt_length + response_length)
                - attention_mask: (batch, prompt_length + response_length)
                - position_ids: (batch, prompt_length + response_length)
                - primary_log_probs: (batch, response_length)
                - tandem_log_probs: (batch, response_length)
                - model_mask: (batch, response_length) float, 1.0 = primary, 0.0 = tandem
        """
        idx = prompts.batch["input_ids"]  # (batch, prompt_length)
        attention_mask = prompts.batch["attention_mask"]  # left-padded
        position_ids = prompts.batch["position_ids"]

        eos_token_id = prompts.meta_info["eos_token_id"]
        pad_token_id = prompts.meta_info.get("pad_token_id", eos_token_id)
        if not isinstance(eos_token_id, list):
            eos_token_id = [eos_token_id]

        batch_size = idx.size(0)
        prompt_length = idx.size(1)
        response_length = self.config.response_length
        temperature = getattr(self.config, "temperature", 1.0)
        top_k = getattr(self.config, "top_k", 0)
        top_p = getattr(self.config, "top_p", 1.0)
        do_sample = getattr(self.config, "do_sample", True)

        self.primary_module.eval()
        self.tandem_module.eval()
        self.strategy.reset()

        # === Prefill: run full prompt through both models to build KV caches ===
        primary_out = self.primary_module(
            input_ids=idx,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )
        tandem_out = self.tandem_module(
            input_ids=idx,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
        )

        primary_past = primary_out.past_key_values
        tandem_past = tandem_out.past_key_values

        # Track which sequences are still active (haven't hit EOS)
        active_mask = torch.ones(batch_size, dtype=torch.bool, device=idx.device)

        # Storage for step-by-step outputs
        generated_tokens = []
        primary_logprobs_list = []
        tandem_logprobs_list = []
        model_mask_list = []

        # Current position for the next token
        cur_position = position_ids[:, -1:] + 1  # (batch, 1)

        for step in range(response_length):
            # === Get logits from both models ===
            if step == 0:
                # Use logits from the prefill output
                primary_logits = primary_out.logits[:, -1, :]
                tandem_logits = tandem_out.logits[:, -1, :]
            else:
                # Decode step: single token input with KV cache
                # Attention mask for decode step: just a 1 for the new token
                # (past tokens are already handled via KV cache)
                primary_step = self.primary_module(
                    input_ids=prev_token,
                    position_ids=cur_position,
                    past_key_values=primary_past,
                    use_cache=True,
                )
                tandem_step = self.tandem_module(
                    input_ids=prev_token,
                    position_ids=cur_position,
                    past_key_values=tandem_past,
                    use_cache=True,
                )
                primary_logits = primary_step.logits[:, -1, :]
                tandem_logits = tandem_step.logits[:, -1, :]
                primary_past = primary_step.past_key_values
                tandem_past = tandem_step.past_key_values

            # Apply temperature
            if temperature != 1.0:
                primary_logits = primary_logits / temperature
                tandem_logits = tandem_logits / temperature

            # === Token selection: which model generates this token? ===
            use_primary = self.strategy.select(batch_size, step, response_length, idx.device)  # (batch,)
            use_tandem = ~use_primary

            # === Sample tokens only from the selected model per sample ===
            selected_tokens = torch.empty((batch_size, 1), dtype=idx.dtype, device=idx.device)

            if do_sample:
                if use_primary.any():
                    primary_logits_sel = _maybe_filter_logits(primary_logits[use_primary], top_k=top_k, top_p=top_p)
                    primary_probs_sel = F.softmax(primary_logits_sel, dim=-1)
                    selected_tokens[use_primary] = torch.multinomial(primary_probs_sel, num_samples=1)
                if use_tandem.any():
                    tandem_logits_sel = _maybe_filter_logits(tandem_logits[use_tandem], top_k=top_k, top_p=top_p)
                    tandem_probs_sel = F.softmax(tandem_logits_sel, dim=-1)
                    selected_tokens[use_tandem] = torch.multinomial(tandem_probs_sel, num_samples=1)
            else:
                if use_primary.any():
                    primary_logits_sel = _maybe_filter_logits(primary_logits[use_primary], top_k=top_k, top_p=top_p)
                    selected_tokens[use_primary] = torch.argmax(primary_logits_sel, dim=-1, keepdim=True)
                if use_tandem.any():
                    tandem_logits_sel = _maybe_filter_logits(tandem_logits[use_tandem], top_k=top_k, top_p=top_p)
                    selected_tokens[use_tandem] = torch.argmax(tandem_logits_sel, dim=-1, keepdim=True)

            # For finished sequences, replace with pad token
            selected_tokens = torch.where(
                active_mask.unsqueeze(-1),
                selected_tokens,
                torch.full_like(selected_tokens, pad_token_id),
            )

            # === Compute log probs of the SELECTED token under BOTH models ===
            # Use unfiltered logits for log prob computation (consistent with standard PPO)
            primary_log_softmax = F.log_softmax(primary_logits, dim=-1)
            tandem_log_softmax = F.log_softmax(tandem_logits, dim=-1)

            primary_lp = primary_log_softmax.gather(-1, selected_tokens).squeeze(-1)  # (batch,)
            tandem_lp = tandem_log_softmax.gather(-1, selected_tokens).squeeze(-1)  # (batch,)

            # Record outputs
            generated_tokens.append(selected_tokens.squeeze(-1))
            primary_logprobs_list.append(primary_lp)
            tandem_logprobs_list.append(tandem_lp)
            model_mask_list.append(use_primary.float())

            # Update EOS tracking
            for eos_id in eos_token_id:
                active_mask = active_mask & (selected_tokens.squeeze(-1) != eos_id)

            # Prepare for next step
            prev_token = selected_tokens  # (batch, 1)
            cur_position = cur_position + 1

        # === Assemble outputs ===
        response = torch.stack(generated_tokens, dim=1)  # (batch, response_length)
        sequences = torch.cat([idx, response], dim=1)  # (batch, prompt_length + response_length)

        primary_log_probs = torch.stack(primary_logprobs_list, dim=1)  # (batch, response_length)
        tandem_log_probs = torch.stack(tandem_logprobs_list, dim=1)  # (batch, response_length)
        model_mask = torch.stack(model_mask_list, dim=1)  # (batch, response_length)

        # Build attention mask for full sequence
        response_attention_mask = get_response_mask(
            response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype
        )
        full_attention_mask = torch.cat([attention_mask, response_attention_mask], dim=-1)

        # Build position IDs for full sequence
        delta_position = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position = delta_position.unsqueeze(0).expand(batch_size, -1)
        response_position_ids = position_ids[:, -1:] + delta_position
        full_position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

        batch_out = TensorDict(
            {
                "prompts": idx,
                "responses": response,
                "input_ids": sequences,
                "attention_mask": full_attention_mask,
                "position_ids": full_position_ids,
                "primary_log_probs": primary_log_probs,
                "tandem_log_probs": tandem_log_probs,
                "model_mask": model_mask,
            },
            batch_size=batch_size,
        )

        return DataProto(batch=batch_out)
