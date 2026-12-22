from collections import defaultdict
from typing import Any

import torch
import numpy as np

from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager, RawRewardFn


@register("rubric_token_batch")
class RubricTokenBatchRewardManager(AbstractRewardManager):

    def __init__(
        self, tokenizer, num_examine, compute_score: RawRewardFn, reward_fn_key="data_source", **reward_kwargs
    ):
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score
        self.reward_fn_key = reward_fn_key
        self.reward_kwargs = reward_kwargs

    def _build_char_boundaries(self, token_ids_list: list[int]) -> list[int]:
        n_tokens = len(token_ids_list)
        char_boundaries = [0]
        
        for i in range(1, n_tokens + 1):
            decoded = self.tokenizer.decode(token_ids_list[:i], skip_special_tokens=True)
            char_boundaries.append(len(decoded))
        
        return char_boundaries

    def _char_to_token_positions(self, response_str: str, start_char: int, end_char: int, 
                                  token_ids_list: list[int], char_boundaries: list[int]) -> tuple[int, int]:
        if start_char < 0 or end_char < 0:
            return -1, -1
        
        n_tokens = len(token_ids_list)
        start_token = -1
        end_token = -1
        
        # Find start_token: first token where char_boundaries[i+1] > start_char
        for i in range(n_tokens):
            if char_boundaries[i + 1] > start_char:
                start_token = i
                break
        
        # Find end_token: first token where char_boundaries[i+1] >= end_char
        for i in range(n_tokens):
            if char_boundaries[i + 1] >= end_char:
                end_token = i + 1
                break
        
        if start_token == -1:
            start_token = 0
        if end_token == -1:
            end_token = n_tokens
        
        return start_token, end_token

    def _verify_token_mapping(self, response_str: str, start_char: int, end_char: int,
                               token_ids_list: list[int], start_token: int, end_token: int,
                               char_boundaries: list[int], sample_idx: int, criterion_idx: int) -> bool:
        if start_token < 0 or end_token <= start_token:
            return False
        
        matched_char_text = response_str[start_char:end_char]
        matched_token_text = self.tokenizer.decode(token_ids_list[start_token:end_token], skip_special_tokens=True)
        
        if matched_char_text not in matched_token_text:
            if char_boundaries[-1] != len(response_str):
                print(f"  char_boundaries[-1]={char_boundaries[-1]} != len(response_str)={len(response_str)}")
            return False
        
        return True

    def verify(self, data: DataProto):
        prompt_ids = data.batch["prompts"]
        response_ids = data.batch["responses"]
        attention_mask = data.batch["attention_mask"]

        prompt_len = prompt_ids.shape[-1]
        valid_response_lengths = attention_mask[:, prompt_len:].sum(dim=-1)

        responses_str = []
        for i in range(len(data)):
            valid_len = valid_response_lengths[i]
            valid_response_ids = response_ids[i][:valid_len]
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            responses_str.append(response_str)

        ground_truths = [item.non_tensor_batch["reward_model"].get("ground_truth", None) for item in data]
        data_sources = data.non_tensor_batch[self.reward_fn_key]
        rollout_reward_scores = data.non_tensor_batch.get("reward_scores", [{} for _ in range(len(data))])
        extras = data.non_tensor_batch.get("extra_info", [{} for _ in range(len(data))])
        uids = data.non_tensor_batch.get("uid", [None] * len(data))

        for i in range(len(data)):
            extras[i]["rollout_reward_scores"] = rollout_reward_scores[i]
            extras[i]["uid"] = uids[i] if uids[i] is not None else None

        scores = self.compute_score(
            data_sources=data_sources,
            solution_strs=responses_str,
            ground_truths=ground_truths,
            extra_infos=extras,
            **self.reward_kwargs,
        )
        
        return scores

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        if "rm_scores" in data.batch.keys():
            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            else:
                return data.batch["rm_scores"]

        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)
        prompt_ids = data.batch["prompts"]
        prompt_len = prompt_ids.shape[-1]
        attention_mask = data.batch["attention_mask"]
        valid_response_lengths = attention_mask[:, prompt_len:].sum(dim=-1)
        response_ids = data.batch["responses"]
        data_sources = data.non_tensor_batch[self.reward_fn_key]

        scores = self.verify(data)
        
        # Collect metrics for wandb (per-sample)
        sample_discrimination_mean = []
        sample_discrimination_max = []
        sample_discrimination_min = []
        sample_redundancy_mean = []
        sample_redundancy_max = []
        sample_redundancy_min = []
        sample_sequence_rewards = []
        sample_group_discrimination = []
        
        already_printed: dict[str, Any] = {}

        for i in range(len(data)):
            length = int(valid_response_lengths[i].item())
            score_info = scores[i]
            
            # Handle both dict (train) and simple score (test) formats
            if isinstance(score_info, dict) and "token_rewards" in score_info:
                # Token-level reward mode
                sequence_reward = score_info["sequence_reward"]
                format_bonus = score_info["format_bonus"]
                token_rewards = score_info["token_rewards"]
                is_valid = score_info["is_valid"]
                solution_str = score_info.get("solution_str", "")
                
                # Record metrics for wandb (per-sample aggregation)
                sample_sequence_rewards.append(sequence_reward)
                
                group_disc = score_info.get("group_discrimination", 0.0)
                sample_group_discrimination.append(group_disc)
                
                if token_rewards:
                    disc_values = [tr["discrimination"] for tr in token_rewards]
                    redund_values = [tr["redundancy"] for tr in token_rewards]
                    sample_discrimination_mean.append(np.mean(disc_values))
                    sample_discrimination_max.append(np.max(disc_values))
                    sample_discrimination_min.append(np.min(disc_values))
                    sample_redundancy_mean.append(np.mean(redund_values))
                    sample_redundancy_max.append(np.max(redund_values))
                    sample_redundancy_min.append(np.min(redund_values))
                else:
                    sample_discrimination_mean.append(0.0)
                    sample_discrimination_max.append(0.0)
                    sample_discrimination_min.append(0.0)
                    sample_redundancy_mean.append(0.0)
                    sample_redundancy_max.append(0.0)
                    sample_redundancy_min.append(0.0)
                
                # Get valid response tokens
                valid_response_ids = response_ids[i][:length]
                token_ids_list = valid_response_ids.tolist()
                response_str = self.tokenizer.decode(token_ids_list, skip_special_tokens=True)
                
                format_reward = sequence_reward if is_valid else 0.0
                
                for token_idx in range(length):
                    reward_tensor[i, token_idx] = format_reward
                
                char_boundaries = None
                if token_rewards:
                    char_boundaries = self._build_char_boundaries(token_ids_list)
                
                verified_this_response = False
                for criterion_idx, tr in enumerate(token_rewards):
                    start_char = tr["start_char"]
                    end_char = tr["end_char"]
                    token_reward = tr["reward"]
                    
                    if start_char >= 0 and end_char >= 0:
                        start_token, end_token = self._char_to_token_positions(
                            response_str, start_char, end_char, token_ids_list, char_boundaries
                        )
                        
                        if not verified_this_response and start_token >= 0 and end_token > start_token:
                            self._verify_token_mapping(
                                response_str, start_char, end_char,
                                token_ids_list, start_token, end_token,
                                char_boundaries, i, criterion_idx
                            )
                            verified_this_response = True
                        
                        if start_token >= 0 and end_token > start_token:
                            for token_idx in range(start_token, min(end_token, length)):
                                reward_tensor[i, token_idx] = token_reward
                reward_extra_info["sequence_reward"].append(sequence_reward)
                reward_extra_info["format_bonus"].append(format_bonus)
                reward_extra_info["is_valid"].append(1.0 if is_valid else 0.0)
                
            elif isinstance(score_info, dict):
                # Test mode with simple dict
                reward = score_info.get("score", 0.0)
                for key, value in score_info.items():
                    reward_extra_info[key].append(value)
                reward_tensor[i, length - 1] = reward
                total_reward = reward
            else:
                # Simple float score
                reward = score_info
                reward_tensor[i, length - 1] = reward
                total_reward = reward

            data_source = data_sources[i]
            if already_printed.get(data_source, 0) < self.num_examine:
                response_str = self.tokenizer.decode(data.batch["responses"][i][:length], skip_special_tokens=True)
                prompt_str = self.tokenizer.decode(data.batch["prompts"][i], skip_special_tokens=True)
                ground_truth = data[i].non_tensor_batch["reward_model"].get("ground_truth", None)
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                print("[score_info]", score_info)
                already_printed[data_source] = already_printed.get(data_source, 0) + 1

        # Add discrimination and redundancy metrics for wandb (per-sample values)
        # These will be aggregated by process_validation_metrics
        if sample_discrimination_mean:
            reward_extra_info["discrimination_mean"] = sample_discrimination_mean
            reward_extra_info["discrimination_max"] = sample_discrimination_max
            reward_extra_info["discrimination_min"] = sample_discrimination_min
        if sample_redundancy_mean:
            reward_extra_info["redundancy_mean"] = sample_redundancy_mean
            reward_extra_info["redundancy_max"] = sample_redundancy_max
            reward_extra_info["redundancy_min"] = sample_redundancy_min
        if sample_sequence_rewards:
            reward_extra_info["sequence_reward_a"] = sample_sequence_rewards
        if sample_group_discrimination:
            reward_extra_info["group_discrimination"] = sample_group_discrimination

        # Calculate acc for compatibility
        acc_values = []
        for i in range(len(data)):
            length = int(valid_response_lengths[i].item())
            acc_values.append(reward_tensor[i, :length].sum().item())
        
        data.batch["acc"] = torch.tensor(acc_values, dtype=torch.float32, device=prompt_ids.device)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": reward_extra_info}
        else:
            return reward_tensor
