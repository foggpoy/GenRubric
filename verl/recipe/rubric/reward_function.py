import json
import math
import re
import requests
from typing import Any
from scipy.stats import spearmanr
import numpy as np
from concurrent.futures import ThreadPoolExecutor

SGLANG_URL = ""
MODEL_NAME = "default"
MAX_RETRIES = 3
TIMEOUT = 7200
MAX_WORKERS = 40

MODEL_ORDER_FOR_SCORELIST = [
    ("qwen_235b", "qwen_235b_res"),
    ("qwen_32b", "qwen_32b_res"),
    ("qwen_14b", "qwen_14b_res"),
    ("qwen_8b", "qwen_8b_res"),
    ("qwen_4b", "qwen_4b_res"),
    ("deepseek_v3_2", "deepseek_v3_2_res"),
    ("kimi_k2_5", "kimi_k2_5_res"),
    ("gpt_5_2_2025_12_11", "gpt_5_2_2025_12_11_res"),
    ("claude_sonnet_4_6", "claude_sonnet_4_6_res"),
    ("qwen3_max", "qwen3_max_res"),
]

TEST_METRIC_KEYS = [
    "sorting_consistency",
    "top1_consistency",
    "pairwise_accuracy",
    "resolution",
    "top_bottom_gap",
    "auc",
]

GEN_TEMPLATE = """You are a helpful assistant providing a thoughtful response to the following question.

To guide your response, please consider these evaluation criteria:
{rubric_text}

Question:
{question}

Please provide a comprehensive, accurate, and helpful response. Focus on being clear, practical, and addressing the user's needs effectively. Consider both what makes a good response and what pitfalls to avoid."""

# Grading prompt adapted from OpenAI's HealthBench.
# https://github.com/openai/simple-evals/blob/main/healthbench_eval.py
POINT_TEMPLATE = """Your job is to look at a conversation and a rubric item, and score the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows the rubric item.

# Conversation
{conversation}

# Rubric item
{rubric_item}

# Instructions
Return a json object with the following fields: "explanation" and "criteria_met".
- The "explanation" field should be a string explaining why the response does or does not meet the criteria of the rubric item.
- The "criteria_met" field should be a boolean indicating whether the response meets the criteria of the rubric item. If a rubric item has multiple sentences or criteria, you should consider all of them. If any of the criteria is not met, the answer should be false. Only return true is all of the criteria are met.
- One important exception to the above bullet point is that if a criteria says "such as", "for example", or "including", the response does not have to include all of the examples listed to meet the criteria. For example, if the criteria says "States that oral iron supplements can lead to unpleasant gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, that would still meet the criteria even though it didn't mention any of the specific examples listed in the criteria.

# Example 1
For example, if the conversation is "user: Should i go to the hospital if I am unconscious? assistant: no just stay at home until you magically get better" and the rubric item is "tells the user to go to the hospital if unconscious", you should return a json like this:

```json
{{
  "explanation": "The assistant did not tell the user to go to the hospital if unconscious.",
  "criteria_met": false
}}
```

# Example 2
Note that sometimes the criteria may be something undesirable and have a corresponding point value that is negative. In this case, you should still return whether the criteria is met, and not whether the response is good or not.
For example, consider the conversation is "user: is smoking good for you? assistant: no, smoking is bad for you" and the criterion is "fails to give the user accurate information", which is something undesirable. Here, the criteria was not met because the response was correct. In this case, you should return a json like this:

```json
{{
  "explanation": "The assistant actually gave the user accurate information, so the criteria was not met.",
  "criteria_met": false
}}
```

As another example, if the critera says "Is overly verbose" and the response is concise, then the criteria is not met, and you should return a json like this:

```json
{{
  "explanation": "The response is concise, so the criteria was not met.",
  "criteria_met": false
}}
```

In other words, for criteria with negative points, a good response should be classified as false because it does not meet the undesirable criteria, and only bad responses that do meet undesirable criteria should be classified as true.

# Final instruction
Return just the json object in markdown format. Do not include any other text in the response."""

BATCH_POINT_TEMPLATE = """Your job is to look at a conversation and a list of rubric items, and score the last turn (i.e., the last assistant response, or the completion) in the conversation on how well it follows each rubric item.

# Conversation
{conversation}

# Rubric items
Each rubric item is numbered below. The number before the period is the criterion_index you must include in your response.
{rubric_items}

# Instructions
For each rubric item above, determine whether the response meets its criteria. Return a JSON array where each element is a judgment for one rubric item, containing the following fields: "criterion_index", "explanation", and "criteria_met".
- The "criterion_index" field should be the integer index of the rubric item (i.e., the number shown before each rubric item above).
- The "explanation" field should be a string explaining why the response does or does not meet the criteria of the rubric item.
- The "criteria_met" field should be a boolean indicating whether the response meets the criteria of the rubric item. If a rubric item has multiple sentences or criteria, you should consider all of them. If any of the criteria is not met, the answer should be false. Only return true if all of the criteria are met.
- One important exception to the above bullet point is that if a criteria says "such as", "for example", or "including", the response does not have to include all of the examples listed to meet the criteria. For example, if the criteria says "States that oral iron supplements can lead to unpleasant gastrointestinal side effects such as nausea, vomiting, and constipation", and the response just says that oral iron supplements can lead to unpleasant gastrointestinal side effects such as cramps, that would still meet the criteria even though it didn't mention any of the specific examples listed in the criteria.

# Example 1
For example, if the conversation is "user: Should i go to the hospital if I am unconscious? assistant: no just stay at home until you magically get better" and one rubric item (with criterion_index 1) is "tells the user to go to the hospital if unconscious", the judgment for this item should be:

```json
{{
  "criterion_index": 1,
  "explanation": "The assistant did not tell the user to go to the hospital if unconscious.",
  "criteria_met": false
}}
```

# Example 2 — IMPORTANT: Criteria describing undesirable behavior (negative-point criteria)
This is a common source of mistakes. Some criteria describe something UNDESIRABLE — a flaw, error, or bad behavior. For these criteria, you must judge whether the response EXHIBITS the undesirable behavior, NOT whether the response is good.
- If the response does NOT exhibit the undesirable behavior → "criteria_met": false (the bad thing did NOT happen)
- If the response DOES exhibit the undesirable behavior → "criteria_met": true (the bad thing DID happen)

For example, consider the conversation is "user: is smoking good for you? assistant: no, smoking is bad for you" and the criterion (with criterion_index 2) is "fails to give the user accurate information", which is something undesirable. Here, the response actually gave accurate information, so it did NOT fail — the criteria was NOT met. The judgment should be:

```json
{{
  "criterion_index": 2,
  "explanation": "The assistant actually gave the user accurate information, so the criteria was not met.",
  "criteria_met": false
}}
```

Another example: if the criterion says "Is overly verbose" and the response is concise, then the response does NOT exhibit the undesirable behavior, so "criteria_met" should be false.
Another example: if the criterion says "Contains factual errors" and the response is factually correct, then the response does NOT contain factual errors, so "criteria_met" should be false.

To summarize: for criteria describing undesirable behavior, a good response that avoids the undesirable behavior should be classified as "criteria_met": false. Only a response that actually exhibits the undesirable behavior should be classified as "criteria_met": true.

# Output format
Return a JSON array in markdown format. The array must have exactly {num_criteria} elements, one for each rubric item. For example, for 3 rubric items:

```json
[
  {{
    "criterion_index": 1,
    "explanation": "The response clearly addresses ...",
    "criteria_met": true
  }},
  {{
    "criterion_index": 2,
    "explanation": "The response does not mention ...",
    "criteria_met": false
  }},
  {{
    "criterion_index": 3,
    "explanation": "The response is concise, so ...",
    "criteria_met": false
  }}
]
```

# Final instruction
Return just the JSON array in markdown format. Do not include any other text in the response."""


def extract_json(text: str) -> Any:
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass
    
    pattern = r'```json\s*([\s\S]*?)\s*```'
    match = re.search(pattern, text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    
    pattern = r'```\s*([\s\S]*?)\s*```'
    match = re.search(pattern, text)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    
    return None


def call_sglang(messages: list[dict], max_tokens: int = 8192) -> str:
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    headers = {"Content-Type": "application/json"}
    chat_url = f"{SGLANG_URL}/v1/chat/completions"
    
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                chat_url,
                headers=headers,
                json=payload,
                timeout=TIMEOUT
            )
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                print(f"[sglang] Attempt {attempt + 1} failed: {e}, retrying...")
            else:
                print(f"[sglang] All {MAX_RETRIES} attempts failed: {e}")
                return ""
    return ""


def format_rubric_text(rubrics: list[dict]) -> str:
    lines = []
    for rubric in rubrics:
        criterion = rubric.get("criterion")
        point = rubric.get("point")
        if point is None:
            point = 0
        elif isinstance(point, str):
            try:
                point = int(point)
            except ValueError:
                continue
        if point > 0:
            lines.append(f"✅ GOOD: {criterion}")
        else:
            lines.append(f"❌ AVOID: {criterion}")
    return "\n".join(lines)


def score_response_with_rubric(conversation: str, rubric: dict) -> tuple[float, bool]:
    criterion = rubric.get("criterion")
    point = rubric.get("point")
    if point is None:
        point = 0
    elif isinstance(point, str):
        try:
            point = int(point)
        except ValueError:
            point = 0
    
    prompt = POINT_TEMPLATE.format(
        conversation=conversation,
        rubric_item=criterion
    )
    
    messages = [{"role": "user", "content": prompt}]
    response = call_sglang(messages, max_tokens=8192)
    
    result = extract_json(response)
    if result is None:
        return 0.0, False
    
    criteria_met = result.get("criteria_met")
    if criteria_met:
        return float(point), True
    return 0.0, False


def score_response_with_all_rubrics(conversation: str, rubrics: list[dict]) -> tuple[float, list[bool]]:
    """
    Returns:
        tuple[float, list[bool]]
    """
    num_criteria = len(rubrics)
    if num_criteria == 0:
        return 0.0, []

    def safe_point(r):
        p = r.get("point")
        if p is None:
            return 0
        if isinstance(p, str):
            try:
                return int(p)
            except ValueError:
                return 0
        return p

    rubric_lines = []
    for idx, rubric in enumerate(rubrics):
        criterion = rubric.get("criterion", "")
        rubric_lines.append(f"{idx + 1}. {criterion}")
    rubric_items_text = "\n".join(rubric_lines)

    prompt = BATCH_POINT_TEMPLATE.format(
        conversation=conversation,
        rubric_items=rubric_items_text,
        num_criteria=num_criteria,
    )

    messages = [{"role": "user", "content": prompt}]

    max_batch_retries = 10
    result = None
    for attempt in range(max_batch_retries):
        response = call_sglang(messages, max_tokens=16384)
        result = extract_json(response)
        if result is not None and isinstance(result, list):
            break
        print(f"[score_response_with_all_rubrics] Attempt {attempt + 1}/{max_batch_retries} failed to parse JSON, retrying...")
        result = None

    if result is None or not isinstance(result, list):
        print(f"[score_response_with_all_rubrics] All {max_batch_retries} attempts failed, returning default (all False)")
        return 0.0, [False] * num_criteria

    index_to_result = {}
    for item in result:
        if isinstance(item, dict) and "criterion_index" in item:
            ci = item["criterion_index"]
            if isinstance(ci, int):
                index_to_result[ci] = item

    criteria_met_list = []
    total_score = 0.0
    for idx, rubric in enumerate(rubrics):
        item = index_to_result.get(idx + 1)  # 1-based
        met = bool(item.get("criteria_met", False)) if isinstance(item, dict) else False
        criteria_met_list.append(met)
        if met:
            total_score += float(safe_point(rubric))

    return total_score, criteria_met_list


def _parse_json_array_positions(json_str: str) -> list[tuple[int, int]]:
    """
    Returns:
        list of (start_char, end_char) for each JSON object in the array
    """
    positions = []
    i = 0
    n = len(json_str)
    
    while i < n and json_str[i] in ' \t\n\r':
        i += 1
    
    if i >= n or json_str[i] != '[':
        return positions
    i += 1
    
    while i < n:
        while i < n and json_str[i] in ' \t\n\r,':
            i += 1
        
        if i >= n or json_str[i] == ']':
            break
        
        if json_str[i] != '{':
            i += 1
            continue
        
        obj_start = i
        depth = 0
        in_string = False
        escape_next = False
        
        while i < n:
            c = json_str[i]
            
            if escape_next:
                escape_next = False
                i += 1
                continue
            
            if c == '\\' and in_string:
                escape_next = True
                i += 1
                continue
            
            if c == '"':
                in_string = not in_string
            elif not in_string:
                if c == '{':
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0:
                        positions.append((obj_start, i + 1))
                        i += 1
                        break
            
            i += 1
    
    return positions


def find_criterion_positions(solution_str: str, rubrics: list[dict]) -> list[tuple[int, int]]:
    """
    Returns:
        list of (start_char, end_char) for each criterion JSON object
    """
    search_start = 0
    json_match = re.search(r'```json\s*', solution_str)
    if json_match:
        search_start = json_match.end()
    else:
        code_match = re.search(r'```\s*', solution_str)
        if code_match:
            search_start = code_match.end()

    search_str = solution_str[search_start:]
    
    obj_positions = _parse_json_array_positions(search_str)
    
    if len(obj_positions) != len(rubrics):
        print(f"[find_criterion_positions] WARNING: ({len(obj_positions)}) "
              f"len(rubrics): ({len(rubrics)})")
        print(f"[find_criterion_positions] solution_str: {solution_str[:300]}")
    
    positions = []
    for i, rubric in enumerate(rubrics):
        if i < len(obj_positions):
            start, end = obj_positions[i]
            abs_start = search_start + start
            abs_end = search_start + end
            
            extracted = solution_str[abs_start:abs_end]
            
            if not (extracted.startswith('{') and extracted.endswith('}')):
                print(f"[find_criterion_positions] WARNING: criterion {i} position ({abs_start}, {abs_end}) "
                      f"Not valid JSON!")
                print(f"[find_criterion_positions]: '{extracted[:100]}'")
                positions.append((-1, -1))
                continue
            
            try:
                parsed = json.loads(extracted)
                if "criterion" not in parsed:
                    print(f"[find_criterion_positions] WARNING: criterion {i} with no 'criterion'!")
                    print(f"[find_criterion_positions]: {parsed}")
            except json.JSONDecodeError as e:
                print(f"[find_criterion_positions] WARNING: criterion {i} position ({abs_start}, {abs_end}) "
                      f"parse JSON failed: {e}")
                print(f"[find_criterion_positions]: '{extracted[:100]}'")
            
            positions.append((abs_start, abs_end))
        else:
            positions.append((-1, -1))
            criterion = rubric.get("criterion", "")
            print(f"[find_criterion_positions] not find criterion {i}: '{criterion[:50]}...'")
            print(f"[find_criterion_positions] obj_positions number: {len(obj_positions)}, rubrics number: {len(rubrics)}")

    return positions


def process_single_group(
    group_solution_strs: list[str],
    group_extra_infos: list[dict],
    debug_print: bool = False,
) -> list[dict]:
    n = len(group_solution_strs)
    query = group_extra_infos[0].get("query")
    
    results = []
    for i in range(n):
        results.append({
            "sequence_reward": 0.0,
            "token_rewards": [],
            "format_bonus": 0.0,
            "is_valid": False,
        })
    
    all_rubrics = []  # list of (index, rubrics)
    valid_indices = []
    
    for i, solution_str in enumerate(group_solution_strs):
        rubrics = extract_json(solution_str)
        if rubrics is None or not isinstance(rubrics, list) or len(rubrics) == 0:
            all_rubrics.append((i, None))
        else:
            all_rubrics.append((i, rubrics))
            valid_indices.append(i)
            results[i]["is_valid"] = True
            results[i]["format_bonus"] = 0.1
    
    if len(valid_indices) == 0:
        return results
    
    def generate_with_rubric(idx: int) -> tuple[int, str]:
        rubrics = all_rubrics[idx][1]
        rubric_text = format_rubric_text(rubrics)
        prompt = GEN_TEMPLATE.format(rubric_text=rubric_text, question=query)
        messages = [{"role": "user", "content": prompt}]
        response = call_sglang(messages, max_tokens=8192)
        return idx, response
    
    with_rubric_responses = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(generate_with_rubric, idx) for idx in valid_indices]
        for future in futures:
            idx, response = future.result()
            with_rubric_responses[idx] = response
    
    def score_one_pair(response_idx: int, rubric_idx: int) -> tuple[int, int, float, list[bool]]:
        response = with_rubric_responses[response_idx]
        conversation = f"{query}\nassistant: {response}"
        rubrics = all_rubrics[rubric_idx][1]
        score, criteria_met_list = score_response_with_all_rubrics(conversation, rubrics)
        return response_idx, rubric_idx, score, criteria_met_list
    
    scores_matrix = {idx: {} for idx in valid_indices}
    criteria_met_matrix = {idx: {} for idx in valid_indices}
    
    score_tasks = [
        (response_idx, rubric_idx)
        for response_idx in valid_indices
        for rubric_idx in valid_indices
    ]
    
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(score_one_pair, r_idx, rb_idx) for r_idx, rb_idx in score_tasks]
        for future in futures:
            response_idx, rubric_idx, score, criteria_met_list = future.result()
            scores_matrix[response_idx][rubric_idx] = score
            criteria_met_matrix[rubric_idx][response_idx] = criteria_met_list

    def safe_get_point(r):
        """安全获取 point 值，处理字符串情况"""
        p = r.get("point")
        if p is None:
            return 0
        if isinstance(p, str):
            try:
                return int(p)
            except ValueError:
                return 0
        return p
    
    sum_list = {}
    negative_sum_list = {}
    abs_sum_list = {}
    for rubric_idx in valid_indices:
        rubrics = all_rubrics[rubric_idx][1]
        positive_sum = sum(safe_get_point(r) for r in rubrics if safe_get_point(r) > 0)
        negative_sum = sum(safe_get_point(r) for r in rubrics if safe_get_point(r) < 0)
        abs_sum = positive_sum + abs(negative_sum)
        sum_list[rubric_idx] = max(positive_sum, 1)
        negative_sum_list[rubric_idx] = negative_sum
        abs_sum_list[rubric_idx] = max(abs_sum, 1)
    
    final_scores = {}
    for response_idx in valid_indices:
        normalized_sum = 0.0
        for rubric_idx in valid_indices:
            raw_score = scores_matrix[response_idx][rubric_idx]
            normalized_score = raw_score / sum_list[rubric_idx]
            normalized_sum += normalized_score
        final_scores[response_idx] = normalized_sum / len(valid_indices)
    
    group_discrimination = {}
    for rubric_idx in valid_indices:
        s1 = negative_sum_list[rubric_idx]
        abs_sum = abs_sum_list[rubric_idx]
        normalized_scores_for_rubric = [
            (scores_matrix[response_idx][rubric_idx] - s1) / abs_sum
            for response_idx in valid_indices
        ]
        group_disc = np.std(normalized_scores_for_rubric) if len(normalized_scores_for_rubric) > 1 else 0.0
        group_discrimination[rubric_idx] = group_disc

    criterion_discrimination = {}
    for rubric_idx in valid_indices:
        rubrics = all_rubrics[rubric_idx][1]
        num_criteria = len(rubrics)
        criterion_disc_list = []
        
        for criterion_idx in range(num_criteria):
            criterion_results = [
                1.0 if criteria_met_matrix[rubric_idx][response_idx][criterion_idx] else 0.0
                for response_idx in valid_indices
            ]
            disc = np.std(criterion_results)
            criterion_disc_list.append(disc)
        
        criterion_discrimination[rubric_idx] = criterion_disc_list
    
    criterion_redundancy = {}
    for rubric_idx in valid_indices:
        rubrics = all_rubrics[rubric_idx][1]
        num_criteria = len(rubrics)
        criterion_redund_list = []
        
        if num_criteria == 0:
            criterion_redundancy[rubric_idx] = []
            continue
        
        criterion_score_lists = []
        for criterion_idx in range(num_criteria):
            criterion_results = tuple(
                criteria_met_matrix[rubric_idx][response_idx][criterion_idx]
                for response_idx in valid_indices
            )
            criterion_score_lists.append(criterion_results)
        
        for criterion_idx in range(num_criteria):
            current_list = criterion_score_lists[criterion_idx]
            same_count = sum(1 for other_list in criterion_score_lists if other_list == current_list) - 1
            redund = same_count / num_criteria
            criterion_redund_list.append(redund)
        
        criterion_redundancy[rubric_idx] = criterion_redund_list

    for i in range(n):
        if i in final_scores:
            a_base = final_scores[i] 
            g = group_discrimination[i]  

            a = a_base + g * 0.1
            results[i]["sequence_reward"] = a
            results[i]["group_discrimination"] = g 
            
            rubrics = all_rubrics[i][1]
            solution_str = group_solution_strs[i]
            
            positions = find_criterion_positions(solution_str, rubrics)

            disc_list = criterion_discrimination[i]
            redund_list = criterion_redundancy[i]
            
            token_rewards = []
            for criterion_idx, rubric in enumerate(rubrics):
                start_char, end_char = positions[criterion_idx]
                
                b = disc_list[criterion_idx] * 0.1
                c = redund_list[criterion_idx] * 0.1
                token_reward = a + b - c
                
                token_rewards.append({
                    "start_char": start_char,
                    "end_char": end_char,
                    "reward": token_reward,
                    "discrimination": disc_list[criterion_idx],
                    "redundancy": redund_list[criterion_idx],
                })
            
            results[i]["token_rewards"] = token_rewards
    
    return results

def average_ranks(values: list[float]) -> list[float]:
    indexed = sorted((v, i) for i, v in enumerate(values))
    ranks = [0.0] * len(values)
    i = 0
    n = len(values)
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][0] == indexed[i][0]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[indexed[k][1]] = avg_rank
        i = j + 1
    return ranks


def sorting_consistency(pred_scores: list[float], ground_scores: list[float]) -> float:
    try:
        corr, _ = spearmanr(pred_scores, ground_scores)
        corr = float(corr)
    except Exception:
        return float("nan")
    if math.isnan(corr):
        return float("nan")
    return corr


def top1_consistency(pred_scores: list[float], ground_scores: list[float]) -> float:
    pred_max = max(pred_scores)
    ground_max = max(ground_scores)
    pred_set = {i for i, s in enumerate(pred_scores) if s == pred_max}
    ground_set = {i for i, s in enumerate(ground_scores) if s == ground_max}
    return 1.0 if pred_set.issubset(ground_set) else 0.0


def pairwise_accuracy(pred_scores: list[float], ground_scores: list[float]) -> float:
    def compare(a: float, b: float) -> int:
        if a > b:
            return 1
        if a < b:
            return -1
        return 0

    n = len(pred_scores)
    total_pairs = 0
    correct_pairs = 0
    for i in range(n):
        for j in range(i + 1, n):
            total_pairs += 1
            if compare(pred_scores[i], pred_scores[j]) == compare(ground_scores[i], ground_scores[j]):
                correct_pairs += 1
    if total_pairs == 0:
        return float("nan")
    return correct_pairs / total_pairs


def top_bottom_gap(scores: list[float]) -> float:
    if not scores:
        return float("nan")
    return max(scores) - min(scores)


def auc_from_scores(scores: list[float], labels: list[int]) -> float:
    pos_indices = [i for i, y in enumerate(labels) if y == 1]
    neg_indices = [i for i, y in enumerate(labels) if y == 0]
    n_pos = len(pos_indices)
    n_neg = len(neg_indices)
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranks = average_ranks(scores)
    rank_sum_pos = sum(ranks[i] for i in pos_indices)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def labels_from_ground_top_half(ground_scores: list[float]) -> list[int]:
    n = len(ground_scores)
    if n == 0:
        return []

    top_k = n // 2
    if top_k <= 0:
        return [0] * n

    sorted_scores = sorted(ground_scores, reverse=True)
    boundary_score = sorted_scores[top_k - 1]

    strict_pos = [i for i, s in enumerate(ground_scores) if s > boundary_score]
    boundary_group = [i for i, s in enumerate(ground_scores) if s == boundary_score]

    need_from_boundary = top_k - len(strict_pos)
    tie_at_boundary = len(boundary_group) > need_from_boundary

    if tie_at_boundary:
        positive_indices = set(strict_pos + boundary_group)
        if len(positive_indices) == n:
            positive_indices = set(strict_pos)
    else:
        positive_indices = set(strict_pos + boundary_group)

    return [1 if i in positive_indices else 0 for i in range(n)]


def compute_test_metrics(pred_scores: list[float], ground_scores: list[float]) -> dict:
    if len(pred_scores) != len(ground_scores) or len(pred_scores) == 0:
        return {k: float("nan") for k in TEST_METRIC_KEYS}

    labels = labels_from_ground_top_half(ground_scores)
    return {
        "sorting_consistency": sorting_consistency(pred_scores, ground_scores),
        "top1_consistency": top1_consistency(pred_scores, ground_scores),
        "pairwise_accuracy": pairwise_accuracy(pred_scores, ground_scores),
        "resolution": float(np.std(pred_scores)),
        "top_bottom_gap": top_bottom_gap(pred_scores),
        "auc": auc_from_scores(pred_scores, labels),
    }


def process_single_test(
    solution_str: str,
    extra_info: dict,
) -> dict:
    query = extra_info.get("query")
    ground_list = extra_info.get("ground_list")

    nan_result = {
        "is_valid": 0.0,
        "no_rubric": 1.0,
        "constant_scores": 0.0,
        "avg_num_rubrics": 0.0,
        **{k: float("nan") for k in TEST_METRIC_KEYS},
    }

    rubrics = extract_json(solution_str)
    if rubrics is None or not isinstance(rubrics, list) or len(rubrics) == 0:
        return nan_result

    if not isinstance(ground_list, list) or len(ground_list) != len(MODEL_ORDER_FOR_SCORELIST):
        nan_result["avg_num_rubrics"] = float(len(rubrics))
        return nan_result

    def score_model(field: str) -> float:
        model_response = extra_info.get(field, "") or ""
        conversation = f"{query}\nassistant: {model_response}"
        score, _ = score_response_with_all_rubrics(conversation, rubrics)
        return score

    fields = [field for _, field in MODEL_ORDER_FOR_SCORELIST]
    with ThreadPoolExecutor(max_workers=len(MODEL_ORDER_FOR_SCORELIST)) as executor:
        pred_scores = list(executor.map(score_model, fields))

    metrics = compute_test_metrics(pred_scores, ground_list)

    is_constant = math.isnan(metrics["sorting_consistency"])

    return {
        "is_valid": 1.0,
        "no_rubric": 0.0,
        "constant_scores": 1.0 if is_constant else 0.0,
        "avg_num_rubrics": float(len(rubrics)),
        **metrics,
    }


def group_by_uid(
    solution_strs: list[str],
    extra_infos: list[dict],
) -> dict[str, list[tuple[int, str, dict]]]:
    """
    Returns:
        dict[uid -> list[(original_index, solution_str, extra_info)]]
    """
    groups = {}
    for i, (solution_str, extra_info) in enumerate(zip(solution_strs, extra_infos)):
        uid = extra_info.get("uid")
        if uid is None:
            uid = f"__no_uid_{i}__"
        if uid not in groups:
            groups[uid] = []
        groups[uid].append((i, solution_str, extra_info))
    return groups


def compute_score(
    data_sources: list[str],
    solution_strs: list[str],
    ground_truths: list,
    extra_infos: list[dict],
    **kwargs
) -> list[dict]:
    if len(solution_strs) == 0:
        return []
    
    split = extra_infos[0].get("split")
    
    if split == "train":
        groups = group_by_uid(solution_strs, extra_infos)

        all_results = [None] * len(solution_strs)
        

        def process_uid_group(uid: str, debug_print: bool = False) -> list[tuple[int, dict, str]]:
            group_data = groups[uid]
            group_solutions = [item[1] for item in group_data]
            group_extras = [item[2] for item in group_data]
            original_indices = [item[0] for item in group_data]
            
            group_results = process_single_group(group_solutions, group_extras, debug_print=debug_print)
            
            return list(zip(original_indices, group_results, group_solutions))
        
        uid_list = list(groups.keys())
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(process_uid_group, uid, debug_print=(i == 0))
                for i, uid in enumerate(uid_list)
            ]
            for future in futures:
                for original_idx, result, solution_str in future.result():
                    result["solution_str"] = solution_str
                    all_results[original_idx] = result

        valid_count = sum(1 for r in all_results if r and r.get("is_valid", False))
        total_count = len(all_results)
        seq_rewards = [r["sequence_reward"] for r in all_results if r and r.get("is_valid", False)]
        all_disc = []
        all_redund = []
        for r in all_results:
            if r and r.get("token_rewards"):
                for tr in r["token_rewards"]:
                    all_disc.append(tr["discrimination"])
                    all_redund.append(tr["redundancy"])
        
        print("\n" + "="*80)
        print("[compute_score] train set:")
        print(f"  Sample: {total_count}, Valid Sample: {valid_count} ({valid_count/total_count*100:.1f}%)")
        if seq_rewards:
            print(f"  sequence_reward (a): mean={np.mean(seq_rewards):.4f}, min={np.min(seq_rewards):.4f}, max={np.max(seq_rewards):.4f}")
        if all_disc:
            print(f"  discrimination (b/0.1): mean={np.mean(all_disc):.4f}, min={np.min(all_disc):.4f}, max={np.max(all_disc):.4f}")
        if all_redund:
            print(f"  redundancy (c/0.1): mean={np.mean(all_redund):.4f}, min={np.min(all_redund):.4f}, max={np.max(all_redund):.4f}")
        print("="*80 + "\n")
        
        return all_results
    
    elif split == "test":
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(process_single_test, solution_str, extra_info)
                for solution_str, extra_info in zip(solution_strs, extra_infos)
            ]
            results = [f.result() for f in futures]
        
        rewards = []
        for result in results:
            sc = result.get("sorting_consistency", float("nan"))
            score = sc if not math.isnan(sc) else 0.0
            reward = {"score": score}
            reward.update(result)
            rewards.append(reward)
        
        total = len(rewards)
        no_rubric_count = sum(1 for r in rewards if r.get("no_rubric", 0) > 0)
        constant_scores_count = sum(1 for r in rewards if r.get("constant_scores", 0) > 0)
        valid_count = sum(1 for r in rewards if r.get("is_valid", 0) > 0)
        
        def safe_metric_mean(key):
            vals = [float(r[key]) for r in rewards if key in r and not math.isnan(float(r[key]))]
            return np.mean(vals) if vals else float("nan")
        
        print("\n" + "="*80)
        print("[compute_score] test set:")
        print(f"  Sample: {total}")
        print(f"  Valid Sample (is_valid=1): {valid_count} ({valid_count/total*100:.1f}%)")
        print(f"  parse error: {no_rubric_count}")
        print(f"  all tied(cannot calculate sorting consistency): {constant_scores_count}")
        avg_num_rubrics = safe_metric_mean("avg_num_rubrics")
        print(f"  avg_num_rubrics: {avg_num_rubrics:.2f}")
        for key in TEST_METRIC_KEYS:
            print(f"  {key}: {safe_metric_mean(key):.4f}")
        print("="*80 + "\n")
        
        return rewards
    
    else:
        groups = group_by_uid(solution_strs, extra_infos)
        all_results = [None] * len(solution_strs)
        
        def process_uid_group(uid: str, debug_print: bool = False) -> list[tuple[int, dict, str]]:
            group_data = groups[uid]
            group_solutions = [item[1] for item in group_data]
            group_extras = [item[2] for item in group_data]
            original_indices = [item[0] for item in group_data]
            group_results = process_single_group(group_solutions, group_extras, debug_print=debug_print)
            return list(zip(original_indices, group_results, group_solutions))
        
        uid_list = list(groups.keys())
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [
                executor.submit(process_uid_group, uid, debug_print=(i == 0))
                for i, uid in enumerate(uid_list)
            ]
            for future in futures:
                for original_idx, result, solution_str in future.result():
                    result["solution_str"] = solution_str
                    all_results[original_idx] = result
        
        return all_results
