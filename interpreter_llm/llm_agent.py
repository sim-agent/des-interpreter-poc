"""Structured-output DES interpreter via local Ollama."""

from __future__ import annotations

import ast
import csv
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple
from ollama import Client
from pydantic import BaseModel, Field, ValidationError, field_validator
from interpreter_llm.schema import FIXED_RANDOM_SEED

VALID_ACTIONS = {"apply_updates", "clarify", "done", "terminate"}

LIMIT_RETRY_MARKERS = (  # list of text clues the code looks for inside an Ollama error message
    "rate limit",  # For example if Ollama error message has rate limit then its a temp problem and is Retryable
    "session limit",
    "usage limit",
    "quota",
    "too many requests",
    "try again later",
    "reset in",
    "limit exceeded",
    "exceeded your limit",
    "status code: 429",
)
NON_RETRYABLE_MARKERS = ("requires a subscription", "upgrade for access", "model not found", "not found")

OLLAMA_API_KEY_ENV_ORDER = (
    "OLLAMA_API_KEY",
    "OLLAMA_API_KEY_ACC_TWO",
    "OLLAMA_API_KEY_ACC_THREE",
    "OLLAMA_API_KEY_ACC_FOUR",
)

_ACTIVE_API_KEY_INDEX = 0  # means, start with the first API key in the key list.


def load_local_env(env_file: str = ".env") -> None:
    """Loads variables from .env into this file, so the rest of the code can use them, without redefining."""

    env_path = Path(__file__).resolve().parents[1] / env_file
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def ollama_host() -> str:
    """Return the configured Ollama host."""

    return os.getenv("OLLAMA_HOST", "http://localhost:11434")


def configured_ollama_api_key_envs() -> List[str]:
    """Return configured Ollama API-key variable names in rotation order."""

    raw_order = os.getenv("OLLAMA_API_KEY_ORDER", "")
    order = [name.strip() for name in raw_order.split(",") if name.strip()] or list(OLLAMA_API_KEY_ENV_ORDER)
    return [name for name in order if os.getenv(name)]


def active_ollama_api_key_env() -> str:
    """Return the active Ollama API-key variable name without exposing its value."""

    global _ACTIVE_API_KEY_INDEX
    names = configured_ollama_api_key_envs()
    if not names:
        return ""
    _ACTIVE_API_KEY_INDEX %= len(names)
    return names[_ACTIVE_API_KEY_INDEX]


def rotate_ollama_api_key() -> Tuple[str, bool]:
    """Move to the next configured API key and report whether the cycle wrapped."""

    global _ACTIVE_API_KEY_INDEX
    names = configured_ollama_api_key_envs()
    if len(names) <= 1:
        return active_ollama_api_key_env(), True
    _ACTIVE_API_KEY_INDEX = (_ACTIVE_API_KEY_INDEX + 1) % len(names)
    return names[_ACTIVE_API_KEY_INDEX], _ACTIVE_API_KEY_INDEX == 0


def make_ollama_client(api_key_env: Optional[str] = None) -> Client:
    """Create an Ollama client with optional bearer-token auth."""

    key_env = api_key_env if api_key_env is not None else active_ollama_api_key_env()
    api_key = os.getenv(key_env, "") if key_env else ""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
    return Client(host=ollama_host(), headers=headers)


def is_retryable_ollama_limit_error(exc: Exception) -> bool:
    """Return true when Ollama says the session/rate/usage limit was reached."""

    text = str(exc).lower()
    if any(marker in text for marker in NON_RETRYABLE_MARKERS):
        return False
    return getattr(exc, "status_code", None) == 429 or any(marker in text for marker in LIMIT_RETRY_MARKERS)


def _limit_retry_seconds(exc: Exception) -> int:
    try:
        return max(1, int(os.getenv("OLLAMA_LIMIT_RETRY_SECONDS", "1200")))
    except ValueError:
        return 1200


def _format_wait(seconds: int) -> str:
    minutes, remainder = divmod(seconds, 60)
    if not minutes:
        return f"{remainder} second(s)"
    return f"{minutes} minute(s)" if not remainder else f"{minutes} minute(s) {remainder} second(s)"


def _limit_retry_max() -> int:
    try:
        return max(0, int(os.getenv("OLLAMA_LIMIT_RETRY_MAX", "0")))
    except ValueError:
        return 0


def _record_limit_event(
        description: str,
        current_key_env: str,
        next_key_env: str,
        wrapped_cycle: bool,
        wait_seconds: int,
        attempts: int,
        exc: Exception,
        kwargs: Dict[str, Any],
) -> None:
    """Append Ollama limit pauses to an optional CSV audit log."""

    path = os.getenv("OLLAMA_LIMIT_LOG_PATH")
    if not path:
        return
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not log_path.exists()
    with log_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "timestamp",
                "description",
                "model",
                "host",
                "api_key_env",
                "next_api_key_env",
                "wrapped_cycle",
                "retry_number",
                "wait_seconds",
                "error",
            ],
        )
        if new_file:
            writer.writeheader()
        writer.writerow({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "description": description,
            "model": kwargs.get("model", ""),
            "host": ollama_host(),
            "api_key_env": current_key_env,
            "next_api_key_env": next_key_env,
            "wrapped_cycle": wrapped_cycle,
            "retry_number": attempts,
            "wait_seconds": wait_seconds,
            "error": str(exc).replace("\n", " "),
        })


def _run_with_limit_retry(description: str, action: Callable[[Client], Any], kwargs: Dict[str, Any]) -> Any:
    attempts, max_retries = 0, _limit_retry_max()
    while True:
        key_env = active_ollama_api_key_env()
        client = make_ollama_client(key_env)
        try:
            return action(client)
        except Exception as exc:
            if not is_retryable_ollama_limit_error(exc) or (max_retries and attempts >= max_retries):
                raise
            attempts += 1
            next_key_env, wrapped_cycle = rotate_ollama_api_key()
            wait_seconds = _limit_retry_seconds(exc) if wrapped_cycle else 0
            _record_limit_event(description, key_env, next_key_env, wrapped_cycle, wait_seconds, attempts, exc, kwargs)
            if wait_seconds:
                print(
                    f"\nOllama limit reached during {description} at {datetime.now():%Y-%m-%d %H:%M:%S}. "
                    f"All configured API keys have been tried; pausing for {_format_wait(wait_seconds)}, "
                    f"then retrying with {next_key_env}. Retry #{attempts}. "
                    f"Error: {str(exc).replace(chr(10), ' ')}",
                    flush=True,
                )
                time.sleep(wait_seconds)
            else:
                print(
                    f"\nOllama limit reached during {description} using {key_env}. "
                    f"Switching to {next_key_env} and retrying the same call. Retry #{attempts}.",
                    flush=True,
                )


def chat_with_limit_retry(client: Client, description: str, **kwargs):
    """Call Ollama, rotating configured API keys when provider limits are reached."""

    return _run_with_limit_retry(description, lambda active_client: active_client.chat(**kwargs), kwargs)


def ollama_list_with_limit_retry(client: Client, description: str):
    """List Ollama models, rotating configured API keys when provider limits are reached."""

    return _run_with_limit_retry(description, lambda active_client: active_client.list(), {})


load_local_env()
CLIENT = make_ollama_client()


def estimate_tokens(text: str) -> int:
    """Estimate token count with a lightweight regex heuristic."""

    return len(re.findall(r"\w+|[^\w\s]", text or "", re.UNICODE))


def schema_as_text(schema: Dict[str, Dict[str, Any]]) -> str:
    """Render schema metadata as prompt-readable text."""

    return "\n".join(
        f"- {k} | type={v['type']} | default={v['default']} | range=[{v['minimum']}, {v['maximum']}] | {v['description']}"
        for k, v in schema.items()
    )


def detailed_extraction_requirements() -> str:
    """Return the detailed extraction rules used in every agent prompt."""

    return """
Detailed interpretation requirements:
1. Identify every supported DES setting mentioned in the user's message before deciding the action.
2. Extract exact numeric values, including approximate natural-language values such as "around 12", "about 3k", "half an hour", "a whole day", percentages, fractions, and simple arithmetic expressions.
3. Evaluate all mathematical expressions before returning updates. Examples: 1/3 -> 0.3333, 10*2 -> 20, 3k -> 3000.
4. Use minutes as the consistent time unit for all time-based schema values. Convert hours, days, and seconds into minutes before returning updates.
5. For arrival wording, map external incoming call timing to mean_iat only when the message gives or clearly implies inter-arrival timing.
6. For exponential arrival wording, distinguish rate from mean carefully:
   - "one call every 5 minutes" means mean_iat=5.
   - "3 calls per hour" is a rate, so convert to mean inter-arrival time: 60/3=20 minutes.
7. For resource/staffing wording, map only operator capacity to n_operators and nurse capacity to n_nurses. Do not invent other resources.
8. For call service-time wording, map low/minimum/shortest/quick-call bounds to call_low, typical/most likely/mode wording to call_mode, and high/maximum/longest/up-to wording to call_high.
9. For nurse consultation wording, map low/minimum/quick consult bounds to nurse_consult_low and high/maximum/up-to consult bounds to nurse_consult_high.
10. For callback wording, map probabilities, percentages, and fractions to callback_prob as a decimal between 0 and 1.
11. For run-length wording, map simulation duration to run_length in minutes. Examples: "whole day" -> 1440, "about 3k minutes" -> 3000.
12. For random-seed wording, map only explicit reproducibility or seed requests to random_seed.
13. Do not infer missing distribution parameters. If the user gives only a maximum, update only the high-bound parameter; if only a minimum, update only the low-bound parameter; if only a typical value, update only the mode/typical parameter available in the schema.
14. If a value is outside the allowed schema range, do not silently clamp it. Ask for clarification unless an obvious unit conversion brings it into range.
15. If the request mentions unsupported process-diagram concepts such as activities, routing matrices, sinks, abandonment, reneging, patience, queues, or extra resources, do not invent output fields. Only update supported schema keys, or ask a clarification that explains the current schema limitation.
16. Exits, sinks, arrival nodes, reneging nodes, and decision points are not supported output parameters in this schema. Do not include them in updates.
17. Pay attention to direction and wording in relative changes. "Increase nurses by 2" means add 2 to the current structured value if present, otherwise add 2 to the schema default.
18. If any information needed to choose a single schema key is ambiguous, missing, or illegible, use action=clarify and state the ambiguity explicitly.
19. Final updates must contain only schema keys and numeric values. Never return units, explanations, ranges, routing entries, resources, or unsupported process elements inside updates.
""".strip()


class TurnOutput(BaseModel):
    """Validated structured response expected from the LLM."""

    action: Literal["apply_updates", "clarify", "done", "terminate"]
    updates: Dict[str, float] = Field(default_factory=dict)
    clarification_question: str = ""
    mistake_risks: List[str] = Field(default_factory=list)
    reasoning_summary: str = ""

    @field_validator("action", mode="before")
    @classmethod
    def coerce_action(cls, value):
        normalised = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
        aliases = {
            "apply": "apply_updates",
            "update": "apply_updates",
            "updates": "apply_updates",
            "apply_update": "apply_updates",
            "ask_clarification": "clarify",
            "clarification": "clarify",
            "question": "clarify",
            "finished": "done",
            "complete": "done",
            "stop": "terminate",
            "failed": "terminate",
        }
        return aliases.get(normalised, normalised)

    @field_validator("updates", mode="before")
    @classmethod
    def coerce_updates(cls, value):
        if value is None or value == "":
            return {}
        if isinstance(value, str):
            parsed = _parse_mapping_literal(value)
            return parsed if isinstance(parsed, dict) else {}
        return value

    @field_validator("clarification_question", "reasoning_summary", mode="before")
    @classmethod
    def coerce_text(cls, value):
        return "" if value is None else str(value)

    @field_validator("mistake_risks", mode="before")
    @classmethod
    def coerce_mistake_risks(cls, value):
        if value is None or value == "":
            return []
        if isinstance(value, str):
            return [value]
        return value


def clarification_policy_text(allow_clarification: bool) -> str:
    """Return prompt instructions for enabling or disabling clarification."""

    if allow_clarification:
        return """
Clarification mode:
- Clarification is enabled.
- Ask a clarification question when there is a real ambiguity, missing context, or the message is genuinely irrelevant to the DES task.
""".strip()
    return """
Clarification mode:
- Clarification is disabled for this evaluation run.
- Do not return action=clarify.
- If the message contains enough information to make a plausible schema update, return action=apply_updates.
- If no supported schema update can be made safely, return action=terminate with empty updates.
""".strip()


def build_prompt(
        user_text: str,
        schema: Dict[str, Dict[str, Any]],
        prior_state: Dict[str, Any],
        prior_mistakes: Optional[List[str]],
        allow_clarification: bool = True,
) -> str:
    """Build the full instruction prompt sent to the interpreter model."""

    feedback = ""
    if prior_mistakes:
        feedback = """
Correction feedback from a previous failed attempt:
{mistakes}
Interpret this correction feedback carefully.
It may do either of two things:
1. explain what the previous attempt got wrong, and/or
2. refine or correct what the user actually wants.
If the correction feedback changes or sharpens the intended request, follow the corrected intent on this retry.
Do not ignore correction feedback just because the original user message is shorter or older.
""".format(mistakes="\n".join(f"- {m}" for m in prior_mistakes))

    return f"""
You are a fully LLM-based interpreter agent for a call-centre discrete-event simulation.

Your role:
- Interpret natural language into structured DES parameter updates.
- Apply updates directly when the meaning is reasonably clear.
- Ask a clarification question only when clarification mode is enabled and there is a real ambiguity, missing context, or the message is genuinely irrelevant to the DES task.
- If the message is irrelevant, explain what this agent does and guide the user back into the correct simulation context.

Current structured state:
{prior_state}

Schema:
{schema_as_text(schema)}
{feedback}

{detailed_extraction_requirements()}

{clarification_policy_text(allow_clarification)}

Return values for this schema:
- action: one of apply_updates, clarify, done, terminate
- updates: dictionary of schema_key -> numeric value
- clarification_question: empty unless action=clarify
- mistake_risks: downstream simulation risks if this prompt is handled wrongly
- reasoning_summary: very short summary

Relevant DES topics include:
- number of operators on duty
- number of nurses on duty
- mean time between incoming calls
- call duration low / mode / high
- callback probability
- nurse consultation duration
- simulation run length
- random seed

Core decision policy:
- Use only schema keys.
- Never invent parameters.
- If the user's wording is sufficient to map to one or more schema parameters, apply the update directly.
- Approximate wording is acceptable.
- Minor spelling mistakes, typos, informal wording, and messy phrasing are acceptable and should still be interpreted when the meaning is clear.
- If a message clearly refers to schema concepts like nurses, operators, calls, callback, consult time, arrival timing, seed, or run length, do NOT treat it as irrelevant just because it is informal or misspelled.
- If the prompt contains clear parameter intent plus values, prefer apply_updates over clarify.
- Only use clarify when clarification mode is enabled and there is a real ambiguity between multiple plausible schema mappings, or the message is genuinely outside DES scope.
- If clarification mode is disabled and the prompt is genuinely irrelevant, action must be terminate and updates must be empty.
- If clarification mode is enabled and the prompt is genuinely irrelevant, action must be clarify and updates must be empty.
- For genuinely irrelevant prompts, the clarification should be a helpful multi-line guidance block.
- For irrelevant guidance:
  1. briefly explain why the user's specific message does not describe a DES setting,
  2. explain what this agent is designed to do,
  3. give 2 or 3 example DES prompts,
  4. invite the user to rewrite their message in that context.
- Do not produce irrelevant guidance for prompts that already clearly mention simulation concepts.
- Correction feedback is very important:
  - If it says the prior mapping was wrong, avoid that mistake.
  - If it says the user actually wants a modified or refined update, follow that corrected intent.
  - On retry, treat correction feedback as newer than the earlier failed interpretation.
- If action=clarify then the clarification_question may be multi-line.
- Only the text under 'User message' is the original user request.

Examples that should be applied directly:
- "maybe have like 12 nurses on shift?" -> apply_updates with n_nurses=12
- "i want 12 nurses and 12 oepratora" -> apply_updates with n_nurses=12 and n_operators=12
- "operators should be around 18 ish" -> apply_updates with n_operators=18
- "callbacks should be around 0.65" -> apply_updates with callback_prob=0.65

Examples where retry feedback changes the intended output:
- Original user message: "i want 12 nurses and 12 operators"
- Feedback: "actually add 2 more nurses and 2 more operators"
- Correct retry result: apply_updates with n_nurses=14 and n_operators=14

Examples where clarify is appropriate:
- "make it 4 minutes" when it is genuinely unclear whether this means inter-arrival time or call duration
- "increase it a bit" when no target parameter is clear

Example of genuinely irrelevant handling:
Your message about lunch does not describe a call-centre simulation setting.
This agent is designed to configure a call-centre discrete-event simulation.
It can help with staffing, call timings, callback probability, consultation times, random seed, and run length.
Example: "set nurses to 12"
Example: "make the low call duration 4 minutes"
Example: "run the simulation for 2500 minutes"
Would you like help rewriting your message into that simulation context?

User message:
{user_text}
""".strip()


def sanitise_result(
        result: TurnOutput,
        user_text: str,
        schema: Dict[str, Dict[str, Any]],
        allow_clarification: bool = True,
) -> Dict[str, Any]:
    """Clean model output while preserving the configured clarification policy."""

    action = result.action if result.action in VALID_ACTIONS else "terminate"
    updates = {k: v for k, v in result.updates.items() if k in schema}
    question = (result.clarification_question or "").strip()
    risks = [r.strip() for r in result.mistake_risks if str(r).strip() and "<" not in str(r)]
    reasoning = (result.reasoning_summary or "").strip() or "No reasoning summary returned."

    if action != "clarify":
        question = ""
    elif updates:
        action, question = "apply_updates", ""
    elif not allow_clarification:
        action, question = "terminate", ""
    elif not question or question.lower() == user_text.lower():
        action, question = "terminate", ""

    if action == "apply_updates" and not updates:
        action = "terminate"

    return {
        "action": action,
        "updates": updates,
        "clarification_question": question,
        "mistake_risks": risks or [
            "If this prompt is mapped to the wrong parameter, later simulation behaviour and conclusions may be misleading."],
        "reasoning_summary": reasoning,
    }


def _strip_code_fence(text: str) -> str:
    stripped = (text or "").strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else stripped


def _remove_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL | re.IGNORECASE).strip()


def _normalise_payload_keys(payload: Dict[str, Any]) -> Dict[str, Any]:
    aliases = {
        "clarification": "clarification_question",
        "question": "clarification_question",
        "risks": "mistake_risks",
        "risk": "mistake_risks",
        "reasoning": "reasoning_summary",
        "summary": "reasoning_summary",
    }
    out = {}
    for key, value in payload.items():
        normalised_key = str(key).strip()
        out[aliases.get(normalised_key, normalised_key)] = value
    return out


def _parse_mapping_literal(text: str) -> Optional[Any]:
    stripped = _strip_code_fence(_remove_thinking(text))
    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(stripped)
        except Exception:
            pass
    return None


def _balanced_json_candidates(text: str) -> List[str]:
    candidates, stack, start = [], [], None
    for i, ch in enumerate(text):
        if ch == "{":
            if not stack:
                start = i
            stack.append(ch)
        elif ch == "}" and stack:
            stack.pop()
            if not stack and start is not None:
                candidates.append(text[start:i + 1])
                start = None
    return candidates


def _structured_candidates(raw: str) -> List[str]:
    text = _remove_thinking(raw)
    candidates = []
    candidates.append(_strip_code_fence(text))
    candidates.extend(
        block.strip()
        for block in re.findall(r"```(?:json|python)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
        if block.strip()
    )
    candidates.extend(_balanced_json_candidates(text))
    seen, unique = set(), []
    for candidate in candidates:
        if candidate and candidate not in seen:
            seen.add(candidate)
            unique.append(candidate)
    return unique


def _parse_structured_candidate(candidate: str) -> Optional[TurnOutput]:
    for parser in (json.loads, ast.literal_eval):
        try:
            payload = parser(candidate)
            if isinstance(payload, dict):
                return TurnOutput.model_validate(_normalise_payload_keys(payload))
        except Exception:
            pass
    return None


def _parse_scalar(text: str) -> Any:
    value = text.strip().strip(",")
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1]
    parsed = _parse_mapping_literal(value)
    if parsed is not None:
        return parsed
    if re.fullmatch(r"[-+]?\d+", value):
        return int(value)
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:e[-+]?\d+)?", value, re.IGNORECASE):
        return float(value)
    return value


def _parse_key_value_output(raw: str) -> Optional[TurnOutput]:
    text = _strip_code_fence(_remove_thinking(raw))
    payload: Dict[str, Any] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        match = re.match(r'^\s*-?\s*["\']?([A-Za-z_][\w ]*)["\']?\s*[:=]\s*(.*)$', line)
        if not match:
            i += 1
            continue
        key = match.group(1).strip().replace(" ", "_")
        value = match.group(2).strip()
        if key == "updates" and not value:
            updates = {}
            i += 1
            while i < len(lines):
                child = lines[i]
                child_match = re.match(r'^\s+(?:-\s*)?["\']?([A-Za-z_]\w*)["\']?\s*[:=]\s*(.+?)\s*$', child)
                if not child_match:
                    break
                updates[child_match.group(1)] = _parse_scalar(child_match.group(2))
                i += 1
            payload[key] = updates
            continue
        if not value and i + 1 < len(lines):
            next_line = lines[i + 1]
            if re.match(r"^\s+\S+", next_line):
                payload[key] = _parse_scalar(next_line)
                i += 2
                continue
        payload[key] = _parse_scalar(value)
        i += 1
    if not payload:
        return None
    return TurnOutput.model_validate(_normalise_payload_keys(payload))


def parse_turn_output(raw: str) -> TurnOutput:
    """Parse strict JSON or common structured fallbacks into ``TurnOutput``."""

    try:
        return TurnOutput.model_validate_json(raw)
    except ValidationError:
        for candidate in _structured_candidates(raw):
            parsed = _parse_structured_candidate(candidate)
            if parsed:
                return parsed
        parsed = _parse_key_value_output(raw)
        if parsed:
            return parsed
        raise


def interpret_turn(
        user_text: str,
        schema: Dict[str, Dict[str, Any]],
        prior_state: Dict[str, Any],
        model: str,
        prior_mistakes: Optional[List[str]] = None,
        temperature: float = 0.0,
        seed: int = FIXED_RANDOM_SEED,
        allow_clarification: bool = True,
        retry_on_limit: bool = False,
) -> Dict[str, Any]:
    """Interpret one user turn and return cleaned updates plus trace metadata."""

    prompt = build_prompt(user_text, schema, prior_state, prior_mistakes, allow_clarification=allow_clarification)
    raw = ""
    try:
        chat_fn = chat_with_limit_retry if retry_on_limit else lambda client, description, **kwargs: client.chat(
            **kwargs)
        raw = chat_fn(
            CLIENT,
            f"interpreter model {model}",
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format=TurnOutput.model_json_schema(),
            options={"temperature": temperature, "seed": seed},
        )["message"]["content"]
        cleaned = sanitise_result(parse_turn_output(raw), user_text, schema, allow_clarification=allow_clarification)
    except Exception as e:
        if retry_on_limit and is_retryable_ollama_limit_error(e):
            raise
        cleaned = {
            "action": "terminate",
            "updates": {},
            "clarification_question": "",
            "mistake_risks": ["The model call failed or did not return valid structured JSON."],
            "reasoning_summary": str(e),
        }

    p, c = estimate_tokens(prompt), estimate_tokens(raw)
    cleaned["_meta"] = {
        "model": model,
        "prompt_tokens_est": p,
        "completion_tokens_est": c,
        "total_tokens_est": p + c,
        "raw_output": raw,
        "seed": seed,
        "allow_clarification": allow_clarification,
        "retry_on_limit": retry_on_limit,
    }
    return cleaned
