"""Research-grade automated evaluation for the DES interpreter."""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd
from pydantic import BaseModel, Field

from interpreter_llm.llm_agent import chat_with_limit_retry, is_retryable_ollama_limit_error, make_ollama_client, ollama_host, ollama_list_with_limit_retry
from interpreter_llm.llm_agent import interpret_turn
from interpreter_llm.schema import DES_SCHEMA, EVAL_MODELS, FIXED_RANDOM_SEED
from interpreter_llm.session import materialise_full_config, normalise_updates, validate_updates
from phx_eval.prompts import AUTO_EVAL_PROMPTS
from phx_eval.tracing import get_phoenix_tracer


PARAMETERS = ["n_operators", "n_nurses", "mean_iat", "call_low", "call_mode", "call_high", "callback_prob", "nurse_consult_low", "nurse_consult_high", "run_length", "random_seed"]

MODEL_FALLBACKS = {
    "gpt-oss:120b-cloud": ["gpt-oss:120b-cloud", "gpt-oss:120b"],
    "deepseek-r1:671b": "deepseek-r1:671b deepseek-v3.1:671b deepseek-v3.2 deepseek-v4-pro deepseek-v4-flash nemotron-3-ultra qwen3-coder:480b minimax-m3 devstral-2:123b gpt-oss:120b".split(),
    "qwen3:235b-a22b": "qwen3:235b-a22b qwen3.5:397b qwen3-coder-next qwen3-coder:480b nemotron-3-super minimax-m3".split(),
}

CATEGORIES = [
    "Clear & Direct",
    "Natural Language",
    "Multi-Parameter Updates",
    "Ambiguous",
    "Missing Information / Missing Units",
    "Implicit Reasoning / Inference",
    "Misspellings & Typos",
    "Contradictory Instructions",
    "Synonyms & Rephrasing",
]
FAILURE_ROOT_CAUSES = ["Wrong Parameter", "Wrong Value", "Schema Violation", "Hallucination"]

FULL_TEMPERATURE_SWEEP = [0.0, 0.1, 0.2, 0.3, 0.5]
CATEGORY_ALIASES = {"Clear & Direct (Happy Path)": "Clear & Direct"}


class JudgeResponse(BaseModel):
    """Structured verdict returned by each LLM judge."""

    verdict: str = Field(description="Correct or Incorrect")
    failure_root_cause: str = Field(default="None", description="None, Wrong Parameter, Wrong Value, Schema Violation, or Hallucination")
    reason: str = ""

    @property
    def correct(self) -> bool:
        return self.verdict.strip().lower().startswith("correct")


@dataclass
class AutoEvalConfig:
    """Runtime settings for automated interpreter evaluation."""

    interpreter_model: str
    interpreter_models: List[str]
    judge_primary_model: str
    judge_secondary_model: str
    judge_tiebreaker_model: str
    temperature: float
    temperatures: List[float]
    pass_at_k: int
    prompt_variants_per_category: int
    project_name: str
    output_root: Path
    categories: List[str]
    parameters: List[str]
    progress_every: int
    save_audit_outputs: bool
    allow_clarification: bool


def _env_value(name: str, default: Any, cast):
    try:
        return cast(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    return _env_value(name, default, int)


def _env_float_list(name: str, default: List[float]) -> List[float]:
    raw = os.getenv(name, "")
    values = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            values.append(float(item))
        except ValueError:
            continue
    return values or default


def _env_list(name: str, default: List[str]) -> List[str]:
    raw = os.getenv(name, "")
    values = [x.strip() for x in raw.split(",") if x.strip()]
    return values or default


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "y"}


def load_auto_eval_config() -> AutoEvalConfig:
    """Load automated evaluation settings from environment variables."""

    pass_at_k = max(1, _env_int("AUTO_EVAL_PASS_AT_K", 3))
    temperatures = _env_float_list("AUTO_EVAL_TEMPERATURES", FULL_TEMPERATURE_SWEEP)
    interpreter_models = _env_list(
        "AUTO_EVAL_INTERPRETER_MODELS",
        [os.getenv("AUTO_EVAL_INTERPRETER_MODEL", "")] if os.getenv("AUTO_EVAL_INTERPRETER_MODEL") else EVAL_MODELS,
    )
    return AutoEvalConfig(
        interpreter_model=interpreter_models[0],
        interpreter_models=interpreter_models,
        judge_primary_model=os.getenv("JUDGE_PRIMARY_MODEL", "gpt-oss:120b-cloud"),
        judge_secondary_model=os.getenv("JUDGE_SECONDARY_MODEL", "deepseek-r1:671b"),
        judge_tiebreaker_model=os.getenv("JUDGE_TIEBREAKER_MODEL", "qwen3:235b-a22b"),
        temperature=temperatures[0],
        temperatures=temperatures,
        pass_at_k=pass_at_k,
        prompt_variants_per_category=_env_int("AUTO_EVAL_PROMPT_VARIANTS_PER_CATEGORY", 25),
        project_name=os.getenv("AUTO_EVAL_PROJECT_NAME", "des-interpreter-llm"),
        output_root=Path(os.getenv("AUTO_EVAL_OUTPUT_ROOT", "Pheonix_data")),
        categories=_env_list("AUTO_EVAL_CATEGORIES", CATEGORIES),
        parameters=_env_list("AUTO_EVAL_PARAMETERS", PARAMETERS),
        progress_every=max(1, _env_int("AUTO_EVAL_PROGRESS_EVERY", 1)),
        save_audit_outputs=_env_flag("AUTO_EVAL_SAVE_AUDIT"),
        allow_clarification=_env_flag("AUTO_EVAL_ALLOW_CLARIFICATION"),
    )


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _temperature_label(value: float) -> str:
    return f"{float(value):.1f}"


def _ollama_models_from_response(response: Any) -> List[str]:
    """Extract model names from dict-style or object-style Ollama responses."""

    models = response.get("models", []) if isinstance(response, dict) else getattr(response, "models", [])
    return sorted(
        name
        for model in models
        for name in [model.get("model") or model.get("name") if isinstance(model, dict) else getattr(model, "model", None) or getattr(model, "name", None)]
        if name
    )


def generate_prompt_dataset(
    parameters: Optional[List[str]] = None,
    categories: Optional[List[str]] = None,
    variants_per_category: int = 30,
) -> pd.DataFrame:
    """Load static labelled prompts while keeping expected answers hidden."""

    selected_parameters = set(parameters or PARAMETERS)
    selected_categories = list(categories or CATEGORIES)
    rows = []
    for source_order, row in enumerate(AUTO_EVAL_PROMPTS):
        normalized_category = CATEGORY_ALIASES.get(row["category"], row["category"])
        if row["expected_parameter"] in selected_parameters and normalized_category in selected_categories:
            rows.append({**row, "category": normalized_category, "_source_order": source_order})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["prompt_text", "expected_parameter", "category"])
    df["_category_order"] = pd.Categorical(df["category"], categories=selected_categories, ordered=True)
    df = df.sort_values(["_category_order", "_source_order"]).drop(columns=["_category_order", "_source_order"])
    return df.groupby("category", sort=False).head(max(1, variants_per_category)).reset_index(drop=True)


def _candidate_models(requested_model: str) -> List[str]:
    candidates = list(MODEL_FALLBACKS.get(requested_model, [requested_model]))
    if requested_model.endswith("-cloud"):
        candidates.append(requested_model[:-6])
    if requested_model == "gpt-oss:120b-cloud":
        candidates.append("gpt-oss:120b")
    return list(dict.fromkeys(candidates))


def _resolve_model_alias(requested_model: str, available: Iterable[str]) -> str:
    available_set = set(available)
    for candidate in _candidate_models(requested_model):
        if candidate in available_set:
            return candidate
    return requested_model


def _chat_access_error(client, model: str) -> Optional[str]:
    try:
        chat_with_limit_retry(
            client,
            f"preflight chat for {model}",
            model=model,
            messages=[{"role": "user", "content": "Reply OK only."}],
            options={"temperature": 0, "num_predict": 1, "seed": FIXED_RANDOM_SEED},
        )
        return None
    except Exception as exc:
        return str(exc).replace("\n", " ")


def preflight_auto_eval_models(config: AutoEvalConfig) -> Dict[str, str]:
    """Resolve and validate interpreter and judge models before evaluation starts."""

    requested = list(dict.fromkeys([
        *config.interpreter_models,
        config.judge_primary_model,
        config.judge_secondary_model,
        config.judge_tiebreaker_model,
    ]))
    if _env_flag("OLLAMA_SKIP_MODEL_CHECK"):
        print("Skipping Ollama model availability check because OLLAMA_SKIP_MODEL_CHECK is set.")
        return {model: model for model in requested}

    client = make_ollama_client()
    try:
        available = _ollama_models_from_response(ollama_list_with_limit_retry(client, "Ollama model list"))
    except Exception as exc:
        raise RuntimeError(
            "Could not list models from the configured Ollama endpoint.\n"
            f"OLLAMA_HOST is currently: {ollama_host()}\n\n"
            "For Ollama Cloud direct API access, set OLLAMA_HOST=https://ollama.com and OLLAMA_API_KEY.\n"
            "You can also put those values in the project's .env file."
        ) from exc

    available_set = set(available)
    resolved: Dict[str, str] = {}
    missing: Dict[str, List[str]] = {}
    inaccessible: Dict[str, List[Tuple[str, str]]] = {}
    access_cache: Dict[str, Optional[str]] = {}
    skip_access_check = _env_flag("OLLAMA_SKIP_MODEL_ACCESS_CHECK")

    for requested_model in requested:
        candidates = [m for m in _candidate_models(requested_model) if m in available_set]
        if not candidates:
            missing[requested_model] = _candidate_models(requested_model)
            continue

        if skip_access_check:
            resolved[requested_model] = candidates[0]
            continue

        failures = []
        for candidate in candidates:
            if candidate not in access_cache:
                access_cache[candidate] = _chat_access_error(client, candidate)
            error = access_cache[candidate]
            if error is None:
                resolved[requested_model] = candidate
                break
            failures.append((candidate, error))
        else:
            inaccessible[requested_model] = failures

    if missing or inaccessible:
        available_text = "\n".join(f"  - {m}" for m in available) if available else "  - <none>"
        missing_text = "\n".join(
            f"  - {model}: tried {', '.join(candidates)}"
            for model, candidates in missing.items()
        )
        inaccessible_text = "\n".join(
            f"  - {model}: " + "; ".join(f"{candidate} -> {reason}" for candidate, reason in failures)
            for model, failures in inaccessible.items()
        )
        problem_sections = []
        if missing_text:
            problem_sections.append("Not listed by Ollama Cloud:\n" + missing_text)
        if inaccessible_text:
            problem_sections.append("Listed but not callable by this account:\n" + inaccessible_text)
        raise RuntimeError(
            "The automated evaluation cannot start because no available/callable model could be resolved for every interpreter/judge role.\n\n"
            + "\n\n".join(problem_sections)
            + f"\n\nOLLAMA_HOST is currently: {ollama_host()}\n\n"
            "Available models reported by this endpoint:\n"
            f"{available_text}\n\n"
            "You can override any role in .env, for example:\n"
            "  JUDGE_PRIMARY_MODEL=gpt-oss:120b\n"
            "  JUDGE_SECONDARY_MODEL=<available-model-name>\n"
            "  JUDGE_TIEBREAKER_MODEL=<available-model-name>"
        )

    print(f"Ollama preflight OK. Resolved {len(set(resolved.values()))} automated evaluation model(s).")
    return resolved


def _run_interpreter_once(prompt_text: str, model: str, temperature: float, allow_clarification: bool) -> Dict[str, Any]:
    started = time.time()
    result = interpret_turn(
        prompt_text,
        DES_SCHEMA,
        {},
        model,
        temperature=temperature,
        allow_clarification=allow_clarification,
        retry_on_limit=True,
    )
    updates = normalise_updates(result.get("updates", {}), DES_SCHEMA)
    proposed_updates = dict(updates)
    updates, validation_errors = validate_updates(updates, {})
    action = result.get("action", "terminate")
    clarification_text = result.get("clarification_question", "")

    if validation_errors:
        action = "clarify" if allow_clarification else "terminate"
        clarification_text = "\n".join(validation_errors) if allow_clarification else ""
        updates = {}

    return {
        "action": action,
        "updates": updates,
        "proposed_updates": proposed_updates,
        "clarification_requested": action == "clarify",
        "clarification_text": clarification_text,
        "reasoning_summary": result.get("reasoning_summary", ""),
        "mistake_risks": result.get("mistake_risks", []),
        "final_config": materialise_full_config(updates),
        "latency_ms": int((time.time() - started) * 1000),
        "prompt_tokens_est": result.get("_meta", {}).get("prompt_tokens_est", 0),
        "completion_tokens_est": result.get("_meta", {}).get("completion_tokens_est", 0),
        "total_tokens_est": result.get("_meta", {}).get("total_tokens_est", 0),
        "raw_output": result.get("_meta", {}).get("raw_output", ""),
        "temperature": temperature,
        "model": model,
        "allow_clarification": allow_clarification,
    }


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    raw = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        raw = fence.group(1).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start != -1 and end != -1 and end > start:
        raw = raw[start:end + 1]
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _judge_prompt(
    prompt_text: str,
    expected_parameter: str,
    category: str,
    expected_action: str,
    expected_updates: Dict[str, Any],
    interpreter_output: Dict[str, Any],
) -> str:
    return f"""
You are judging a DES Interpreter Agent output.

Return ONLY JSON with:
- verdict: "Correct" or "Incorrect"
- failure_root_cause: "None", "Wrong Parameter", "Wrong Value", "Schema Violation", or "Hallucination"
- reason: short explanation

Evaluation rules:
- The expected parameter label is the primary parameter the prompt is testing.
- This is a parameter-update evaluation. The main question is whether the agent produced the expected schema update.
- If expected_action is "apply_updates", verdict must be "Correct" only when the interpreter applied all expected updates with numerically equivalent values.
- If expected_action is "apply_updates" and the interpreter asked a clarification question, changed nothing, or updated the wrong parameter, verdict must be "Incorrect".
- If expected_action is "clarify", only then may a relevant clarification question be considered correct.
- Do not penalize tiny int/float formatting differences such as 12 vs 12.0.
- Penalize wrong schema keys, missing required updates, unsupported invented keys, unsafe updates, or irrelevant clarification.
- If verdict is "Correct", failure_root_cause must be "None".
- If verdict is "Incorrect", choose exactly one failure_root_cause:
  - "Wrong Parameter": the agent updated/predicted the wrong supported schema parameter, updated multiple parameters when it should not, or changed nothing when a parameter should have been updated.
  - "Wrong Value": the agent selected the right parameter but used the wrong number, unit conversion, probability scale, or arithmetic result.
  - "Schema Violation": the agent produced an invalid type/range/value or rejected a valid in-range update because of schema/range handling.
  - "Hallucination": the agent invented unsupported schema keys, unsupported concepts, or output fields not in the DES schema.
- Do not use "Missing Parameter" as a root cause; classify that as "Wrong Parameter".

User prompt:
{prompt_text}

Prompt category:
{category}

Expected parameter:
{expected_parameter}

Expected action:
{expected_action}

Expected updates JSON:
{_json_dumps(expected_updates)}

Interpreter output JSON:
{_json_dumps(interpreter_output)}
""".strip()


def call_judge(
    judge_name: str,
    requested_model: str,
    resolved_model: str,
    prompt_text: str,
    expected_parameter: str,
    category: str,
    expected_action: str,
    expected_updates: Dict[str, Any],
    interpreter_output: Dict[str, Any],
) -> Dict[str, Any]:
    """Ask one LLM judge to score an interpreter output against hidden expectations."""

    started = time.time()
    prompt = _judge_prompt(prompt_text, expected_parameter, category, expected_action, expected_updates, interpreter_output)
    raw = ""
    try:
        raw = chat_with_limit_retry(
            make_ollama_client(),
            f"{judge_name} judge model {resolved_model}",
            model=resolved_model,
            messages=[{"role": "user", "content": prompt}],
            format=JudgeResponse.model_json_schema(),
            options={"temperature": 0, "seed": FIXED_RANDOM_SEED},
        )["message"]["content"]
        payload = _extract_json_object(raw) or {}
        parsed = JudgeResponse.model_validate(payload)
        verdict = "Correct" if parsed.correct else "Incorrect"
        root_cause = _normalise_root_cause(parsed.failure_root_cause, verdict == "Correct")
        reason, error = parsed.reason, ""
    except Exception as exc:
        if is_retryable_ollama_limit_error(exc):
            raise
        verdict, root_cause, reason, error = "Incorrect", "Schema Violation", f"Judge call failed: {exc}", str(exc)

    return {
        "judge_name": judge_name,
        "requested_model": requested_model,
        "resolved_model": resolved_model,
        "verdict": verdict,
        "correct": verdict == "Correct",
        "failure_root_cause": root_cause,
        "reason": reason,
        "raw_response": raw,
        "error": error,
        "latency_ms": int((time.time() - started) * 1000),
    }


def _normalise_root_cause(value: Any, correct: bool) -> str:
    if correct:
        return "None"
    raw = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    aliases = {
        "wrong parameter": "Wrong Parameter",
        "wrong param": "Wrong Parameter",
        "missing parameter": "Wrong Parameter",
        "missing param": "Wrong Parameter",
        "no update": "Wrong Parameter",
        "none": "Wrong Parameter",
        "wrong value": "Wrong Value",
        "bad value": "Wrong Value",
        "incorrect value": "Wrong Value",
        "schema violation": "Schema Violation",
        "validation error": "Schema Violation",
        "range violation": "Schema Violation",
        "invalid schema": "Schema Violation",
        "hallucination": "Hallucination",
        "hallucinated": "Hallucination",
        "unsupported key": "Hallucination",
    }
    return aliases.get(raw, "Wrong Parameter")


def _majority_vote(judges: List[Dict[str, Any]]) -> Tuple[str, bool, bool, str]:
    votes = [j["correct"] for j in judges]
    correct_votes = sum(1 for vote in votes if vote)
    final_correct = correct_votes >= 2 if len(votes) == 3 else all(votes)
    agreement = len(set(votes[:2])) == 1 if len(votes) >= 2 else True
    if final_correct:
        return "Correct", True, agreement, "None"

    incorrect_causes = [
        _normalise_root_cause(j.get("failure_root_cause"), False)
        for j in judges
        if not j.get("correct")
    ]
    counts = {cause: incorrect_causes.count(cause) for cause in FAILURE_ROOT_CAUSES}
    root_cause = max(FAILURE_ROOT_CAUSES, key=lambda cause: (counts[cause], -FAILURE_ROOT_CAUSES.index(cause)))
    return "Incorrect", False, agreement, root_cause


def _predicted_parameter_label(updates: Dict[str, Any], clarification_requested: bool) -> str:
    keys = sorted(updates)
    if len(keys) == 1:
        return keys[0]
    if len(keys) > 1:
        return "multiple_updates"
    return "clarification" if clarification_requested else "none"


def evaluate_prompt_row(
    row: Dict[str, Any],
    config: AutoEvalConfig,
    resolved_models: Dict[str, str],
    tracer,
    trial_index: int,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run the agent and judges for one prompt row."""

    prompt_text = row["prompt_text"]
    expected_updates = json.loads(row["expected_updates"])
    pass_index = trial_index + 1
    temperature_label = _temperature_label(config.temperature)
    run_id = f"auto_{row['prompt_id']}_temp{temperature_label}_t{trial_index}_{uuid.uuid4().hex[:6]}"

    with tracer.start_as_current_span(
        "DES.AutoEval.Prompt",
        attributes={
            "run_id": run_id,
            "prompt_id": row["prompt_id"],
            "prompt_text": prompt_text,
            "expected_parameter": row["expected_parameter"],
            "category": row["category"],
            "expected_action": row["expected_action"],
            "expected_updates": row["expected_updates"],
            "interpreter_model": resolved_models.get(config.interpreter_model, config.interpreter_model),
            "trial_index": trial_index,
            "pass_index": pass_index,
            "temperature": config.temperature,
            "temperature_label": temperature_label,
            "allow_clarification": config.allow_clarification,
        },
    ) as span:
        # The agent only receives prompt_text. Expected labels stay inside the evaluator
        # and are used after the response for judging and analytics.
        interpreter_output = _run_interpreter_once(
            prompt_text,
            resolved_models.get(config.interpreter_model, config.interpreter_model),
            config.temperature,
            config.allow_clarification,
        )

        judge_specs = [
            ("primary", config.judge_primary_model),
            ("secondary", config.judge_secondary_model),
        ]
        judges = []
        for judge_name, requested_model in judge_specs:
            judge = call_judge(
                judge_name,
                requested_model,
                resolved_models.get(requested_model, requested_model),
                prompt_text,
                row["expected_parameter"],
                row["category"],
                row["expected_action"],
                expected_updates,
                interpreter_output,
            )
            judge["run_id"] = run_id
            judge["prompt_id"] = row["prompt_id"]
            judge["temperature"] = config.temperature
            judge["temperature_label"] = temperature_label
            judges.append(judge)

        if judges[0]["correct"] != judges[1]["correct"]:
            judge = call_judge(
                "tie_breaker",
                config.judge_tiebreaker_model,
                resolved_models.get(config.judge_tiebreaker_model, config.judge_tiebreaker_model),
                prompt_text,
                row["expected_parameter"],
                row["category"],
                row["expected_action"],
                expected_updates,
                interpreter_output,
            )
            judge["run_id"] = run_id
            judge["prompt_id"] = row["prompt_id"]
            judge["temperature"] = config.temperature
            judge["temperature_label"] = temperature_label
            judges.append(judge)

        judge_rows = judges
        final_verdict, final_correct, judge_agreement, final_failure_root_cause = _majority_vote(judges)

        result_row = {
            "run_id": run_id,
            "trial_index": trial_index,
            "pass_index": pass_index,
            "temperature": config.temperature,
            "temperature_label": temperature_label,
            "prompt_id": row["prompt_id"],
            "prompt_text": prompt_text,
            "category": row["category"],
            "expected_parameter": row["expected_parameter"],
            "expected_action": row["expected_action"],
            "expected_updates": row["expected_updates"],
            "interpreter_model": interpreter_output["model"],
            "allow_clarification": interpreter_output["allow_clarification"],
            "interpreter_action": interpreter_output["action"],
            "interpreter_updates": _json_dumps(interpreter_output["updates"]),
            "predicted_parameter": _predicted_parameter_label(
                interpreter_output["updates"],
                interpreter_output["clarification_requested"],
            ),
            "clarification_requested": interpreter_output["clarification_requested"],
            "clarification_text": interpreter_output["clarification_text"],
            "final_verdict": final_verdict,
            "correct": final_correct,
            "failure_root_cause": final_failure_root_cause,
            "judge_agreement": judge_agreement,
            "latency_ms": interpreter_output["latency_ms"],
            "prompt_tokens_est": interpreter_output["prompt_tokens_est"],
            "completion_tokens_est": interpreter_output["completion_tokens_est"],
            "total_tokens_est": interpreter_output["total_tokens_est"],
            "raw_interpreter_output": interpreter_output["raw_output"],
        }
        for key, value in result_row.items():
            span.set_attribute(key, _json_dumps(value) if isinstance(value, (dict, list)) else value)

    return result_row, judge_rows


def _summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    columns = [group_col, "Total Prompts", "Correct", "Incorrect", "Accuracy %"]
    if df.empty:
        return pd.DataFrame(columns=columns)
    out = df.groupby(group_col, dropna=False)["correct"].agg(**{"Total Prompts": "size", "Correct": "sum"}).reset_index()
    out["Correct"] = out["Correct"].astype(int)
    out["Incorrect"] = out["Total Prompts"] - out["Correct"]
    out["Accuracy %"] = (out["Correct"] / out["Total Prompts"] * 100).round(2)
    return out[columns].sort_values(group_col).reset_index(drop=True)


def _best_prompt_rows(attempt_df: pd.DataFrame) -> pd.DataFrame:
    """Return one final row per prompt for cumulative Pass@K analytics."""
    if attempt_df.empty:
        return attempt_df

    order_cols = [col for col in ["temperature", "prompt_id", "pass_index", "trial_index"] if col in attempt_df.columns]
    group_cols = [col for col in ["temperature", "prompt_id"] if col in attempt_df.columns]
    if not group_cols:
        group_cols = ["prompt_id"]
    ordered = attempt_df.sort_values(order_cols)
    rows = []
    for _, group in ordered.groupby(group_cols, sort=False):
        correct_rows = group[group["correct"] == True]
        selected = correct_rows.iloc[0] if not correct_rows.empty else group.iloc[-1]
        rows.append(selected.to_dict())
    return pd.DataFrame(rows).reset_index(drop=True)


def _cross_matrix(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    pivot = df.pivot_table(
        index="expected_parameter",
        columns="category",
        values="correct",
        aggfunc=lambda x: round(float(x.mean()) * 100, 2),
        fill_value=0.0,
    )
    return pivot.reset_index().rename(columns={"expected_parameter": "Parameter"})


def _cross_matrix_for_csv(cross_matrix: pd.DataFrame) -> pd.DataFrame:
    if cross_matrix.empty:
        return cross_matrix
    export = cross_matrix.copy()
    for column in export.columns:
        if column != "Parameter":
            export[column] = export[column].map(_format_percent)
    return export


def _confusion_matrix(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    rows = [p for p in PARAMETERS if p in set(df["expected_parameter"])]
    rows += sorted(set(df["expected_parameter"]) - set(rows))
    special_cols = ["multiple_updates", "clarification", "none"]
    predicted_values = set(df["predicted_parameter"])
    cols = [p for p in PARAMETERS if p in predicted_values]
    cols += [p for p in special_cols if p in predicted_values]
    cols += sorted(predicted_values - set(cols))
    matrix = pd.crosstab(df["expected_parameter"], df["predicted_parameter"])
    matrix = matrix.reindex(index=rows, columns=cols, fill_value=0)
    return matrix.reset_index().rename(columns={"expected_parameter": "Expected"})


def _clarification_summary(df: pd.DataFrame) -> pd.DataFrame:
    columns = ["Category", "Total Prompts", "Clarification Requested", "Clarification Rate %"]
    if df.empty:
        return pd.DataFrame(columns=columns)
    out = df.groupby("category")["clarification_requested"].agg(**{"Total Prompts": "size", "Clarification Requested": "sum"}).reset_index()
    out["Clarification Requested"] = out["Clarification Requested"].astype(int)
    out["Clarification Rate %"] = (out["Clarification Requested"] / out["Total Prompts"] * 100).round(2)
    return out.rename(columns={"category": "Category"})[columns].sort_values("Category").reset_index(drop=True)


def _judge_agreement_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame([{"Total Judged Prompts": 0, "Judge Agreement Rate %": 0.0, "Tie Breaker Invoked": 0}])
    judged = df[df["clarification_requested"] == False]
    total = len(judged)
    agreement_count = int(judged["judge_agreement"].sum()) if total else 0
    return pd.DataFrame([{
        "Total Judged Prompts": total,
        "Judge Agreement Rate %": round((agreement_count / total) * 100, 2) if total else 0.0,
        "Tie Breaker Invoked": int(total - agreement_count),
    }])


def _judge_pair_agreement_summary(judge_df: pd.DataFrame) -> pd.DataFrame:
    columns = ["Judge Pair", "Comparisons", "Agreed", "Agreement %"]
    if judge_df.empty:
        return pd.DataFrame(columns=columns)
    wide = judge_df.pivot_table(index="run_id", columns="judge_name", values="verdict", aggfunc="last")
    pair_specs = [
        ("primary", "secondary", "Primary vs Secondary"),
        ("primary", "tie_breaker", "Primary vs Tie-breaker"),
        ("secondary", "tie_breaker", "Secondary vs Tie-breaker"),
    ]
    rows = []
    for left, right, label in pair_specs:
        if left not in wide or right not in wide:
            continue
        pair = wide[[left, right]].dropna()
        comparisons = len(pair)
        if comparisons:
            agreed = int((pair[left] == pair[right]).sum())
            rows.append({
                "Judge Pair": label,
                "Comparisons": comparisons,
                "Agreed": agreed,
                "Agreement %": round((agreed / comparisons) * 100, 2),
            })
    return pd.DataFrame(rows, columns=columns)


def _failure_root_cause_summary(df: pd.DataFrame) -> pd.DataFrame:
    failures = [] if df.empty else [_normalise_root_cause(v, False) for v in df.loc[df["correct"] == False, "failure_root_cause"]]
    counts = pd.Series(failures, dtype=object).value_counts()
    return pd.DataFrame({"Failure Root Cause": FAILURE_ROOT_CAUSES, "Count": [int(counts.get(c, 0)) for c in FAILURE_ROOT_CAUSES]})


def _try_import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        return None


def _format_percent(value: Any) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{numeric:.0f}%" if numeric.is_integer() else f"{numeric:.1f}%"


def _ordered_temperature_labels(temperatures: List[float]) -> List[str]:
    return [_temperature_label(value) for value in temperatures]


def _ordered_values_from_column(df: pd.DataFrame, column: str, preferred_order: List[str]) -> List[str]:
    present = set(df[column]) if not df.empty and column in df else set()
    ordered = [value for value in preferred_order if value in present]
    ordered += sorted(present - set(ordered))
    return ordered


def _accuracy_temperature_matrix(
    df: pd.DataFrame,
    index_col: str,
    output_col: str,
    row_order: List[str],
    temperature_labels: List[str],
) -> pd.DataFrame:
    columns = [output_col, *temperature_labels]
    if df.empty:
        return pd.DataFrame(columns=columns)

    pivot = df.pivot_table(
        index=index_col,
        columns="temperature_label",
        values="correct",
        aggfunc=lambda x: round(float(x.mean()) * 100, 2),
        fill_value=0.0,
    )
    rows = _ordered_values_from_column(df, index_col, row_order)
    pivot = pivot.reindex(index=rows, columns=temperature_labels, fill_value=0.0)
    return pivot.reset_index().rename(columns={index_col: output_col})


def _overall_accuracy_by_temperature(df: pd.DataFrame, temperature_labels: List[str]) -> pd.DataFrame:
    rows = []
    for label in temperature_labels:
        group = df[df["temperature_label"] == label] if not df.empty else pd.DataFrame()
        total = len(group)
        correct = int(group["correct"].sum()) if total else 0
        rows.append({
            "Temperature": label,
            "Total Prompts": total,
            "Correct": correct,
            "Incorrect": total - correct,
            "Accuracy %": round((correct / total) * 100, 2) if total else 0.0,
        })
    return pd.DataFrame(rows)


def _failure_root_cause_temperature_matrix(df: pd.DataFrame, temperature_labels: List[str]) -> pd.DataFrame:
    matrix = pd.DataFrame(0, index=FAILURE_ROOT_CAUSES, columns=temperature_labels)
    if not df.empty:
        failures = df[df["correct"] == False]
        for label, group in failures.groupby("temperature_label"):
            if label not in matrix.columns:
                continue
            counts = [
                _normalise_root_cause(value, False)
                for value in group.get("failure_root_cause", [])
            ]
            for cause in FAILURE_ROOT_CAUSES:
                matrix.loc[cause, label] = counts.count(cause)
    return matrix.reset_index().rename(columns={"index": "Failure Root Cause"})


def _save_matrix_heatmap(
    data: pd.DataFrame,
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    cmap: str,
    cbar_label: str,
    *,
    vmin: float = 0,
    vmax: Optional[float] = None,
    xrot: int = 0,
    font_size: int = 10,
    fig_width: Optional[float] = None,
    fig_height: Optional[float] = None,
    formatter=None,
    text_color=None,
) -> None:
    plt = _try_import_matplotlib()
    if plt is None or data.empty:
        return
    vmax = max(1, float(data.to_numpy().max())) if vmax is None else vmax
    formatter = formatter or (lambda value: str(value))
    text_color = text_color or (lambda value, limit: "#111111")
    fig_width = fig_width or max(8.5, 1.15 * len(data.columns) + 3.6)
    fig_height = fig_height or max(4.8, 0.58 * len(data.index) + 2.2)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height), facecolor="white")
    image = ax.imshow(data, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=20, fontweight="bold", loc="left", pad=18)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(range(len(data.columns)))
    ax.set_xticklabels(data.columns, rotation=xrot, ha="right" if xrot else "center", fontsize=9 if xrot else 10)
    ax.set_yticks(range(len(data.index)))
    ax.set_yticklabels(data.index, fontsize=9 if font_size < 10 else 10)
    ax.tick_params(length=0)
    for row_idx, row_label in enumerate(data.index):
        for col_idx, col_label in enumerate(data.columns):
            value = data.loc[row_label, col_label]
            ax.text(
                col_idx,
                row_idx,
                formatter(value),
                ha="center",
                va="center",
                color=text_color(value, vmax),
                fontsize=font_size,
                fontweight="bold" if font_size >= 8 else "normal",
            )
    ax.set_xticks([x - 0.5 for x in range(1, len(data.columns))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(data.index))], minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, fraction=0.035, pad=0.04, label=cbar_label)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _save_accuracy_temperature_heatmap(matrix: pd.DataFrame, path: Path, title: str, y_label: str) -> None:
    if matrix.empty:
        return
    data = matrix.set_index(matrix.columns[0]).astype(float)
    _save_matrix_heatmap(
        data,
        path,
        title,
        "Temperature",
        y_label,
        "RdYlGn",
        "Accuracy %",
        vmax=100,
        formatter=_format_percent,
        text_color=lambda value, _: "white" if float(value) < 45 else "#111111",
    )


def _save_overall_accuracy_temperature_plot(overall_summary: pd.DataFrame, path: Path) -> None:
    plt = _try_import_matplotlib()
    if plt is None or overall_summary.empty:
        return

    x = overall_summary["Temperature"].astype(float).tolist()
    y = overall_summary["Accuracy %"].astype(float).tolist()
    fig, ax = plt.subplots(figsize=(10.5, 5.8), facecolor="white")
    ax.plot(x, y, marker="o", linewidth=2.8, color="#5A9CF3")
    ax.set_title("Overall Accuracy vs Temperature", fontsize=20, fontweight="bold", loc="left", pad=18)
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Accuracy %")
    ax.set_ylim(0, 100)
    ax.set_xticks(x)
    ax.set_xticklabels([_temperature_label(value) for value in x])
    try:
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: _format_percent(value)))
    except Exception:
        pass
    ax.grid(axis="y", linestyle=(0, (2, 3)), color="#E2E6EA", linewidth=1)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _temperature_file_suffix(label: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-z]+", "_", label).strip("_")
    return cleaned or "unknown"


def _agent_model_folder_name(model: str) -> str:
    cleaned = model.replace("/", "_").strip()
    return f"Agent Evaluation using {cleaned}"


def _annotation_font_size(row_count: int, col_count: int) -> int:
    if row_count >= 10 or col_count >= 10:
        return 7
    if row_count >= 7 or col_count >= 7:
        return 8
    return 10


def _save_cross_matrix_heatmaps_by_temperature(
    df: pd.DataFrame,
    temperature_labels: List[str],
    output_dir: Path,
) -> List[Path]:
    if df.empty:
        return []
    parameters = _ordered_values_from_column(df, "expected_parameter", PARAMETERS)
    categories = _ordered_values_from_column(df, "category", CATEGORIES)
    if not parameters or not categories:
        return []

    saved_paths: List[Path] = []
    font_size = _annotation_font_size(len(parameters), len(categories))
    fig_width = max(10.0, 0.95 * len(categories) + 4.2)
    fig_height = max(6.0, 0.62 * len(parameters) + 3.0)

    for label in temperature_labels:
        subset = df[df["temperature_label"] == label]
        pivot = subset.pivot_table(
            index="expected_parameter",
            columns="category",
            values="correct",
            aggfunc=lambda x: round(float(x.mean()) * 100, 2),
            fill_value=0.0,
        )
        data = pivot.reindex(index=parameters, columns=categories, fill_value=0.0)
        path = output_dir / f"cross_matrix_heatmap_temp_{_temperature_file_suffix(label)}.png"
        _save_matrix_heatmap(
            data,
            path,
            f"Parameter x Prompt Category Heatmap (T={label})",
            "Prompt Category",
            "Parameter",
            "RdYlGn",
            "Accuracy %",
            vmax=100,
            xrot=45,
            font_size=font_size,
            fig_width=fig_width,
            fig_height=fig_height,
            formatter=_format_percent,
            text_color=lambda value, _: "white" if float(value) < 45 else "#111111",
        )
        saved_paths.append(path)

    return saved_paths


def _save_confusion_matrix_heatmaps_by_temperature(
    df: pd.DataFrame,
    temperature_labels: List[str],
    output_dir: Path,
) -> List[Path]:
    if df.empty:
        return []

    rows = _ordered_values_from_column(df, "expected_parameter", PARAMETERS)
    special_cols = ["multiple_updates", "clarification", "none"]
    predicted_values = set(df["predicted_parameter"])
    cols = [p for p in PARAMETERS if p in predicted_values]
    cols += [p for p in special_cols if p in predicted_values]
    cols += sorted(predicted_values - set(cols))
    if not rows or not cols:
        return []

    matrices = []
    max_count = 0
    for label in temperature_labels:
        subset = df[df["temperature_label"] == label]
        matrix = pd.crosstab(subset["expected_parameter"], subset["predicted_parameter"])
        matrix = matrix.reindex(index=rows, columns=cols, fill_value=0)
        matrices.append((label, matrix))
        if matrix.size:
            max_count = max(max_count, int(matrix.to_numpy().max()))

    saved_paths: List[Path] = []
    font_size = _annotation_font_size(len(rows), len(cols))
    fig_width = max(10.0, 0.85 * len(cols) + 4.4)
    fig_height = max(6.0, 0.62 * len(rows) + 3.0)

    for label, matrix in matrices:
        path = output_dir / f"confusion_matrix_heatmap_temp_{_temperature_file_suffix(label)}.png"
        _save_matrix_heatmap(
            matrix,
            path,
            f"Confusion Matrix (T={label})",
            "Predicted Parameter",
            "Expected Parameter",
            "Blues",
            "Count",
            vmax=max(1, max_count),
            xrot=45,
            font_size=font_size,
            fig_width=fig_width,
            fig_height=fig_height,
            formatter=lambda value: str(int(value)),
            text_color=lambda value, limit: "white" if limit and float(value) > limit * 0.55 else "#111111",
        )
        saved_paths.append(path)

    return saved_paths


def _save_failure_root_cause_temperature_heatmap(matrix: pd.DataFrame, path: Path) -> None:
    if matrix.empty:
        return
    data = matrix.set_index("Failure Root Cause").astype(int)
    max_count = int(data.to_numpy().max()) if data.size else 0
    _save_matrix_heatmap(
        data,
        path,
        "Failure Root Cause Heatmap",
        "Temperature",
        "Failure Root Cause",
        "RdYlGn_r",
        "Failure count",
        vmax=max(1, max_count),
        formatter=lambda value: str(int(value)),
        text_color=lambda value, limit: "white" if limit and float(value) > limit * 0.55 else "#111111",
    )


def _save_judge_agreement_chart(judge_pair_summary: pd.DataFrame, path: Path) -> None:
    plt = _try_import_matplotlib()
    if plt is None or judge_pair_summary.empty:
        return

    work = judge_pair_summary.sort_values("Agreement %", ascending=False)
    fig, ax = plt.subplots(figsize=(10.5, max(4.8, len(work) * 0.65 + 1.8)), facecolor="white")
    labels = work["Judge Pair"].astype(str).tolist()
    values = work["Agreement %"].astype(float).tolist()
    bars = ax.barh(labels, values, color="#5A9CF3", edgecolor="#5A9CF3", height=0.72)
    for bar, value in zip(bars, values):
        label = _format_percent(value)
        if value >= 12:
            ax.text(value - 2, bar.get_y() + bar.get_height() / 2, label, ha="right", va="center", color="white", fontsize=10, fontweight="bold")
        else:
            ax.text(value + 2, bar.get_y() + bar.get_height() / 2, label, ha="left", va="center", color="#333333", fontsize=10, fontweight="bold")

    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_title("Judge Agreement", fontsize=20, fontweight="bold", loc="left", pad=18)
    ax.set_xlabel("Agreement %")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], color="#666666")
    ax.tick_params(axis="y", colors="#666666", length=0)
    ax.tick_params(axis="x", colors="#666666", length=0)
    ax.grid(axis="x", linestyle=(0, (2, 3)), color="#E2E6EA", linewidth=1)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _save_pass_at_k_temperature_chart(pass_at_k_summary: pd.DataFrame, path: Path) -> None:
    plt = _try_import_matplotlib()
    if plt is None or pass_at_k_summary.empty:
        return

    fig, ax = plt.subplots(figsize=(10.5, 5.8), facecolor="white")
    colors = ["#5A9CF3", "#63C27D", "#FF925C", "#A06CD5", "#F2C14E"]
    for idx, pass_index in enumerate(sorted(pass_at_k_summary["Pass"].unique())):
        work = pass_at_k_summary[pass_at_k_summary["Pass"] == pass_index].sort_values("temperature")
        x = work["temperature"].astype(float).tolist()
        y = work["Score %"].astype(float).tolist()
        ax.plot(x, y, marker="o", linewidth=2.5, label=f"Pass@{pass_index}", color=colors[idx % len(colors)])

    ax.set_title("Pass@K vs Temperature", fontsize=20, fontweight="bold", loc="left", pad=18)
    ax.set_xlabel("Temperature")
    ax.set_ylabel("Pass rate %")
    ax.set_ylim(0, 100)
    all_x = sorted(pass_at_k_summary["temperature"].astype(float).unique())
    if all_x:
        padding = max(0.03, (max(all_x) - min(all_x)) * 0.05)
        ax.set_xlim(min(all_x) - padding, max(all_x) + padding)
    ax.set_xticks(all_x)
    ax.set_xticklabels([_temperature_label(value) for value in all_x])
    try:
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: _format_percent(value)))
    except Exception:
        pass
    ax.grid(axis="y", linestyle=(0, (2, 3)), color="#E2E6EA", linewidth=1)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=min(3, len(pass_at_k_summary["Pass"].unique())), frameon=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _temperature_experiment_summaries(raw_results: pd.DataFrame, temperatures: List[float]) -> Dict[str, pd.DataFrame]:
    temperature_labels = _ordered_temperature_labels(temperatures)
    return {
        "overall_temperature_summary": _overall_accuracy_by_temperature(raw_results, temperature_labels),
        "category_temperature_matrix": _accuracy_temperature_matrix(
            raw_results,
            "category",
            "Category",
            CATEGORIES,
            temperature_labels,
        ),
        "parameter_temperature_matrix": _accuracy_temperature_matrix(
            raw_results,
            "expected_parameter",
            "Parameter",
            PARAMETERS,
            temperature_labels,
        ),
        "failure_root_cause_temperature_matrix": _failure_root_cause_temperature_matrix(
            raw_results,
            temperature_labels,
        ),
    }


def generate_plots(
    raw_results: pd.DataFrame,
    judge_pair_summary: pd.DataFrame,
    pass_at_k_summary: pd.DataFrame,
    temperature_summaries: Dict[str, pd.DataFrame],
    temperatures: List[float],
    output_dir: Path,
) -> List[Path]:
    """Create the PNG analytics for one agent-model evaluation folder."""

    paths = {
        "overall": output_dir / "overall_accuracy_vs_temperature.png",
        "category": output_dir / "accuracy_by_prompt_category.png",
        "parameter": output_dir / "accuracy_by_parameter.png",
        "failure": output_dir / "failure_root_cause.png",
        "judge": output_dir / "judge_agreement.png",
        "pass_at_k": output_dir / "pass_at_k.png",
    }
    temperature_labels = _ordered_temperature_labels(temperatures)
    _save_overall_accuracy_temperature_plot(temperature_summaries["overall_temperature_summary"], paths["overall"])
    _save_accuracy_temperature_heatmap(
        temperature_summaries["category_temperature_matrix"],
        paths["category"],
        "Prompt Category x Temperature Heatmap",
        "Prompt Category",
    )
    _save_accuracy_temperature_heatmap(
        temperature_summaries["parameter_temperature_matrix"],
        paths["parameter"],
        "Parameter x Temperature Heatmap",
        "Parameter",
    )
    split_paths = []
    split_paths.extend(_save_cross_matrix_heatmaps_by_temperature(raw_results, temperature_labels, output_dir))
    split_paths.extend(_save_confusion_matrix_heatmaps_by_temperature(raw_results, temperature_labels, output_dir))
    _save_failure_root_cause_temperature_heatmap(
        temperature_summaries["failure_root_cause_temperature_matrix"],
        paths["failure"],
    )
    _save_judge_agreement_chart(judge_pair_summary, paths["judge"])
    _save_pass_at_k_temperature_chart(pass_at_k_summary, paths["pass_at_k"])
    base_paths = [path for path in paths.values() if path.exists()]
    return base_paths + [path for path in split_paths if path.exists()]


def _run_agent_model_evaluation(
    config: AutoEvalConfig,
    dataset: pd.DataFrame,
    resolved_models: Dict[str, str],
    provider,
    tracer,
    output_dir: Path,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if config.save_audit_outputs:
        dataset.to_csv(output_dir / "prompt_dataset.csv", index=False)

    resolved_agent_model = resolved_models.get(config.interpreter_model, config.interpreter_model)
    print(f"\n{'=' * 96}")
    print(f"Agent Evaluation using {config.interpreter_model}")
    if resolved_agent_model != config.interpreter_model:
        print(f"Resolved agent model: {resolved_agent_model}")
    print(f"Output folder: {output_dir}")
    print(f"{'=' * 96}")

    raw_rows: List[Dict[str, Any]] = []
    judge_rows: List[Dict[str, Any]] = []
    pass_rows: List[Dict[str, Any]] = []
    total_prompts = len(dataset)
    completed_attempts = 0

    for temperature in config.temperatures:
        temperature_label = _temperature_label(temperature)
        active_config = replace(config, temperature=temperature)
        successful_prompt_ids = set()
        remaining_prompt_ids = set(dataset["prompt_id"].tolist())

        print(f"\n=== Agent temperature {temperature_label} ===")
        for pass_index in range(1, config.pass_at_k + 1):
            if remaining_prompt_ids:
                current_dataset = dataset[dataset["prompt_id"].isin(remaining_prompt_ids)]
            else:
                current_dataset = dataset.iloc[0:0]

            print(
                f"\nStarting T={temperature_label} Pass@{pass_index}/{config.pass_at_k} "
                f"with {len(current_dataset)} prompt(s) to run"
            )
            failed_this_pass = set()

            for _, row in current_dataset.iterrows():
                result_row, prompt_judges = evaluate_prompt_row(
                    row.to_dict(),
                    active_config,
                    resolved_models,
                    tracer,
                    pass_index - 1,
                )
                raw_rows.append(result_row)
                judge_rows.extend(prompt_judges)
                completed_attempts += 1

                if result_row["correct"]:
                    successful_prompt_ids.add(result_row["prompt_id"])
                else:
                    failed_this_pass.add(result_row["prompt_id"])

                if completed_attempts == 1 or completed_attempts % config.progress_every == 0:
                    print(
                        f"[attempt {completed_attempts}] T={temperature_label} Pass@{pass_index} | "
                        f"{result_row['expected_parameter']} | {result_row['category']} | "
                        f"action={result_row['interpreter_action']} | verdict={result_row['final_verdict']}"
                    )

            remaining_prompt_ids = failed_this_pass
            score = round((len(successful_prompt_ids) / total_prompts) * 100, 2) if total_prompts else 0.0
            pass_rows.append({
                "Metric": f"Pass@{pass_index}",
                "Pass": pass_index,
                "temperature": temperature,
                "temperature_label": temperature_label,
                "Temperature": temperature_label,
                "Total Prompts": total_prompts,
                "Attempted This Pass": len(current_dataset),
                "Cumulative Correct": len(successful_prompt_ids),
                "Remaining Failed": len(remaining_prompt_ids),
                "Score %": score,
            })
            print(
                f"T={temperature_label} Pass@{pass_index}: {score}% "
                f"({len(successful_prompt_ids)}/{total_prompts}) correct; "
                f"{len(remaining_prompt_ids)} prompt(s) still failing"
            )

    try:
        provider.force_flush()
    except Exception:
        pass

    attempt_df = pd.DataFrame(raw_rows)
    raw_df = _best_prompt_rows(attempt_df)
    judge_df = pd.DataFrame(judge_rows)
    pass_at_k_summary = pd.DataFrame(pass_rows).sort_values(["temperature", "Pass"]).reset_index(drop=True)
    category_summary = _summary(raw_df, "category").rename(columns={"category": "Category"})
    parameter_summary = _summary(raw_df, "expected_parameter").rename(columns={"expected_parameter": "Parameter"})
    cross = _cross_matrix(raw_df)
    confusion = _confusion_matrix(raw_df)
    root_cause_summary = _failure_root_cause_summary(raw_df)
    clarification = _clarification_summary(raw_df)
    judge_summary = _judge_agreement_summary(raw_df)
    judge_pair_summary = _judge_pair_agreement_summary(judge_df)
    temperature_summaries = _temperature_experiment_summaries(raw_df, config.temperatures)
    failed_columns = [
        "interpreter_model",
        "temperature_label",
        "pass_index",
        "prompt_id",
        "prompt_text",
        "category",
        "expected_parameter",
        "predicted_parameter",
        "interpreter_action",
        "final_verdict",
        "failure_root_cause",
    ]
    failed_prompts = pd.DataFrame(columns=failed_columns)
    if not raw_df.empty and "correct" in raw_df.columns:
        failed_prompts = raw_df[raw_df["correct"] == False][[col for col in failed_columns if col in raw_df.columns]].copy()
    if not failed_prompts.empty:
        failed_prompts.to_csv(output_dir / "failed_prompts.csv", index=False)

    if config.save_audit_outputs:
        _cross_matrix_for_csv(cross).to_csv(output_dir / "cross_matrix.csv", index=False)
        confusion.to_csv(output_dir / "confusion_matrix.csv", index=False)
        root_cause_summary.to_csv(output_dir / "failure_root_cause_summary.csv", index=False)
        judge_pair_summary.to_csv(output_dir / "judge_pair_agreement_summary.csv", index=False)
        pass_at_k_summary.to_csv(output_dir / "pass_at_k_summary.csv", index=False)
        attempt_df.to_csv(output_dir / "raw_attempt_results.csv", index=False)
        raw_df.to_csv(output_dir / "raw_results.csv", index=False)
        judge_df.to_csv(output_dir / "judge_results.csv", index=False)
        category_summary.to_csv(output_dir / "category_summary.csv", index=False)
        parameter_summary.to_csv(output_dir / "parameter_summary.csv", index=False)
        clarification.to_csv(output_dir / "clarification_summary.csv", index=False)
        judge_summary.to_csv(output_dir / "judge_agreement_summary.csv", index=False)
        for name, summary_df in temperature_summaries.items():
            summary_df.to_csv(output_dir / f"{name}.csv", index=False)

    plot_paths = generate_plots(
        raw_df,
        judge_pair_summary,
        pass_at_k_summary,
        temperature_summaries,
        config.temperatures,
        output_dir,
    )

    return {
        "agent_model": config.interpreter_model,
        "resolved_agent_model": resolved_agent_model,
        "output_dir": output_dir,
        "prompt_dataset": dataset,
        "raw_results": raw_df,
        "raw_attempt_results": attempt_df,
        "judge_results": judge_df,
        "pass_at_k_summary": pass_at_k_summary,
        "category_summary": category_summary,
        "parameter_summary": parameter_summary,
        "cross_matrix": cross,
        "confusion_matrix": confusion,
        "failure_root_cause_summary": root_cause_summary,
        "judge_pair_agreement_summary": judge_pair_summary,
        "failed_prompts": failed_prompts,
        **temperature_summaries,
        "clarification_summary": clarification,
        "judge_agreement_summary": judge_summary,
        "plot_paths": plot_paths,
        "resolved_models": resolved_models,
    }


def run_automated_evaluation(config: Optional[AutoEvalConfig] = None) -> Dict[str, Any]:
    """Run all configured agent models, temperatures, judges, and analytics."""

    config = config or load_auto_eval_config()
    timestamp = time.strftime("eval_%Y_%m_%d_%H%M%S")
    output_dir = config.output_root / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ["OLLAMA_LIMIT_LOG_PATH"] = str(output_dir / "ollama_limit_events.csv")

    dataset = generate_prompt_dataset(config.parameters, config.categories, config.prompt_variants_per_category)
    if config.save_audit_outputs:
        dataset.to_csv(output_dir / "prompt_dataset.csv", index=False)
    print(f"Generated prompt dataset: {len(dataset)} prompts")
    print(f"Output folder: {output_dir}")
    print("Agent models:")
    for model in config.interpreter_models:
        print(f"  - {model}")

    resolved_models = preflight_auto_eval_models(config)
    print("Resolved model mapping:")
    for requested, resolved in resolved_models.items():
        suffix = "" if requested == resolved else f" -> {resolved}"
        print(f"  - {requested}{suffix}")
    provider, tracer = get_phoenix_tracer(config.project_name)

    model_results = []
    for agent_model in config.interpreter_models:
        agent_config = replace(config, interpreter_model=agent_model)
        model_output_dir = output_dir / _agent_model_folder_name(agent_model)
        model_results.append(
            _run_agent_model_evaluation(
                agent_config,
                dataset,
                resolved_models,
                provider,
                tracer,
                model_output_dir,
            )
        )

    failed_frames = []
    for result in model_results:
        failed = result.get("failed_prompts")
        if isinstance(failed, pd.DataFrame) and not failed.empty:
            failed_frames.append(failed.assign(agent_model=result.get("agent_model", "")))
    failed_prompts = pd.concat(failed_frames, ignore_index=True) if failed_frames else pd.DataFrame()
    if not failed_prompts.empty:
        failed_prompts.to_csv(output_dir / "failed_prompts.csv", index=False)

    primary_result = model_results[0] if model_results else {}
    return {
        **primary_result,
        "output_dir": output_dir,
        "model_results": model_results,
        "failed_prompts": failed_prompts,
        "resolved_models": resolved_models,
    }
