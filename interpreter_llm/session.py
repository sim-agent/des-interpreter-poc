"""Conversation runners for the DES interpreter."""

from __future__ import annotations

import json
import textwrap
from contextlib import nullcontext
from typing import Any, Dict, List, Optional

from pydantic import ValidationError

from interpreter_llm.llm_agent import interpret_turn
from interpreter_llm.schema import DES_SCHEMA, DESConfig, MAX_CLARIFICATION_TURNS, MAX_TURNS


def normalise_updates(updates: Dict[str, Any], schema: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Keep schema keys only and coerce values to the schema's numeric type."""

    out = {}
    for k, v in updates.items():
        if k not in schema:
            continue
        try:
            n = float(v)
            out[k] = int(round(n)) if schema[k]["type"] == "int" else float(n)
        except (TypeError, ValueError):
            pass
    return out


def materialise_full_config(state: Dict[str, Any]) -> Dict[str, Any]:
    """Merge partial updates with defaults and validate the full DES config."""

    return DESConfig.model_validate({**DESConfig().model_dump(), **state}).model_dump()


def _format_validation_errors(exc: ValidationError) -> List[str]:
    errors = []
    for err in exc.errors():
        field = ".".join(str(x) for x in err.get("loc", ())) or "<config>"
        errors.append(f"{field}: {err.get('msg', 'invalid value')}")
    return errors


def validate_updates(updates: Dict[str, Any], state: Dict[str, Any]) -> tuple[Dict[str, Any], List[str]]:
    """Return accepted updates or schema validation messages."""

    if not updates:
        return updates, []
    candidate_state = {**state, **updates}
    try:
        materialise_full_config(candidate_state)
        return updates, []
    except ValidationError as exc:
        return {}, _format_validation_errors(exc)


TIME_FIELDS = {"mean_iat", "call_low", "call_mode", "call_high", "nurse_consult_low", "nurse_consult_high", "run_length"}


def _format_number(value: Any) -> str:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(n)) if n.is_integer() else f"{n:.4f}".rstrip("0").rstrip(".")


def _unit_examples(value: Any, lo: float, hi: float) -> List[str]:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return []
    examples = [
        ("minutes", n),
        ("seconds", n / 60),
        ("milliseconds", n / 60000),
    ]
    lines = []
    for unit, minutes in examples:
        status = "within range" if lo <= minutes <= hi else "outside range"
        if unit == "minutes":
            lines.append(f"{_format_number(minutes)} minutes ({status})")
        else:
            lines.append(f"{_format_number(minutes)} minutes if you meant {unit} ({status})")
    return lines


def _validation_clarification(errors: List[str], rejected_updates: Dict[str, Any], after_user_clarification: bool = False) -> str:
    lines = ["I could not safely apply the proposed update because it failed schema validation."]
    for field, value in rejected_updates.items():
        meta = DES_SCHEMA.get(field)
        if not meta:
            continue
        lo, hi = meta["minimum"], meta["maximum"]
        desc = meta["description"]
        lines.append("")
        lines.append(f"- {field}: you gave {_format_number(value)}.")
        lines.append(f"  This parameter means: {desc}")
        lines.append(f"  The supported range is {lo} to {hi} {('minutes' if field in TIME_FIELDS else '')}.".rstrip())
        if field in TIME_FIELDS:
            if after_user_clarification:
                lines.append(
                    "  After applying your clarification, the value is still outside the supported range."
                )
                lines.append(
                    f"  Please give a value between {lo} and {hi} minutes, or say that the schema range should be changed."
                )
            else:
                examples = _unit_examples(value, lo, hi)
                if examples:
                    lines.append("  Please clarify the unit you intended:")
                    for example in examples:
                        lines.append(f"  - {example}")
                    lines.append(
                        "  If your intended unit is outside the supported range, tell me whether the schema range should be changed or give a different value."
                    )
        else:
            lines.append(f"  Please provide a value for {field} inside {lo} to {hi}.")

    if not rejected_updates:
        lines.append("")
        lines.extend(f"- {e}" for e in errors)
        lines.append("Please provide a value within the supported DES schema range.")

    return "\n".join(lines)


def _apply_validation_failure(result: Dict[str, Any], errors: List[str], rejected_updates: Dict[str, Any], after_user_clarification: bool = False) -> None:
    message = _validation_clarification(errors, rejected_updates, after_user_clarification)
    result["action"] = "clarify"
    result["updates"] = {}
    result["clarification_question"] = message
    result["mistake_risks"] = result.get("mistake_risks", []) + [
        "Invalid DES parameter values were rejected before they could update the simulation configuration."
    ]
    fields = ", ".join(rejected_updates) if rejected_updates else "the proposed update"
    result["reasoning_summary"] = (
        f"The request mapped to {fields}, but the proposed value failed Pydantic schema validation, "
        "so the agent is asking for clarification instead of applying an unsafe update."
    )

def fmt_kv(d: Dict[str, Any]) -> str:
    """Format key/value updates for terminal output."""

    return "\n".join(f"  - {k}: {v}" for k, v in d.items()) if d else "  - <empty>"


def fmt_risks(risks: List[str]) -> str:
    """Format risk strings for terminal output."""

    return "\n".join(f"  - {r}" for r in risks) if risks else "  - none"


def _wrap(text: str, width: int = 100) -> str:
    if not text:
        return "  - <empty>"
    return "\n".join(
        textwrap.fill(x.strip(), width, initial_indent="  ", subsequent_indent="  ") if x.strip() else ""
        for x in str(text).splitlines()
    )


def print_turn(prompt_index, original_prompt, current_user_text, model, pass_index, turn_index, result, updates) -> None:
    """Print one interpreter turn and the available user actions."""

    print("\n" + "=" * 110)
    print(f"Prompt #{prompt_index} | Pass {pass_index + 1} | Turn {turn_index} | Model: {model}")
    print("=" * 110)
    print("Original prompt:")
    print(_wrap(original_prompt))
    if current_user_text != original_prompt:
        print("Current user reply:")
        print(_wrap(current_user_text))
    print(f"Action: {result['action']}")
    if result.get("clarification_question"):
        print("Clarification question:")
        print(_wrap(result["clarification_question"]))
    print("Reasoning summary:")
    print(_wrap(result["reasoning_summary"]))
    print("Simulation risk if handled wrongly:")
    print(fmt_risks(result.get("mistake_risks", [])))
    print("Updates applied this turn:")
    print(fmt_kv(updates))
    print("\nOptions:")
    if result.get("clarification_question"):
        print("  feedback  -> answer the clarification or correct/refine the result")
    else:
        print("  feedback  -> the output is wrong, or refine/correct the request and retry")
    print("  change    -> the output is correct, but you want more changes")
    print("  done      -> mark this prompt as successful")
    print("  terminate -> mark this prompt as failed")


def print_final_config(state: Dict[str, Any]) -> None:
    """Print the validated full configuration after accepted updates."""

    print("\n" + "-" * 110)
    print("Final structured prompt/config:")
    print("-" * 110)
    print(fmt_kv(materialise_full_config(state)))


def _retry_text(original_prompt, current_text, result, updates, note) -> str:
    return (
        f"Original request:\n{original_prompt}\n\n"
        f"Latest active wording:\n{current_text}\n\n"
        f"Previous output:\n"
        f"- action={result.get('action', '')}\n"
        f"- updates={updates or {}}\n"
        f"- reasoning={result.get('reasoning_summary', '')}\n\n"
        f"Retry correction:\n{note}\n\n"
        "Treat the retry correction as the latest intent.\n"
        "If it says add more, increase from the original requested values.\n"
        "Return the corrected structured DES result."
    )

def _build_pass_feedback_memory(original_prompt: str, history: List[Dict[str, Any]], final_note: str) -> List[str]:
    memory = []
    if history:
        x = history[-1]
        memory.append(
            f"Original prompt: {original_prompt}. "
            f"Latest action: {x.get('agent_action', '')}. "
            f"Latest updates: {x.get('agent_updates', {})}. "
            f"Latest clarification: {x.get('clarification_question', '')}. "
            f"Latest reasoning: {x.get('reasoning_summary', '')}."
        )
    if final_note.strip():
        memory.append(final_note.strip())
    return memory or ["Previous attempt failed to reach the desired structured result."]


def _expand_followup_if_needed(user_text: str, last_agent_question: str) -> str:
    yes = {"yes", "yeah", "yep", "sure", "ok", "okay", "please", "help", "help me"}
    q = (last_agent_question or "").lower()
    if user_text.strip().lower() not in yes or ("would you like help rewriting your message" not in q and "would you like help rewriting your request" not in q):
        return user_text
    return (
        f"The user replied '{user_text}' to this earlier assistant clarification:\n"
        f"{last_agent_question}\n\n"
        "Treat the reply as agreement and provide more DES-oriented guidance with examples."
    )


def _clarification_reply_text(original_prompt: str, active_text: str, question: str, answer: str) -> str:
    return (
        f"Original request:\n{original_prompt}\n\n"
        f"Latest active wording:\n{active_text}\n\n"
        f"The agent asked this clarification question:\n{question}\n\n"
        f"User clarification answer:\n{answer}\n\n"
        "Use the user's clarification answer to resolve the ambiguity and return the corrected structured DES result. "
        "If the answer specifies a unit, convert it to the schema's required unit before returning updates."
    )


def _choose_option(options: List[str]) -> str:
    joined = " / ".join(options)
    while True:
        try:
            choice = input(f"\nChoose [{joined}]: ").strip().lower()
        except EOFError:
            return "terminate"
        if choice in options:
            return choice
        if not choice:
            print(f"Please type one of: {joined}")
        else:
            print(f"Invalid choice '{choice}'. Please type one of: {joined}")


def _result(status, state, history, note="", final_state=None):
    s = state if final_state is None else final_state
    return {
        "status": status,
        "state": s,
        "history": history,
        "mistake_note": note,
        "mistake_memory_for_next_pass": [] if status == "pass" else _build_pass_feedback_memory(history[0]["user_text"] if history else "", history, note),
        "final_config": materialise_full_config(s),
    }


def _make_turn(turn_index, current_text, effective_text, result, updates, before, after):
    return {
        "turn_index": turn_index,
        "user_text": current_text,
        "effective_user_text": effective_text,
        "agent_action": result["action"],
        "agent_updates": updates,
        "clarification_question": result.get("clarification_question", ""),
        "mistake_risks": result.get("mistake_risks", []),
        "reasoning_summary": result.get("reasoning_summary", ""),
        "state_before": before,
        "state_after": after,
        "final_config_after": materialise_full_config(after),
        "prompt_tokens_est": result["_meta"]["prompt_tokens_est"],
        "completion_tokens_est": result["_meta"]["completion_tokens_est"],
        "total_tokens_est": result["_meta"]["total_tokens_est"],
        "accepted": None,
        "feedback_note": "",
    }


def _set_span_attrs(span, attrs: Dict[str, Any]) -> None:
    if span:
        for k, v in attrs.items():
            span.set_attribute(k, v)


def _run_session(initial_prompt: str, model: str, prompt_index=-1, prior_mistakes=None, tracer=None, pass_index=0, scripted=False):
    """Run the interactive/session loop for manual or scripted evaluation use."""

    state, history, clarification_turns, last_agent_question = {}, [], 0, ""
    original_prompt = current_text = initial_prompt

    for turn_index in range(MAX_TURNS):
        before = dict(state)
        effective_text = _expand_followup_if_needed(current_text, last_agent_question)
        answering_clarification = "User clarification answer:" in effective_text

        ctx = tracer.start_as_current_span(
            "DES.Session.Turn",
            attributes={
                "prompt_index": prompt_index,
                "pass_index": pass_index,
                "turn_index": turn_index,
                "model": model,
                "user_text": current_text,
                "effective_user_text": effective_text,
                "state_before": json.dumps(before, ensure_ascii=False),
                "prior_mistakes": json.dumps(prior_mistakes or [], ensure_ascii=False),
            },
        ) if tracer else nullcontext()

        with ctx as span:
            result = interpret_turn(effective_text, DES_SCHEMA, state, model, prior_mistakes)
            updates = normalise_updates(result.get("updates", {}), DES_SCHEMA)
            proposed_updates = dict(updates)
            updates, validation_errors = validate_updates(updates, state)
            if validation_errors:
                _apply_validation_failure(result, validation_errors, proposed_updates, answering_clarification)
            state.update(updates)
            turn = _make_turn(turn_index, current_text, effective_text, result, updates, before, dict(state))
            history.append(turn)

            _set_span_attrs(span, {
                "agent_action": turn["agent_action"],
                "clarification_question": turn["clarification_question"],
                "reasoning_summary": turn["reasoning_summary"],
                "agent_updates": json.dumps(updates, ensure_ascii=False),
                "state_after": json.dumps(state, ensure_ascii=False),
                "final_config_after": json.dumps(turn["final_config_after"], ensure_ascii=False),
                "mistake_risks": json.dumps(turn["mistake_risks"], ensure_ascii=False),
                "llm.token_count.prompt_est": turn["prompt_tokens_est"],
                "llm.token_count.completion_est": turn["completion_tokens_est"],
                "llm.token_count.total_est": turn["total_tokens_est"],
                "schema.validation_errors": json.dumps(validation_errors, ensure_ascii=False),
            })

        last_agent_question = result.get("clarification_question", "") if result["action"] == "clarify" else ""
        print_turn(prompt_index, original_prompt, current_text, model, pass_index, turn_index, result, updates)

        if result["action"] == "done":
            history[-1]["accepted"] = True
            print_final_config(state)
            return _result("pass" if scripted else "done", state, history)

        if result["action"] == "clarify":
            clarification_turns += 1
            if clarification_turns > MAX_CLARIFICATION_TURNS:
                history[-1]["accepted"] = False
                return _result("terminate", before, history, "Too many clarification turns.")

        if result["action"] == "terminate" and scripted:
            print("\nThe model returned TERMINATE. You can still inspect it and choose:")
            print("  feedback  -> the output is wrong, or refine/correct the request and retry")
            print("  change    -> the output is correct, but you want more changes")
            print("  done      -> accept it anyway")
            print("  terminate -> fail this prompt")
        elif result["action"] == "terminate":
            history[-1]["accepted"] = False
            return _result("terminate", before, history, final_state=before)

        options = ["feedback", "change", "done", "terminate"]
        choice = _choose_option(options)

        if choice == "done":
            history[-1]["accepted"] = True
            print_final_config(state)
            return _result("pass" if scripted else "done", state, history)

        if choice == "terminate":
            note = input("Type the mistake to feed into pass 2: ").strip() if scripted else ""
            history[-1]["accepted"] = False
            return _result("terminate", before, history, note, before)

        if choice == "feedback":
            if result.get("clarification_question"):
                note = input("Type your answer or correction: ").strip()
            else:
                note = input("Type feedback for the model: ").strip()
            history[-1]["accepted"] = False
            history[-1]["feedback_note"] = note
            state = before
            if note:
                if result.get("clarification_question"):
                    history[-1]["accepted"] = True
                    current_text = _clarification_reply_text(original_prompt, current_text, result.get("clarification_question", ""), note)
                else:
                    current_text = _retry_text(original_prompt, current_text, result, updates, note)
            continue

        if choice == "change":
            history[-1]["accepted"] = True
            next_msg = input("Type the additional change you want to make: ").strip()
            if not next_msg:
                return _result("terminate", state, history, "Conversation stopped before additional change was provided.")
            current_text = next_msg
            continue

        print("Invalid choice." + (" Treating as terminate." if scripted else " Ending session."))
        history[-1]["accepted"] = False
        return _result("terminate", before, history, "Invalid user choice during evaluation.", before)

    return _result("terminate", state, history, "Max turns reached before success.")



def run_interpreter_session(model: str) -> Dict[str, Any]:
    """Run a live terminal chat with clarification enabled."""

    return _run_session(input("User: ").strip(), model, scripted=False)


def run_scripted_session(prompt_index: int, initial_prompt: str, model: str, prior_mistakes: Optional[List[str]] = None, tracer=None, pass_index: int = 0) -> Dict[str, Any]:
    """Run a scripted prompt through the same terminal session engine."""

    return _run_session(initial_prompt, model, prompt_index, prior_mistakes, tracer, pass_index, scripted=True)
