"""Freeze a primitive-action task; let an LLM choose only shaping weights.

Both experiment arms use the exact same public task contract.  This is an
LLM tactical reward-guidance ablation, not a test of every contribution an LLM
could make.  Roles, target binding, observations, control horizon, termination,
architecture, initialization, scenarios and interaction budget are fixed by
the research protocol, not modified by the generated text.

This module is pure validation/compilation.  It does not call a model, execute
generated code, install a skill, or provide reward implementations.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from typing import Any

from hierarchical_coevolution.llm_bridge import LLMBridgeError, sanitize, validate_json, validate_schema


SCHEMA_VERSION = 1
EXECUTION_MODE = "primitive_joint_actions"
CLAIM_SCOPE = "llm_tactical_reward_guidance_ablation"


class TaskSpecError(ValueError):
    pass


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _strict_json(value: Any) -> Any:
    """Reject tuples/nonfinite values and credentials instead of silently changing a contract."""
    try:
        cleaned = sanitize(value)
        encoded = _canonical(value)
    except (LLMBridgeError, ValueError, TypeError, OverflowError) as exc:
        raise TaskSpecError("contract_must_be_public_strict_json") from exc
    if _canonical(cleaned) != encoded:
        raise TaskSpecError("contract_contains_redacted_fields")
    return copy.deepcopy(cleaned)


def contract_sha256(shared_contract: dict) -> str:
    if not isinstance(shared_contract, dict) or not shared_contract:
        raise TaskSpecError("nonempty_shared_contract_required")
    return hashlib.sha256(_canonical(_strict_json(shared_contract)).encode("utf-8")).hexdigest()


def _constant_schema(value: Any) -> dict:
    if isinstance(value, dict):
        properties = {key: _constant_schema(item) for key, item in value.items()}
        return {"type": "object", "additionalProperties": False,
                "properties": properties, "required": list(properties), "const": value}
    if isinstance(value, list):
        # Exact ordering and values are enforced by const.  A union schema is
        # unnecessary because fixed task lists contain one JSON element type.
        if not value:
            items = {"type": "string"}
        else:
            first_type = _json_type(value[0])
            if any(_json_type(item) != first_type for item in value):
                raise TaskSpecError("fixed_contract_lists_must_have_one_json_type")
            if first_type in ("object", "array"):
                if any(item != value[0] for item in value):
                    raise TaskSpecError("use_named_objects_for_distinct_fixed_structures")
                items = _constant_schema(value[0])
            else:
                items = {"type": first_type}
        return {"type": "array", "items": items, "minItems": len(value),
                "maxItems": len(value), "const": value}
    return {"type": _json_type(value), "const": value}


def _json_type(value: Any) -> str:
    if value is None:
        return "null"
    if type(value) is bool:
        return "boolean"
    if type(value) is int:
        return "integer"
    if type(value) is float and math.isfinite(value):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    raise TaskSpecError("unsupported_contract_value")


def _template_specs(reward_templates: dict) -> dict:
    """Each implemented template supplies its description and finite weight grid."""
    templates = _strict_json(reward_templates)
    if not isinstance(templates, dict) or not templates:
        raise TaskSpecError("implemented_reward_templates_required")
    for name, specification in templates.items():
        if not isinstance(name, str) or not name or not isinstance(specification, dict):
            raise TaskSpecError("invalid_reward_template")
        if set(specification) != {"description", "allowed_weights"}:
            raise TaskSpecError("reward_template_requires_description_and_allowed_weights")
        if not isinstance(specification["description"], str) or not specification["description"].strip():
            raise TaskSpecError("missing_reward_description")
        weights = specification["allowed_weights"]
        if not isinstance(weights, list) or not weights:
            raise TaskSpecError("finite_nonempty_weight_grid_required")
        if any(type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0
               for weight in weights):
            raise TaskSpecError("weights_must_be_nonnegative_finite_numbers")
        if len(set(weights)) != len(weights) or 0 not in weights:
            raise TaskSpecError("weight_grid_must_be_unique_and_include_zero")
    return templates


def build_task_schema(shared_contract: dict, reward_templates: dict) -> dict:
    """Generate a closed provider schema with a fixed public contract echo.

    The LLM can change only weights and explanatory text.  Exact contract consts
    prevent a response that changes roles or substitutes a skill-reordering plan.
    """
    shared = _strict_json(shared_contract)
    digest = contract_sha256(shared)
    templates = _template_specs(reward_templates)
    properties = {
        "schema_version": {"type": "integer", "const": SCHEMA_VERSION},
        "execution_mode": {"type": "string", "const": EXECUTION_MODE},
        "claim_scope": {"type": "string", "const": CLAIM_SCOPE},
        "contract_sha256": {"type": "string", "const": digest},
        "fixed_task_contract": _constant_schema(shared),
        "reward_weights": {
            "type": "object", "additionalProperties": False,
            "properties": {
                name: {"type": "number", "enum": specification["allowed_weights"],
                       "description": specification["description"]}
                for name, specification in templates.items()
            }, "required": list(templates),
        },
        "rationale": {"type": "string", "minLength": 1, "maxLength": 1600},
        "expected_benefit": {"type": "string", "minLength": 1, "maxLength": 1000},
        "possible_harm": {"type": "string", "minLength": 1, "maxLength": 1000},
    }
    schema = {"type": "object", "additionalProperties": False,
              "properties": properties, "required": list(properties)}
    validate_schema(schema)
    return schema


def validate_task(response: dict, shared_contract: dict, reward_templates: dict,
                  *, max_total_weight: float | None = None) -> dict:
    """Validate before compiling; never clamp or renormalize a model's choice."""
    try:
        clean = _strict_json(response)
        schema = build_task_schema(shared_contract, reward_templates)
        validate_json(clean, schema)
    except LLMBridgeError as exc:
        raise TaskSpecError("task_schema_rejected:" + str(exc)) from exc
    if _canonical(clean["fixed_task_contract"]) != _canonical(_strict_json(shared_contract)):
        raise TaskSpecError("shared_task_contract_changed")
    if max_total_weight is not None:
        if type(max_total_weight) not in (int, float) or not math.isfinite(max_total_weight) or max_total_weight < 0:
            raise TaskSpecError("invalid_total_weight_limit")
        if math.fsum(clean["reward_weights"].values()) > max_total_weight + 1e-12:
            raise TaskSpecError("total_weight_limit_exceeded")
    return copy.deepcopy(clean)


def _compiled(shared_contract: dict, weights: dict, *, source: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "execution_mode": EXECUTION_MODE,
        "claim_scope": CLAIM_SCOPE, "contract_sha256": contract_sha256(shared_contract),
        "shared_contract": _strict_json(shared_contract),
        "SHAPING": {name: float(weight) for name, weight in weights.items()},
        "all_zero_shaping": all(weight == 0 for weight in weights.values()),
        "source": source,
    }


def compile_shaping(response: dict, shared_contract: dict, reward_templates: dict,
                    *, max_total_weight: float | None = None) -> dict:
    task = validate_task(response, shared_contract, reward_templates,
                         max_total_weight=max_total_weight)
    result = _compiled(shared_contract, task["reward_weights"], source="llm_selected_reward_weights")
    result["response_sha256"] = hashlib.sha256(_canonical(task).encode("utf-8")).hexdigest()
    return result


def baseline_task(shared_contract: dict, reward_templates: dict) -> dict:
    """Construct control weights from the same researcher-frozen task, not a second LLM plan."""
    templates = _template_specs(reward_templates)
    build_task_schema(shared_contract, templates)
    return _compiled(shared_contract, {name: 0 for name in templates}, source="zero_shaping_control")


def assert_matched_task(control: dict, guided: dict) -> None:
    """Only SHAPING and provenance may differ across the two compiled arms."""
    for task in (control, guided):
        if task["contract_sha256"] != contract_sha256(task["shared_contract"]):
            raise TaskSpecError("compiled_contract_hash_mismatch")
        if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
               for value in task["SHAPING"].values()):
            raise TaskSpecError("compiled_weights_invalid")
    common = ("schema_version", "execution_mode", "claim_scope", "contract_sha256", "shared_contract")
    if any(_canonical(control[key]) != _canonical(guided[key]) for key in common):
        raise TaskSpecError("unmatched_common_task")
    if set(control["SHAPING"]) != set(guided["SHAPING"]):
        raise TaskSpecError("unmatched_reward_templates")
    if any(value != 0 for value in control["SHAPING"].values()):
        raise TaskSpecError("control_shaping_must_be_zero")
