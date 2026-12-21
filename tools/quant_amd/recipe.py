"""M01 development recipe. V05 owns the separate, signed confirmation lock."""

import hashlib
import json
from pathlib import Path


_PROTOCOL = Path(__file__).resolve().parents[2] / "docs/validacion-amd/protocolo-v0.json"
_PROTOCOL_SHA256 = "806c4f6779d804c9b37d0e789c1497e223c0cd3184ecc7ff814bfbe9c8487d43"
# Append a new ID for a revised recipe. Never regenerate existing entries.
_REGISTERED_SHA256 = {
    "fisher-trellis2-h64-v0": "f97151a7a84511b020ec8f9a5466500cb2f1e7ededdbe702c36410a077a0f76d",
}


def _canonical(value) -> bytes:
    """Compact Python JSON with sorted keys, finite numbers and literal UTF-8."""
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid canonical JSON") from exc


def development_recipe() -> dict:
    """Construct the only registered proposal. Parameter changes require a new version."""
    protocol = json.loads(_PROTOCOL.read_text("utf-8"))
    if hashlib.sha256(_canonical(protocol)).hexdigest() != _PROTOCOL_SHA256:
        raise ValueError("protocol changed under v0, review and register a new version")

    # Bank IDs bind proposal generation, including the original FP16 scales.
    selectors = {
        "A": ("direct", "diag_F"),
        "B": ("direct", "block_F"),
        "C": ("direct", "block_R"),
        "D": ("predictive", "block_R"),
        "E": ("predictive", "joint_R"),
        "RND": ("random", "block_R"),
        "PERM": ("predictive", "signed_joint_R"),
        "X": ("activation", "block_R"),
    }
    return {
        "recipe_id": "fisher-trellis2-h64-v0",
        "protocol_sha256": _PROTOCOL_SHA256,
        "status": "development",
        **{key: protocol[key] for key in (
            "protocol_id", "scope", "local_reference", "method", "evaluation", "package"
        )},
        "data": {
            "split": "V01",
            "fit_per_domain": 128,
            "dev_per_domain": 64,
            "test_min_per_domain": 256,
            "historical_inputs": "development_only",
            "sampling": "one_prefix_per_document_nested_balanced_shared_draws",
        },
        "estimator": {
            "F": "predictive_teacher_score_gram_mean",
            "R": "truncated_svd_gram_plus_nonnegative_diagonal_residual",
            "coordinates": "Trellis2_H64",
            "proposal": "same_norm_fixed_fp16_scale_diagonal_viterbi_no_retries",
            "norm_floor": 1e-12,
            "no_signal": "retain_original",
        },
        "algorithm": {
            "A0": {"source": "FisherPilot", "search": False},
            **{arm: {"bank": bank, "metric": metric, "mask": "eligible_units_sha256"}
               for arm, (bank, metric) in selectors.items()},
        },
        "selection": {
            "units": ["calibration_diagonal_desc", "index_asc"],
            "exclude": "fixed_q4_0",
            "tuple": ["cost_asc", "original_first", "lexicographic"],
            "filters": ["rank_below_numerical_rank", "P05_budget"],
            "configuration": ["median_dev_KL_E_asc", "rank_asc", "n_fit_documents_asc"],
        },
        # No invented revisions, hashes or sign-offs. V05 binds evidence externally
        # so the manifests may reference this recipe without a circular digest.
        "pending": dict.fromkeys(protocol["required_before_freeze"]),
    }


def validate_recipe(recipe: dict) -> None:
    """Validate a development plan, never authorize opening confirmation data."""
    expected = development_recipe()
    if not isinstance(recipe, dict) or recipe.keys() != expected.keys():
        raise ValueError("unexpected or missing recipe fields")
    for key, value in expected.items():
        # JSON bytes distinguish bool/int and int/float even when Python compares equal.
        if _canonical(recipe[key]) != _canonical(value):
            raise ValueError(f"{key} differs from the registered development recipe")
    if hashlib.sha256(_canonical(recipe)).hexdigest() != _REGISTERED_SHA256.get(recipe["recipe_id"]):
        raise ValueError("unregistered recipe_id or changed content under an existing version")


def recipe_sha256(recipe: dict) -> str:
    """Identify a validated M01 input independently of file formatting."""
    validate_recipe(recipe)
    return hashlib.sha256(_canonical(recipe)).hexdigest()
