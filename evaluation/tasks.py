"""Pure validation and scoring helpers for the V04 task protocol."""

from dataclasses import dataclass
from pathlib import Path
import re

from evaluation.data import task_prompt
from evaluation.spanish import score_spanish


PARSER_VERSION = "1"
MAX_NEW_TOKENS = 512
VOCAB_SIZE = 151_936
OPTION_LABELS = (" A", " B", " C", " D")
PILOT_OPTION_IDS = (362, 425, 356, 422)
_GSM8K_TEMPLATE = Path(__file__).with_name("prompts") / "gsm8k.txt"
_FINAL_ANSWER = re.compile(r"#### (-?(?:[0-9]+|[1-9][0-9]{0,2}(?:,[0-9]{3})+))")


def render_prompt(row):
    if row["domain"] == "local_es":
        return row["question"]
    prompt = task_prompt(row)
    if row["domain"] == "gsm8k":
        template = _GSM8K_TEMPLATE.read_text(encoding="utf-8").removesuffix("\n")
        if template.format(question=row["question"]) != prompt:
            raise ValueError("GSM8K template differs from the indexed prompt")
    return prompt


def parse_answer(text):
    """Parse one marked integer on the final nonblank line."""
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    markers = [line for line in lines if line.lstrip().startswith("####")]
    if len(markers) != 1 or markers[0] != lines[-1]:
        raise ValueError("expected exactly one final answer line")
    match = _FINAL_ANSWER.fullmatch(markers[0])
    if match is None:
        raise ValueError("invalid final answer line")
    return int(match[1].replace(",", ""))


def _nonnegative_integer(value):
    return type(value) is int and value >= 0


def _token_id(value):
    return type(value) is int and 0 <= value < VOCAB_SIZE


def check_context(prompt_ids, *, limit, reserve):
    if not _nonnegative_integer(limit) or not _nonnegative_integer(reserve):
        raise ValueError("context limit and reserve must be nonnegative integers")
    if not prompt_ids or len(prompt_ids) + reserve > limit:
        raise ValueError("prompt and reserved output exceed the usable context")
    if not all(map(_token_id, prompt_ids)):
        raise ValueError("invalid prompt token IDs")


def check_fresh_cache(occupied_tokens):
    if type(occupied_tokens) is not int or occupied_tokens != 0:
        raise ValueError("KV cache must be empty before processing a prompt")


def option_tokens(encode, reference_encode):
    """Validate bare-token encoders and return option IDs in ABCD order."""
    for encoder in (encode, reference_encode):
        encodings = [tuple(encoder(label)) for label in OPTION_LABELS]
        if any(len(ids) != 1 for ids in encodings):
            raise ValueError("each MMLU option must encode as one token")
        ids = tuple(encoded[0] for encoded in encodings)
        if not all(map(_token_id, ids)) or ids != PILOT_OPTION_IDS:
            raise ValueError("MMLU option token IDs differ from the documented pilot")
    return PILOT_OPTION_IDS


@dataclass(frozen=True)
class GenerationScore:
    status: str
    prediction: int | str | None
    stop_reason: str
    token_count: int
    parser_version: str = PARSER_VERSION


def score_generation(reference, generated_ids, eos_id, *, decode, domain="gsm8k"):
    """Validate the generated token trace, which includes EOS when emitted."""
    if domain not in ("gsm8k", "local_es"):
        raise ValueError("unknown generation task")
    expected = parse_answer(reference) if domain == "gsm8k" else reference
    if not _token_id(eos_id) or not all(map(_token_id, generated_ids)):
        raise ValueError("invalid generated token IDs or EOS ID")
    token_count = len(generated_ids)
    if token_count > MAX_NEW_TOKENS or eos_id in generated_ids[:-1]:
        raise ValueError("generation exceeded the token limit or continued after EOS")
    if not generated_ids or generated_ids[-1] != eos_id:
        if token_count != MAX_NEW_TOKENS:
            raise ValueError("generation stopped before EOS and before the token limit")
        return GenerationScore("truncated", None, "length", token_count)
    content_ids = generated_ids[:-1]
    text = decode(content_ids) if content_ids else ""
    if not isinstance(text, str):
        raise ValueError("token decoder must return text")
    if domain == "local_es":
        if not text.strip():
            return GenerationScore("invalid", None, "eos", token_count)
        status = "correct" if score_spanish(text, expected) else "incorrect"
        return GenerationScore(status, text.strip(), "eos", token_count)
    try:
        prediction = parse_answer(text)
    except ValueError:
        return GenerationScore("invalid", None, "eos", token_count)
    status = "correct" if prediction == expected else "incorrect"
    return GenerationScore(status, prediction, "eos", token_count)


def run_tasks(model, manifest, config) -> Path:
    """Run the development-only Qwen3 task reader."""
    from .task_runner import run_tasks as execute
    return execute(model, manifest, config)
