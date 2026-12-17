"""Prompts used by ConfSFT.

Reasoning prompt, answer-elicitation prompt, and the priming prefix that
precedes the percentage label.
"""

from __future__ import annotations

BASE_REASONING_INSTRUCTION = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)


def _digit_instruction(max_digit: int) -> str:
    return (
        "When you are uncertain or decide to verify a previous step, you may report "
        f"your current confidence in the answer so far as a single digit from 0 to {max_digit} "
        f"(0 = very low confidence, {max_digit} = very high confidence) "
        "using the XML tag below, placed at that point in your reasoning:\n"
        "<confidence>DIGIT</confidence>"
    )


def _verbal_instruction(labels: list[str]) -> str:
    return (
        "When you are uncertain or decide to verify a previous step, you may report "
        "your current confidence in the answer so far using one of the following labels "
        f"(ordered from least to most confident): {', '.join(labels)}. "
        "Place the label inside the XML tag below at that point in your reasoning:\n"
        f"<confidence>{'|'.join(labels)}</confidence>"
    )


def _percent_instruction() -> str:
    return (
        "When you are uncertain or decide to verify a previous step, you may report "
        "your current confidence in the answer so far as a percentage from 0% to 100% "
        "(0% = very low confidence, 100% = very high confidence) "
        "using the XML tag below, placed at that point in your reasoning:\n"
        "<confidence>PERCENT%</confidence>"
    )


CONFIDENCE_INSTRUCTION_DIGIT3 = _digit_instruction(2)
CONFIDENCE_INSTRUCTION_DIGIT5 = _digit_instruction(4)
CONFIDENCE_INSTRUCTION_DIGIT10 = _digit_instruction(9)

CONFIDENCE_INSTRUCTION_VERBAL3 = _verbal_instruction(
    ["unlikely", "even chance", "likely"]
)
CONFIDENCE_INSTRUCTION_VERBAL5 = _verbal_instruction(
    ["highly unlikely", "unlikely", "even chance", "likely", "highly likely"]
)
CONFIDENCE_INSTRUCTION_VERBAL10 = _verbal_instruction(
    [
        "almost no chance", "highly unlikely", "chances are slight",
        "unlikely", "less than even", "better than even",
        "likely", "very good chance", "highly likely", "almost certain",
    ]
)

CONFIDENCE_INSTRUCTION_PERCENT50 = _percent_instruction()
CONFIDENCE_INSTRUCTION_PERCENT20 = _percent_instruction()
CONFIDENCE_INSTRUCTION_PERCENT100 = _percent_instruction()

# Legacy alias — `CONFIDENCE_INSTRUCTION` used to be the digit_10 default.
CONFIDENCE_INSTRUCTION = CONFIDENCE_INSTRUCTION_DIGIT10

INSTRUCTION_BY_SCHEME: dict[str, str] = {
    "digit_3":  CONFIDENCE_INSTRUCTION_DIGIT3,
    "digit_5":  CONFIDENCE_INSTRUCTION_DIGIT5,
    "digit_10": CONFIDENCE_INSTRUCTION_DIGIT10,
    "verbal_3":  CONFIDENCE_INSTRUCTION_VERBAL3,
    "verbal_5":  CONFIDENCE_INSTRUCTION_VERBAL5,
    "verbal_10": CONFIDENCE_INSTRUCTION_VERBAL10,
    "percent_50": CONFIDENCE_INSTRUCTION_PERCENT50,
    "percent_20": CONFIDENCE_INSTRUCTION_PERCENT20,
    "percent_100": CONFIDENCE_INSTRUCTION_PERCENT100,
}

TRIAL_ANSWER_PROMPT = "\n**Final Answer**\n\nThe final answer is \\boxed{"

# Code DEER: boxed math does not induce a program. Open a Python fence so the
# trial continuation is source, matching LCB's "```python ... ```" instruction.
TRIAL_ANSWER_PROMPT_CODE = "\n```python\n"
# If the trial program is longer than this, confidence is the geomean of only
# these leading token probabilities (DEER coding protocol).
CODE_CONFIDENCE_TOKEN_CAP = 50


def clean_trial_answer(text: str) -> str:
    """Extract the boxed answer from a trial-answer generation.

    The trial-answer cue ends with ``\\boxed{`` (one brace already open), so the
    model's generated text is the boxed payload plus trailing junk, e.g. ``"11}."``
    or ``"\\frac{1}{2}}."``. Walk the brace depth (starting at 1) and return the
    content up to the matching close brace, stripped.
    """
    if not text:
        return ""
    depth = 1
    out: list[str] = []
    for ch in text:
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out.append(ch)
    return "".join(out).strip()


def answer_preamble(ans: str) -> str:
    """Preamble prepended to the priming prefix when ``prefix_include_trial_answer``
    is on: e.g. ``"The answer is 11. "``. Empty string if the answer is blank."""
    ans = clean_trial_answer(ans)
    return f"The answer is {ans}. " if ans else ""


# System prompt for Nemotron models — enables chain-of-thought thinking mode.
NEMOTRON_SYSTEM_PROMPT = "detailed thinking on"


# ── Per-Wait priming prefix (used by the `per_wait_prefix` SFT supervision) ────
# Injected inline at each Wait. The prefix defines the scale every time because
# the upfront confidence instruction is dropped from the user prompt in that mode.

def _digit_prefix(max_digit: int) -> str:
    return (
        f"From 0 (very low) to {max_digit} (very high), "
        "my confidence in the answer so far is"
    )


def _verbal_prefix(labels: list[str]) -> str:
    # Oxford-style list with "or" before the final label.
    if len(labels) > 1:
        listed = ", ".join(labels[:-1]) + f", or {labels[-1]}"
    else:
        listed = labels[0]
    return f"Choosing from {listed}, my confidence in the answer so far is"


def _percent_prefix() -> str:
    # Percentage schemes share one prefix regardless of K — the model learns the
    # emitted granularity (2% vs 5% steps) from the SFT targets. "very low" is
    # anchored at 0%, not the smallest bucket, so the scale reads naturally.
    return (
        "From 0% (very low) to 100% (very high), "
        "my confidence in the answer so far is"
    )


PRIMING_PREFIX_BY_SCHEME: dict[str, str] = {
    "digit_3":  _digit_prefix(2),
    "digit_5":  _digit_prefix(4),
    "digit_10": _digit_prefix(9),
    "verbal_3":  _verbal_prefix(["unlikely", "even chance", "likely"]),
    "verbal_5":  _verbal_prefix(
        ["highly unlikely", "unlikely", "even chance", "likely", "highly likely"]
    ),
    "verbal_10": _verbal_prefix(
        [
            "almost no chance", "highly unlikely", "chances are slight",
            "unlikely", "less than even", "better than even",
            "likely", "very good chance", "highly likely", "almost certain",
        ]
    ),
    "percent_50": _percent_prefix(),
    "percent_20": _percent_prefix(),
    "percent_100": _percent_prefix(),
}


def build_user_prompt(
    problem: str,
    bucket_scheme: str = "digit_10",
    *,
    drop_confidence_instruction: bool = False,
) -> str:
    if drop_confidence_instruction:
        return f"{problem}\n\n{BASE_REASONING_INSTRUCTION}"
    instruction = INSTRUCTION_BY_SCHEME.get(bucket_scheme, CONFIDENCE_INSTRUCTION_DIGIT10)
    return f"{problem}\n\n{BASE_REASONING_INSTRUCTION}\n{instruction}"


def build_messages(
    problem: str,
    system_prompt: str | None = None,
    bucket_scheme: str = "digit_10",
    *,
    drop_confidence_instruction: bool = False,
) -> list[dict[str, str]]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({
        "role": "user",
        "content": build_user_prompt(
            problem,
            bucket_scheme=bucket_scheme,
            drop_confidence_instruction=drop_confidence_instruction,
        ),
    })
    return messages
