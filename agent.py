"""Run a bounded tool loop. Only Luna can propose a policy or rewrite its rule."""

from copy import deepcopy
from dataclasses import asdict
from enum import StrEnum
import json
from pathlib import Path

from joint import make_batch, rollout, WIDTH
from luna import EFFORT, MODEL, Policy, parse, read_reply

BUDGET = 8
TASK = """Act as the optimizer of a simulated robot joint. No shell, web, or external tools.
Return exactly one JSON response per turn. For each available trial propose absolute
weights (six numbers in [-12,12]) AND rewrite a short reusable rule for how the
next version should improve itself (under 400 characters). Use action trial.
The evaluator commits BOTH only on strictly lower validation RMSE. Read the latest
incumbent rule and tool feedback before proposing. A rejection leaves both unchanged.
Use all 8 trials. At remaining=0 use action finish, weights [], rule = a short conclusion.
A fixed PD controller plus your dot product with tanh([q,v/3,a/12,2q,v/1.5,a/6])
tracks a desired angle q, velocity v and acceleration a. Training signal is the mean
product of each feature with the PD correction torque. It suggests an additive change,
not an exact gradient. Validation RMSE (rad) is the sole selection criterion.
Each user or tool message includes the current incumbent. No test access."""


def observe(policy: Policy, train, valid) -> dict:
    """Measure the policy and round only the feedback exposed to the model."""
    data = rollout(train, policy.weights, teach=True)
    return {"policy": asdict(policy), "train": round(data["rmse"], 9),
            "signal": [round(x, 8) for x in data["signal"]],
            "valid": round(rollout(valid, policy.weights)["rmse"], 9)}


def mask_rules(messages: list[dict]) -> list[dict]:
    """Ablation: withhold proposed rule text from every turn of model context."""
    visible = deepcopy(messages)
    original = visible[1]["content"]["incumbent"]["policy"]["rule"]
    for msg in visible[2:]:
        if msg["role"] == "assistant":
            msg["tool_calls"][0]["arguments"]["rule"] = original
        else:
            for key in ("trial", "incumbent"):
                msg["content"][key]["policy"]["rule"] = original
    return visible


class Variant(StrEnum):
    """Only the information available after the shared first proposal changes."""
    FULL = "full"
    MASKED = "masked"
    NO_SIGNAL = "no_signal"
    CURRENT = "current"


def context(messages: list[dict], variant: Variant) -> list[dict]:
    """Construct the entire prompt, removing withheld fields from older turns too."""
    if len(messages) == 2:
        return messages
    match variant:
        case Variant.FULL:
            return messages
        case Variant.MASKED:
            return mask_rules(messages)
        case Variant.NO_SIGNAL:
            visible = deepcopy(messages)
            del visible[1]["content"]["incumbent"]["signal"]
            for msg in visible[2:]:
                if msg["role"] == "tool":
                    for key in ("trial", "incumbent"):
                        msg["content"][key].pop("signal", None)
            return visible
        case Variant.CURRENT:
            last = messages[-1]["content"]
            state = {key: last[key] for key in ("incumbent", "remaining")}
            return [messages[0], {"role": "user", "content": state}]
    raise ValueError(f"unknown ablation: {variant}")


def agent_loop(seed: int, path: Path, *, replay: bool = False,
               variant: Variant = Variant.FULL, first: str | None = None) -> list[dict]:
    """Append each complete turn, or reconstruct all decisions from recorded replies."""
    if (variant == Variant.FULL) != (first is None):
        raise ValueError("only ablations must supply the full run’s first reply")
    train, valid = make_batch(seed, "train"), make_batch(seed, "valid")
    initial = Policy([0.] * WIDTH, "Start with a conservative correction from training feedback.")
    best = observe(initial, train, valid)
    messages = [{"role": "system", "content": TASK},
                {"role": "user", "content": {"incumbent": best, "remaining": BUDGET}}]
    history = [best]
    records = []
    if replay:
        records = [json.loads(line) for line in path.read_text().splitlines()]
        if len(records) != BUDGET + 1:
            raise ValueError(f"{path}: incomplete or extra turns")
    else:
        path.touch(exist_ok=False)
    while True:
        index = len(history) - 1
        visible = context(messages, variant)
        if index == 0 and first is not None:
            raw = first
        else:
            raw = records[index]["reply"] if replay else read_reply(visible)
        proposal = parse(raw)
        if (proposal is None) != (index == BUDGET):
            raise ValueError("expected eight trials followed by finish")
        turn = {"seed": seed, "model": MODEL, "effort": EFFORT, "turn": index + 1,
                "input": visible[-1], "reply": raw}
        if variant != Variant.FULL:
            turn["variant"] = variant.value
        if index == 0:
            turn["system"] = messages[0]
        if proposal is not None:
            call = {"id": f"trial-{index+1}", "name": "trial", "arguments": asdict(proposal)}
            messages.append({"role": "assistant", "tool_calls": [call]})
            trial = observe(proposal, train, valid)
            accepted = trial["valid"] < best["valid"]
            if accepted:
                best = trial
            history.append(best)
            result = {"trial": trial, "accepted": accepted, "incumbent": best,
                      "remaining": BUDGET - index - 1}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
            turn["output"] = messages[-1]
            print(seed, index+1, trial["valid"], accepted, best["valid"], flush=True)
        if replay:
            if turn != records[index]:
                raise ValueError(f"{path}: mismatch at turn {index+1}")
        else:
            with path.open("a") as file:
                file.write(json.dumps(turn, ensure_ascii=False, allow_nan=False) + "\n")
        if proposal is None:
            return history
