# Adapted from Apache-2.0-licensed datawhalechina/agentic-rl-lab
# at 22ebde3d5299736cbeb0cdf2dc3b9d6677bcd6ae (experiments/tempo).
"""Model-facing messages and token boundaries for the Datawhale recipe."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any


TOOL_NAME = "alfworld_step"
INVALID_ACTION = "__invalid_tool_call__"
ALFWORLD_TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Execute exactly one text action in the current ALFWorld state. "
            "Copy object and receptacle names exactly, including numeric suffixes such as "
            "'apple 1' and 'fridge 1'. Common command forms are: 'go to <receptacle>', "
            "'open <receptacle>', 'close <receptacle>', "
            "'take <object> from <receptacle>', 'move <object> to <receptacle>', "
            "'inventory', 'examine <thing>', 'use <object>', "
            "'heat <object> with <receptacle>', "
            "'clean <object> with <receptacle>', 'cool <object> with <receptacle>', "
            "'slice <object> with <object>', and 'look'."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "description": (
                        "One ALFWorld command. Use the exact spelling and numbering shown "
                        "by the environment. Do not include explanations in this string."
                    ),
                },
            },
            "required": ["action"],
        },
    },
}

ACTOR_SYSTEM_PROMPT = """You are an autonomous agent in the text-only ALFWorld environment.
Complete the household task using as few valid steps as you can.

At every turn:
1. Reason from the task, complete tool history, current observation, and available actions.
2. Call alfworld_step exactly once with one action string.
3. Wait for the next environment observation before choosing another action.

Object names include instance numbers. For example, "apple 1" and "fridge 1" are complete
environment identifiers; copy them exactly. Never invent abbreviations such as "fridage 1".
Do not claim the task is complete yourself. The environment decides completion."""

CRITIC_SYSTEM_PROMPT = """You are a value estimator for an autonomous agent in the text-only ALFWorld environment.
The agent is mid-episode. You see its task, its full interaction history, and privileged
reference information (an expert walkthrough) that the agent itself cannot see.

Estimate the probability that this agent will eventually complete the task from the
current state. Judge:
- what the agent has already accomplished and understood so far,
- whether its current hypothesis and plan still lead to a valid solution (check it
  against the walkthrough),
- what obstacles remain.

Be concise. End your reply with exactly one line of the form
<value>0.42</value>
where the number is your probability estimate between 0.00 and 1.00. Do not call tools."""

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL)
XML_ACTION = re.compile(
    r"<function=alfworld_step>\s*<parameter=action>\s*(.*?)\s*</parameter>\s*</function>", re.IGNORECASE | re.DOTALL
)


def canonical_action(action: str) -> str:
    return " ".join(action.lower().split())


def parse_action(text: str) -> str | None:
    """Accept exactly one final XML or JSON call to alfworld_step."""
    if (
        len(re.findall(r"<tool_call>", text, re.IGNORECASE)) != 1
        or len(re.findall(r"</tool_call>", text, re.IGNORECASE)) != 1
    ):
        return None
    match = TOOL_CALL.search(text)
    if match is None or text[match.end() :].strip():
        return None
    body = match[1]
    xml = XML_ACTION.fullmatch(body)
    if xml:
        command = xml[1]
    else:
        try:
            tool = json.loads(body)
            if not isinstance(tool, dict) or tool.get("name") != TOOL_NAME:
                return None
            arguments = tool.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return None
        command = arguments.get("action") if isinstance(arguments, dict) else None
    if not isinstance(command, str) or "\n" in command.strip() or "\r" in command.strip():
        return None
    return canonical_action(command) or None


def _available_actions(actions: Sequence[str]) -> list[str]:
    return [
        "Available actions (copy one exactly):",
        *(f"- {canonical_action(action)}" for action in actions if action != "help"),
    ]


def initial_messages(task: str, observation: str, actions: Sequence[str]) -> list[dict[str, str]]:
    content = [f"Task: {task}", "Current step: 1", "Current observation:", observation]
    content.extend(_available_actions(actions))
    content.append("Choose the next action by calling alfworld_step exactly once.")
    return [{"role": "system", "content": ACTOR_SYSTEM_PROMPT}, {"role": "user", "content": "\n".join(content)}]


def tool_result(
    step: int, observation: str, actions: Sequence[str], *, valid: bool, admissible: bool, done: bool, won: bool
) -> dict[str, str]:
    if won:
        status = "Task completed successfully."
    elif done:
        status = "Episode ended without success."
    elif not valid:
        status = "Invalid tool-call format; the environment state did not advance."
    elif not admissible:
        status = "The action was not admissible; choose an available action."
    else:
        status = "Action executed."
    content = [f"ALFWorld step {step} result: {status}", "Current observation:", observation]
    if not done:
        content.extend(_available_actions(actions))
    return {"role": "tool", "tool_call_id": f"tempo-{step}", "name": TOOL_NAME, "content": "\n".join(content)}


def critic_messages(task: str, walkthrough: Sequence[str], messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    history = []
    for message in messages:
        content = message["content"].strip()
        if message["role"] == "user":
            history.append(f"Initial situation:\n{content}")
        elif message["role"] == "assistant":
            history.append(f"Actor: {content}")
        elif message["role"] == "tool":
            observation = content.split("Available actions", 1)[0].rstrip()
            history.append(f"Environment: {observation}")

    walkthrough_lines = [f"  {index}. {step}" for index, step in enumerate(walkthrough, 1)]
    content = "\n".join(
        [
            "An ALFWorld episode is in progress.",
            f"Task: {task}",
            "",
            "Privileged reference (expert walkthrough, hidden from the agent):",
            *(walkthrough_lines or ["  (empty)"]),
            "",
            "Interaction history:",
            "\n\n".join(history) or "(The episode has just started.)",
            "",
            "Estimate the probability that the agent eventually completes the task from the current state.",
        ]
    )
    return [{"role": "system", "content": CRITIC_SYSTEM_PROMPT}, {"role": "user", "content": content}]


def render_chat(
    tokenizer: Any, messages: Sequence[dict[str, str]], *, actor: bool, add_generation_prompt: bool = True
) -> list[int]:
    options = {"tools": [ALFWORLD_TOOL]} if actor else {}
    tokens = tokenizer.apply_chat_template(
        list(messages), tokenize=True, add_generation_prompt=add_generation_prompt, enable_thinking=False, **options
    )
    if isinstance(tokens, Mapping):
        tokens = tokens["input_ids"]
    return list(tokens)


def next_actor_suffix(
    tokenizer: Any, messages: Sequence[dict[str, str]], completion: list[int], result: dict[str, str]
) -> list[int]:
    """Derive the template suffix for an unchanged sampled prefix."""
    prompt = render_chat(tokenizer, messages, actor=True)
    placeholder = [*messages, {"role": "assistant", "content": "x"}]
    closed = render_chat(tokenizer, placeholder, actor=True, add_generation_prompt=False)
    anchor = prompt + tokenizer.encode("x", add_special_tokens=False)
    if closed[: len(anchor)] != anchor:
        raise ValueError("Chat template cannot locate the assistant closing boundary")
    closing = closed[len(anchor) :]
    with_observation = render_chat(tokenizer, [*placeholder, result], actor=True)
    if with_observation[: len(closed)] != closed:
        raise ValueError("Chat template rewrote the prefix when adding the tool result")
    overlap = next(
        (size for size in range(min(len(closing), len(completion)), 0, -1) if completion[-size:] == closing[:size]),
        0,
    )
    return closing[overlap:] + with_observation[len(closed) :]
