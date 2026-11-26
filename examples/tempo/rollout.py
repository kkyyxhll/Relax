"""TEMPO rollouts for the existing Relax ALFWorld environment."""

from __future__ import annotations

import asyncio
import json
import math
import random
import re
from argparse import Namespace
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path
from statistics import mean
from typing import Any

from examples.on_policy_distillation.agentic_opd.alfworld.app.env_alfworld import AlfworldEnv
from examples.tempo import protocol
from relax.algorithms.rewards import normalize_group_mean_std
from relax.engine.rollout.base_types import RolloutFnTrainOutput
from relax.engine.rollout.sglang_rollout import GenerateState
from relax.utils import tracking_utils
from relax.utils.async_utils import run
from relax.utils.logging_utils import get_logger
from relax.utils.metrics.metric_utils import compute_rollout_step
from relax.utils.training.train_dump_utils import save_debug_rollout_data
from relax.utils.types import Sample
from relax.utils.utils import put_rollout_batch


logger = get_logger(__name__)
ADVANTAGE_EPSILON = 1e-8
VALUE = re.compile(r"<value>\s*([0-9]*\.?[0-9]+)\s*</value>", re.IGNORECASE)
ACTOR_PROMPT = (
    "You are playing a text-only household task. Use the observations to plan and complete the task. "
    "Choose exactly one available action, copying it verbatim. End your reply with <action>the action</action>."
)
CRITIC_PROMPT = (
    "Estimate the probability that this agent will complete its ALFWorld task from the current state. "
    "Use the interaction history and the private expert walkthrough to judge progress, mistakes, and remaining work. "
    "Account for the remaining number of turns. Briefly explain your estimate and end with <value>0.42</value>, "
    "using a probability between 0 and 1. Do not choose an action."
)


@dataclass(frozen=True)
class Config:
    data: Path
    state_dir: Path
    warmup_updates: int
    warmup_games: int
    macro_rounds: int
    max_steps: int
    capacity: int
    endpoint_samples: int
    critic_tokens: int
    actor_history_length: int | None = None
    algorithm: str = "tempo"
    critic_reward: str = "absolute"
    prefix_weight_cap: float = 5.0
    actor_protocol: str = "relax"

    @classmethod
    def load(cls, checkpoint_dir: str) -> Config:
        run_dir = Path(checkpoint_dir).parent
        payload = json.loads((run_dir / "tempo_config.json").read_text())
        payload = payload.get("tempo_config", payload)
        config = cls(data=Path(payload.pop("data")), state_dir=run_dir / "states", **payload)
        if not 0 < config.macro_rounds < config.max_steps <= 50:
            raise ValueError("TEMPO requires 0 < macro rounds < max steps <= 50 for the ALFWorld config")
        if config.actor_history_length is not None and config.actor_history_length < 0:
            raise ValueError("ALFWorld actor history length must be nonnegative")
        if config.algorithm not in {"grpo", "tempo", "tempo_is"} or config.critic_reward not in {
            "absolute",
            "squared",
        }:
            raise ValueError("Invalid ALFWorld algorithm or critic reward")
        if config.actor_protocol not in {"datawhale", "relax"}:
            raise ValueError(f"Unknown TEMPO actor protocol: {config.actor_protocol}")
        if not math.isfinite(config.prefix_weight_cap) or config.prefix_weight_cap < 0:
            raise ValueError("TEMPO prefix weight cap must be finite and nonnegative (0 disables clipping)")
        if 0 < config.prefix_weight_cap < 1:
            raise ValueError("A nonzero TEMPO prefix weight cap must be at least 1")
        if (
            config.warmup_updates < 0
            or min(config.warmup_games, config.capacity, config.endpoint_samples, config.critic_tokens) <= 0
        ):
            raise ValueError("Invalid TEMPO rollout settings")
        return config


@dataclass(frozen=True)
class State:
    game: str
    seed: int
    task: str
    observation: str
    admissible: list[str]
    responses: list[str]
    observations: list[str]
    tokens: list[int]
    policy_positions: list[int] = field(default_factory=list)
    behavior_logprobs: list[float] = field(default_factory=list)
    messages: list[dict[str, str]] | None = None
    actions: list[str] | None = None


@dataclass
class Branch:
    sample: Sample
    won: bool
    states: list[State]
    endpoint: State | None


@dataclass(frozen=True)
class Generation:
    tokens: list[int]
    logprobs: list[float]
    text: str
    version: str
    truncated: bool


@cache
def _walkthrough(game: str) -> tuple[str, ...]:
    data = json.loads(Path(game).read_text())
    return tuple(data["walkthrough"]) if data.get("solvable") and data.get("walkthrough") else ()


@contextmanager
def _environment(config: Config, game: str, seed: int) -> Iterator[tuple[AlfworldEnv, str]]:
    config_path = (
        Path(__file__).resolve().parents[1] / "on_policy_distillation/agentic_opd/alfworld/app/config_tw.yaml"
    )
    env = AlfworldEnv(
        game_file=game,
        config_path=str(config_path),
        max_turns=config.max_steps,
        history_length=config.actor_history_length or 0,
    )
    try:
        env.env.seed(seed)
        yield env, env.reset()
    finally:
        env.env.close()


def _restore(env: AlfworldEnv, state: State) -> None:
    replay = state.responses if state.actions is None else [f"<action>{action}</action>" for action in state.actions]
    for response, observation in zip(replay, state.observations[1:], strict=True):
        _, done, _ = env.step(response)
        if done or env.prev_obs != observation:
            raise RuntimeError(f"ALFWorld replay diverged for {state.game} at turn {env.turn}")
    if (env.task, env.prev_obs, sorted(env.admissible)) != (state.task, state.observation, sorted(state.admissible)):
        raise RuntimeError(f"ALFWorld replay diverged for {state.game} at turn {env.turn}")


def _render(tokenizer: Any, user: str, system: str = "", *, enable_thinking: bool = False) -> str:
    messages = [{"role": "user", "content": user}]
    if system:
        messages.insert(0, {"role": "system", "content": system})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )


def _observe(env: AlfworldEnv) -> str:
    actions = "\n".join(f"- {action}" for action in env.admissible if action != "help")
    return f"Turn {env.turn + 1}:\n{env.prev_obs}\n\nAvailable actions:\n{actions}"


def _snapshot(
    game: str,
    seed: int,
    env: AlfworldEnv,
    responses: list[str],
    observations: list[str],
    tokens: list[int],
    *,
    messages: list[dict[str, str]] | None = None,
    actions: list[str] | None = None,
) -> State:
    return State(
        game,
        seed,
        env.task,
        env.prev_obs,
        list(env.admissible),
        list(responses),
        list(observations),
        list(tokens),
        messages=list(messages) if messages is not None else None,
        actions=list(actions) if actions is not None else None,
    )


def _read_states(config: Config, rollout_id: int) -> list[State]:
    if rollout_id <= config.warmup_updates:
        return []
    path = config.state_dir / f"{rollout_id - 1}.json"
    return [State(**payload) for payload in json.loads(path.read_text())]


def _write_states(config: Config, rollout_id: int, states: list[State]) -> None:
    config.state_dir.mkdir(parents=True, exist_ok=True)
    path = config.state_dir / f"{rollout_id}.json"
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps([asdict(state) for state in states], ensure_ascii=False))
    pending.replace(path)


class TempoRollout:
    def __init__(self, args: Namespace, config: Config, rollout_id: int, data_source: Any) -> None:
        self.config = config
        self.data_source = data_source
        self.engine = GenerateState(args)
        self.tokenizer = self.engine.tokenizer
        self.url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
        self.max_context = args.rollout_max_context_len
        self.actor_tokens = args.rollout_max_response_len
        self.group_size = args.n_samples_per_prompt
        self.group_count = args.rollout_batch_size
        self.rng = random.Random(args.rollout_seed + rollout_id)
        self.versions: set[str] = set()
        self.replayed = 0
        self.critic_prompt_too_long = 0
        self.index = rollout_id * args.global_batch_size
        if self.group_size < 2 or self.group_count <= 0 or self.group_count % 2:
            raise ValueError("TEMPO requires an even rollout batch size and at least two samples per group")
        if self.group_count * self.group_size != args.global_batch_size:
            raise ValueError("TEMPO requires one full GRPO batch per rollout")
        if config.algorithm == "tempo_is" and not (
            args.rollout_temperature == 1.0 and args.rollout_top_p == 1.0 and args.rollout_top_k <= 0
        ):
            raise ValueError("Prefix IS requires temperature 1, top-p 1 and disabled top-k for actor sampling")
        if not self.max_context or self.max_context <= max(self.actor_tokens, config.critic_tokens):
            raise ValueError("TEMPO requires a rollout context limit larger than the actor and critic budgets")
        self.eos = self.tokenizer.eos_token_id
        if self.eos is None:
            raise ValueError("TEMPO requires a chat tokenizer with an EOS token")

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    async def _generate(
        self, prompt: list[int], budget: int, sampling_params: dict[str, Any] | None = None
    ) -> Generation:
        stop = {}
        if self.config.actor_protocol == "datawhale" and self.tokenizer.eos_token:
            stop = {"stop": [self.tokenizer.eos_token]}
        output = await self.engine.post_generate(
            self.url,
            {
                "input_ids": prompt,
                "return_logprob": True,
                "sampling_params": {
                    **self.engine.sampling_params,
                    **(sampling_params or {}),
                    **stop,
                    "max_new_tokens": budget,
                    "skip_special_tokens": False,
                },
            },
        )
        meta = output["meta_info"]
        pairs = meta["output_token_logprobs"]
        if not pairs:
            raise RuntimeError(f"SGLang returned an empty token completion: {meta['finish_reason']}")
        version = str(meta.get("weight_version", ""))
        if version:
            self.versions.add(version)
        finish = meta["finish_reason"]["type"]
        if finish not in ("stop", "length"):
            raise RuntimeError(f"SGLang stopped a TEMPO request unexpectedly: {meta['finish_reason']}")
        tokens = [item[1] for item in pairs]
        text = (
            self.tokenizer.decode(tokens, skip_special_tokens=True)
            if self.config.actor_protocol == "datawhale"
            else output["text"]
        )
        return Generation(tokens, [item[0] for item in pairs], text, version, finish == "length")

    def _initial_state(self, game: str, seed: int) -> State:
        with _environment(self.config, game, seed) as (env, prompt):
            if self.config.actor_protocol == "datawhale":
                messages = protocol.initial_messages(env.task, env.prev_obs, env.admissible)
                tokens = protocol.render_chat(self.tokenizer, messages, actor=True)
                return _snapshot(game, seed, env, [], [env.prev_obs], tokens, messages=messages, actions=[])
            if self.config.actor_history_length is None:
                rendered = _render(self.tokenizer, _observe(env), ACTOR_PROMPT)
            else:
                rendered = _render(self.tokenizer, prompt, enable_thinking=True)
            return _snapshot(game, seed, env, [], [env.prev_obs], self._encode(rendered))

    async def fresh(self, count: int) -> list[State]:
        if not count:
            return []
        groups = await self.data_source.get_samples.remote(count)
        states = []
        for group in groups:
            game = str(self.config.data / group[0].metadata["game_file"])
            if self.config.algorithm != "grpo" and not _walkthrough(game):
                raise ValueError(f"Missing expert walkthrough for ALFWorld game {game}")
            states.append(self._initial_state(game, self.rng.randrange(2**31)))
        return states

    async def actor(
        self, start: State, full_episode: bool, *, sampling_params: dict[str, Any] | None = None
    ) -> Branch:
        config = self.config
        tokens = list(start.tokens)
        responses = list(start.responses)
        observations = list(start.observations)
        datawhale = config.actor_protocol == "datawhale"
        if datawhale and (
            start.messages is None
            or start.actions is None
            or len(start.actions) != len(start.responses)
            or len(start.messages) != 2 + 2 * len(start.responses)
        ):
            raise ValueError("The Datawhale actor protocol requires aligned messages and executed actions")
        messages = list(start.messages) if start.messages is not None else []
        actions = list(start.actions) if start.actions is not None else []
        mask: list[int] = []
        logprobs: list[float] = []
        versions: list[str] = []
        states: list[State] = []
        positions = list(start.policy_positions)
        behavior = list(start.behavior_logprobs)
        endpoint = None
        won = False
        reason = "context_exhausted"
        actor_tokens = sampling_params["max_new_tokens"] if sampling_params is not None else self.actor_tokens
        with _environment(config, start.game, start.seed) as (env, _):
            _restore(env, start)
            limit = config.max_steps if full_episode else min(config.max_steps, env.turn + config.macro_rounds)
            while env.turn < limit:
                budget = min(actor_tokens, self.max_context - len(tokens))
                if budget <= 0:
                    break
                generated = await self._generate(tokens, budget, sampling_params)
                if not full_episode:
                    positions.extend(range(len(tokens), len(tokens) + len(generated.tokens)))
                    behavior.extend(generated.logprobs)
                tokens.extend(generated.tokens)
                mask.extend([1] * len(generated.tokens))
                logprobs.extend(generated.logprobs)
                versions.append(generated.version)
                if generated.truncated and not datawhale:
                    reason = "context_exhausted" if budget < actor_tokens else "finish_length"
                    break
                responses.append(generated.text)
                if datawhale:
                    action = protocol.parse_action(generated.text)
                    command = action if action is not None else protocol.INVALID_ACTION
                    admissible = any(command == protocol.canonical_action(item) for item in env.admissible)
                    _, done, info = env.step(f"<action>{command}</action>")
                    result = protocol.tool_result(
                        env.turn,
                        env.prev_obs,
                        env.admissible,
                        valid=action is not None,
                        admissible=admissible,
                        done=done,
                        won=info["won"],
                    )
                    suffix = protocol.next_actor_suffix(self.tokenizer, messages, generated.tokens, result)
                    messages.extend(({"role": "assistant", "content": generated.text}, result))
                    actions.append(command)
                else:
                    next_prompt, done, info = env.step(generated.text)
                    suffix = []
                    if not done:
                        suffix = [self.eos] if tokens[-1] != self.eos else []
                        if config.actor_history_length is None:
                            rendered = _render(self.tokenizer, _observe(env))
                        else:
                            rendered = _render(self.tokenizer, next_prompt, enable_thinking=True)
                        suffix += self._encode("\n" + rendered)
                observations.append(env.prev_obs)
                next_length = len(tokens) + len(suffix)
                append_context = (
                    next_length <= self.max_context
                    if datawhale
                    else next_length < self.max_context and not done and (full_episode or env.turn < limit)
                )
                if append_context:
                    tokens.extend(suffix)
                    mask.extend([0] * len(suffix))
                    logprobs.extend([0.0] * len(suffix))
                if done:
                    won = info["won"]
                    reason = "env_done" if info["env_done"] else "max_turns"
                    break

                if next_length >= self.max_context:
                    break
                if env.turn % config.macro_rounds == 0:
                    state_tokens = tokens if datawhale or full_episode else tokens + suffix
                    state = _snapshot(
                        start.game,
                        start.seed,
                        env,
                        responses,
                        observations,
                        state_tokens,
                        messages=messages if datawhale else None,
                        actions=actions if datawhale else None,
                    )
                    if full_episode:
                        states.append(state)
                    elif env.turn == limit:
                        state.policy_positions.extend(positions)
                        state.behavior_logprobs.extend(behavior)
                        endpoint = state
                        reason = "macro_boundary"

        if not any(mask) and sampling_params is None:
            raise ValueError(f"No trainable actor tokens for {start.game} after {len(start.responses)} turns")
        sample = Sample(
            tokens=tokens,
            response_length=len(mask),
            response="\n".join(responses[len(start.responses) :]),
            loss_mask=mask,
            rollout_log_probs=logprobs,
            weight_versions=versions,
            reward=float(won),
            status=Sample.Status.COMPLETED
            if reason in {"env_done", "max_turns", "macro_boundary"}
            else Sample.Status.TRUNCATED,
            metadata={
                "tempo_role": "actor",
                "game": start.game,
                "start_turn": len(start.responses),
                "end_turn": len(responses),
                "stop_reason": reason,
                "rollout_turns": len(responses) - len(start.responses),
            },
        )
        return Branch(sample, won, states, endpoint)

    def _critic_prompt(self, state: State) -> list[int]:
        if self.config.actor_protocol == "datawhale":
            if state.messages is None:
                raise ValueError("The Datawhale critic requires the saved actor messages")
            walkthrough = [str(step).strip() for step in _walkthrough(state.game)]
            messages = protocol.critic_messages(state.task, walkthrough, state.messages)
            return protocol.render_chat(self.tokenizer, messages, actor=False)
        solution = "\n".join(_walkthrough(state.game))
        header = (
            f"Task: {state.task}\nRemaining turns: {self.config.max_steps - len(state.responses)}\n"
            f"Private expert walkthrough:\n{solution}\n\nCurrent observation:\n{state.observation}"
        )
        history = "\n\n".join(
            f"Turn {i} environment: {observation}\nActor: {response}"
            for i, (observation, response) in enumerate(zip(state.observations[:-1], state.responses, strict=True), 1)
        )
        suffix = self._encode("\n\nActor history (oldest turns may be omitted):\n" + history)
        prompt = self._encode(_render(self.tokenizer, header + "\n\nActor history:", CRITIC_PROMPT))
        budget = self.max_context - self.config.critic_tokens
        if len(prompt) > budget:
            raise ValueError(f"Critic prompt for {state.game} exceeds context without history")
        if not history:
            return prompt
        long_prompt = self._encode(_render(self.tokenizer, header + "\n\nActor history:\n" + history, CRITIC_PROMPT))
        if len(long_prompt) <= budget:
            return long_prompt
        # Drop oldest history while keeping the full task, walkthrough and current observation.
        keep = max(0, budget - len(prompt) - 16)
        while keep > 0:
            tail = self.tokenizer.decode(suffix[-keep:], skip_special_tokens=True)
            candidate = self._encode(
                _render(self.tokenizer, header + "\n\nRecent actor history:\n" + tail, CRITIC_PROMPT)
            )
            if len(candidate) <= budget:
                return candidate
            keep //= 2
        return prompt

    async def critic(self, state: State, count: int) -> tuple[list[int], list[Generation], list[float | None]]:
        prompt = self._critic_prompt(state)
        if len(prompt) + self.config.critic_tokens > self.max_context:
            self.critic_prompt_too_long += 1
            return prompt, [], []
        completions = await asyncio.gather(*(self._generate(prompt, self.config.critic_tokens) for _ in range(count)))
        values = []
        for item in completions:
            matches = VALUE.findall(item.text)
            value = float(matches[-1]) if matches else math.nan
            values.append(min(1.0, value) if math.isfinite(value) else None)
        return prompt, completions, values

    async def critic_group(self, state: State, target: float) -> list[Sample]:
        prompt, completions, values = await self.critic(state, self.group_size)
        if not completions:
            raise ValueError(f"Critic training prompt for {state.game} exceeds the context budget")
        return [
            Sample(
                tokens=prompt + item.tokens,
                response_length=len(item.tokens),
                response=item.text,
                loss_mask=[1] * len(item.tokens),
                rollout_log_probs=item.logprobs,
                weight_versions=[item.version],
                reward=self._critic_reward(value, target),
                status=Sample.Status.TRUNCATED if item.truncated else Sample.Status.COMPLETED,
                metadata={
                    "tempo_role": "critic",
                    "game": state.game,
                    "start_turn": len(state.responses),
                    "target": target,
                    "value": value,
                },
            )
            for item, value in zip(completions, values, strict=True)
        ]

    def _critic_reward(self, value: float | None, target: float) -> float:
        if self.config.critic_reward == "squared":
            # ALFWorld has a single binary terminal reward, so the remaining reward span is 1.
            return 1.0 - (value - target) ** 2 if value is not None else 0.0
        return -abs(value - target) if value is not None else -1.0

    async def grpo(self) -> list[list[Sample]]:
        starts = await self.fresh(self.group_count)
        branches = await asyncio.gather(
            *(self.actor(start, full_episode=True) for start in starts for _ in range(self.group_size))
        )
        return [
            [branch.sample for branch in branches[offset : offset + self.group_size]]
            for offset in range(0, len(branches), self.group_size)
        ]

    async def warmup(self) -> list[list[Sample]]:
        states: list[tuple[State, float]] = []
        for _ in range(3):
            starts = await self.fresh(self.config.warmup_games)
            trajectories = await asyncio.gather(
                *(self.actor(start, full_episode=True) for start in starts for _ in range(self.group_size))
            )
            for branch in trajectories:
                for state in branch.states:
                    if self.config.actor_protocol == "datawhale" and not self._critic_prompt_fits(state):
                        self.critic_prompt_too_long += 1
                    else:
                        states.append((state, float(branch.won)))
            if len(states) >= self.group_count:
                break
        if len(states) < self.group_count:
            raise RuntimeError(
                f"TEMPO warm-up found {len(states)} eligible states for {self.group_count} critic groups"
            )
        return await asyncio.gather(
            *(self.critic_group(state, target) for state, target in self.rng.sample(states, self.group_count))
        )

    async def prefix_weight(self, state: State) -> tuple[float, float, bool]:
        if not state.responses:
            return 1.0, 0.0, False
        positions = state.policy_positions
        if not positions or len(positions) != len(state.behavior_logprobs):
            raise ValueError("Saved TEMPO state has no aligned behavior log probabilities")
        # SGLang returns None at the first requested position. Request its
        # predecessor so the first sampled actor token has a score as well.
        start, end = positions[0] - 1, positions[-1] + 1
        prefix = state.tokens[:end]
        output = await self.engine.post_generate(
            self.url,
            {
                "input_ids": prefix,
                "return_logprob": True,
                "logprob_start_len": start,
                "sampling_params": {"max_new_tokens": 0, "temperature": 1.0},
            },
        )
        meta = output["meta_info"]
        version = str(meta.get("weight_version", ""))
        if version:
            self.versions.add(version)
        scores = meta["input_token_logprobs"]
        if len(scores) != end - start:
            raise ValueError("SGLang returned the wrong number of prefix log probabilities")
        differences = []
        for index, old in zip(positions, state.behavior_logprobs, strict=True):
            new, token, *_ = scores[index - start]
            if token != prefix[index] or new is None or not math.isfinite(new) or not math.isfinite(old):
                raise ValueError(f"SGLang returned an invalid prefix score at actor token {index}")
            differences.append(new - old)
        log_ratio = math.fsum(differences)
        cap = self.config.prefix_weight_cap
        clipped = cap > 0 and log_ratio > math.log(cap)
        return (cap if clipped else math.exp(log_ratio)), log_ratio, clipped

    async def td_group(self, start: State) -> tuple[list[Sample], list[Sample], list[State]]:
        weight = await self.prefix_weight(start) if self.config.algorithm == "tempo_is" else None
        actors = await asyncio.gather(*(self.actor(start, full_episode=False) for _ in range(self.group_size)))
        endpoints = [branch.endpoint for branch in actors if branch.endpoint is not None]
        estimates = iter(
            await asyncio.gather(*(self.critic(state, self.config.endpoint_samples) for state in endpoints))
        )
        replayable = []
        for branch in actors:
            values = []
            if branch.endpoint is not None:
                _, completions, values = next(estimates)
                if completions:
                    replayable.append(branch.endpoint)
            valid = [value for value in values if value is not None]
            estimate = mean(valid) if valid else 0.0
            branch.sample.reward = float(branch.won) + estimate
            branch.sample.metadata.update(
                segment_reward=float(branch.won),
                endpoint_value=estimate,
                endpoint_parse_failures=len(values) - len(valid),
            )
            if weight is not None:
                branch.sample.metadata.update(
                    prefix_weight=weight[0], prefix_log_ratio=weight[1], prefix_weight_clipped=weight[2]
                )
        actor_group = [branch.sample for branch in actors]
        critic_group = await self.critic_group(start, mean(sample.reward for sample in actor_group))
        return actor_group, critic_group, replayable

    def _critic_prompt_fits(self, state: State) -> bool:
        return len(self._critic_prompt(state)) + self.config.critic_tokens <= self.max_context

    async def td(self, saved: list[State]) -> tuple[list[list[Sample]], list[State]]:
        count = self.group_count // 2
        starts = self.rng.sample(saved, min(count, len(saved)))
        if self.config.actor_protocol == "datawhale":
            eligible = [state for state in starts if self._critic_prompt_fits(state)]
            self.critic_prompt_too_long += len(starts) - len(eligible)
            starts = eligible
        self.replayed = len(starts)
        starts.extend(await self.fresh(count - len(starts)))
        store = deque(saved, maxlen=self.config.capacity)
        groups = []
        for actor, critic, endpoints in await asyncio.gather(*(self.td_group(start) for start in starts)):
            groups.extend((actor, critic))
            store.extend(endpoints)
        return groups, list(store)

    def finish(self, groups: list[list[Sample]]) -> list[Sample]:
        if len(self.versions) > 1:
            raise RuntimeError(f"TEMPO generated with multiple weight versions in one update: {sorted(self.versions)}")
        rows = []
        for group_index, group in enumerate(groups):
            baseline = mean(sample.reward for sample in group)
            for sample in group:
                sample.group_index = group_index
                sample.index = self.index + len(rows)
                # Keep the full group for Relax's reward normalization. Exclude rows
                # with no policy signal from the per-token loss denominator.
                if abs(sample.reward - baseline) <= ADVANTAGE_EPSILON:
                    sample.loss_mask = [0] * sample.response_length
                rows.append(sample)
        return rows


def generate_rollout(
    args: Namespace, rollout_id: int, data_source: Any, data_system_client: Any, evaluation: bool = False
) -> RolloutFnTrainOutput:
    if evaluation:
        raise ValueError("TEMPO has a training rollout only; use a separate evaluation function")
    config = Config.load(args.save)
    tempo = TempoRollout(args, config, rollout_id, data_source)
    phase = "grpo" if config.algorithm == "grpo" else "warmup" if rollout_id < config.warmup_updates else "td"
    states = []
    if phase == "grpo":
        groups = run(tempo.grpo())
    elif phase == "warmup":
        groups = run(tempo.warmup())
    else:
        groups, states = run(tempo.td(_read_states(config, rollout_id)))
    rows = tempo.finish(groups)
    actor = [s for s in rows if s.metadata["tempo_role"] == "actor"]
    critic = [s for s in rows if s.metadata["tempo_role"] == "critic"]
    metrics = {
        "actor_samples": len(actor),
        "critic_samples": len(critic),
        "critic_parse_failures": sum(s.metadata["value"] is None for s in critic),
        "critic_prompt_too_long": tempo.critic_prompt_too_long,
        "endpoint_parse_failures": sum(s.metadata.get("endpoint_parse_failures", 0) for s in actor),
        "replayed_starts": tempo.replayed,
        "saved_states": len(states),
        "weight_versions": sorted(tempo.versions),
    }
    if critic:
        metrics["critic_abs_error"] = mean(
            abs(s.metadata["value"] - s.metadata["target"]) if s.metadata["value"] is not None else 1.0 for s in critic
        )
    if actor:
        metrics.update(
            actor_segment_reward=mean(s.metadata.get("segment_reward", s.reward) for s in actor),
            actor_return=mean(s.reward for s in actor),
            actor_degenerate_groups=sum(
                not any(any(s.loss_mask) for s in group)
                for group in groups
                if group[0].metadata["tempo_role"] == "actor"
            ),
        )
    weighted = [s.metadata for s in actor if "prefix_weight" in s.metadata and s.metadata["start_turn"] > 0]
    if weighted:
        weights = [meta["prefix_weight"] for meta in weighted]
        metrics.update(
            prefix_weight_mean=mean(weights),
            prefix_weight_max=max(weights),
            prefix_log_ratio_mean=mean(meta["prefix_log_ratio"] for meta in weighted),
            prefix_weight_clip_rate=mean(meta["prefix_weight_clipped"] for meta in weighted),
        )
    save_debug_rollout_data(args, rows, rollout_id, evaluation=False, tokenizer=tempo.tokenizer)
    if not args.debug_rollout_only:
        run(put_rollout_batch(args, data_system_client, f"train_{rollout_id}", rows))
    if phase == "td":
        _write_states(config, rollout_id, states)
    logger.info("TEMPO update=%d phase=%s metrics=%s", rollout_id, phase, metrics)
    if not args.debug_rollout_only and phase != "grpo":
        step = compute_rollout_step(args, rollout_id)
        tracking_utils.log_direct(
            args, step, {f"tempo/{name}": value for name, value in metrics.items() if isinstance(value, (int, float))}
        )
        tracking_utils.flush_metrics(args, step)
    return RolloutFnTrainOutput(groups, metrics, partition_complete=True)


def apply_prefix_importance_weights(args: Namespace, samples: list[Sample]) -> list[float]:
    centered = normalize_group_mean_std(args, samples, [sample.reward for sample in samples])
    return [
        advantage * sample.metadata.get("prefix_weight", 1.0)
        for sample, advantage in zip(samples, centered, strict=True)
    ]


async def generate_eval_episode(
    args: Namespace, sample: Sample, sampling_params: dict[str, Any], evaluation: bool = False
) -> Sample:
    if not evaluation:
        raise ValueError("TEMPO episode generator is reserved for held-out evaluation")
    config = Config.load(args.save)
    tempo = TempoRollout(args, config, 0, None)
    tempo.max_context = args.eval_max_context_len or tempo.max_context
    game = str(config.data / sample.metadata["game_file"])
    start = tempo._initial_state(game, args.rollout_seed)
    branch = await tempo.actor(start, full_episode=True, sampling_params=sampling_params)
    episode = branch.sample
    episode.index = sample.index
    episode.group_index = sample.group_index
    episode.prompt = sample.prompt
    episode.metadata = {**sample.metadata, **episode.metadata, "won": branch.won}
    return episode


generate_eval_episode.manages_inference_permit = True
