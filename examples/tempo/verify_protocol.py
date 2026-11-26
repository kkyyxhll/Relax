"""Compare the TEMPO protocol with a local Datawhale checkout on CPU."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
import tempfile
from difflib import unified_diff
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from transformers import AutoTokenizer

from examples.tempo import protocol
from examples.tempo.rollout import Config, TempoRollout, _read_states, _write_states


def load_reference(directory: Path):
    """Load the reference formatter and TextWorld driver on CPU."""
    with (
        patch.object(sys, "path", [str(directory), *sys.path]),
        patch.dict(sys.modules, {"pytrio": ModuleType("pytrio")}),
    ):
        return tuple(importlib.import_module(name) for name in ("protocol", "critic", "data", "environment"))


class ScriptedSampler:
    """Serve fixed completions and check the SGLang request IDs."""

    sampling_params = {"temperature": 1.0, "top_p": 1.0}

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.actor_requests: list[tuple[list[int], list[int]]] = []
        self.critic_request: list[int] | None = None

    async def post_generate(self, _url, payload):
        assert payload["return_logprob"]
        assert payload["sampling_params"]["stop"] == [self.tokenizer.eos_token]
        assert payload["sampling_params"]["skip_special_tokens"] is False
        if self.critic_request is not None:
            expected = self.critic_request
            self.critic_request = None
            completion = self.tokenizer.encode("<value>0.75</value>", add_special_tokens=False)
        else:
            expected, completion = self.actor_requests.pop(0)
        assert payload["input_ids"] == expected
        return {
            "text": self.tokenizer.decode(completion, skip_special_tokens=False),
            "meta_info": {
                "output_token_logprobs": [(-0.25, token, None) for token in completion],
                "weight_version": "1",
                "finish_reason": {"type": "stop"},
            },
        }


async def verify(tokenizer, game: Path, reference) -> None:
    ref_protocol, ref_critic, ref_data, ref_environment = reference
    seed, macro = 42, 10
    walkthrough = ref_data.load_walkthrough(game)
    # Use twenty complete action/observation pairs so the real S10 and S20
    # boundaries are exercised before the shortest expert solution begins.
    commands = [protocol.INVALID_ACTION] + ["look"] * (2 * macro - 1) + list(walkthrough)
    sampler = ScriptedSampler(tokenizer)
    boundaries = {}
    example = ref_data.GameExample("fixture", "train", game, "")
    with ref_environment.ALFWorldGroup(example, 1, 40, seed=seed, asynchronous=False) as env:
        (initial,) = env.reset()
        messages = ref_protocol.initial_messages(
            task=initial.task,
            observation=initial.observation,
            admissible_actions=initial.admissible_actions,
            include_admissible_actions=True,
        )
        prefix = ref_protocol.build_prompt(tokenizer, messages)
        boundaries[0] = (messages, prefix)
        for step, command in enumerate(commands, 1):
            if command == protocol.INVALID_ACTION:
                text = "No tool call."
            elif step % 2:
                call = json.dumps({"name": "alfworld_step", "arguments": {"action": command}})
                text = f"<tool_call>{call}</tool_call>"
            else:
                text = (
                    "<tool_call>\n<function=alfworld_step>\n"
                    f"<parameter=action>{command}</parameter>\n</function>\n</tool_call>"
                )
            assert ref_protocol.parse_assistant(text).action == (None if step == 1 else command)
            # Exercise both sampled EOS and EOS supplied by the chat template.
            completion = tokenizer.encode(text, add_special_tokens=False)
            if step % 2:
                completion.append(tokenizer.eos_token_id)
            sampler.actor_requests.append((prefix, completion))

            (outcome,) = env.step([command])
            result = ref_protocol.tool_message(
                f"tempo-{step}",
                ref_protocol.environment_tool_content(
                    step=step,
                    observation=outcome.observation,
                    admissible_actions=outcome.admissible_actions,
                    valid_format=step != 1,
                    admissible=outcome.admissible,
                    done=outcome.done,
                    won=outcome.won,
                    include_admissible_actions=True,
                ),
            )
            prefix = ref_protocol.build_next_prompt(tokenizer, messages, prefix, completion, result)
            messages = [*messages, {"role": "assistant", "content": text}, result]
            boundaries[step] = (messages, prefix)
            if outcome.done:
                assert outcome.won and step > 2 * macro, "Choose a training game with an executable walkthrough"
                break
        else:
            raise ValueError("Choose a training game whose expert walkthrough can finish")

    args = argparse.Namespace(
        sglang_router_ip="127.0.0.1",
        sglang_router_port=1,
        rollout_max_context_len=32768,
        rollout_max_response_len=512,
        n_samples_per_prompt=2,
        rollout_batch_size=2,
        rollout_seed=seed,
        global_batch_size=4,
    )
    with tempfile.TemporaryDirectory() as directory:
        config = Config(game.parent, Path(directory), 0, 1, macro, 40, 8, 1, 512, actor_protocol="datawhale")
        with patch("examples.tempo.rollout.GenerateState", return_value=sampler):
            sampler.tokenizer = tokenizer
            rollout = TempoRollout(args, config, 0, None)
        state = rollout._initial_state(str(game), seed)
        for index, boundary in enumerate((0, macro, 2 * macro)):
            expected_messages, expected_prefix = boundaries[boundary]
            message_diff = "\n".join(
                unified_diff(
                    json.dumps(expected_messages, indent=2).splitlines(),
                    json.dumps(state.messages, indent=2).splitlines(),
                    fromfile="Datawhale",
                    tofile="Relax",
                    lineterm="",
                )
            )
            assert state.messages == expected_messages, f"S{boundary} messages differ\n{message_diff}"
            assert state.actions == commands[:boundary]
            assert state.tokens == expected_prefix, f"S{boundary} actor input IDs differ"
            expected_critic = ref_critic.critic_messages(
                task=state.task,
                walkthrough=walkthrough,
                history=ref_critic.condensed_history(expected_messages),
            )
            assert protocol.critic_messages(state.task, walkthrough, state.messages) == expected_critic
            critic_ids = rollout._critic_prompt(state)
            assert critic_ids == ref_critic.render_critic_prompt(tokenizer, expected_critic)
            assert critic_ids.count(tokenizer.eos_token_id) == 2
            assert tokenizer.decode(state.tokens[-16:]).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
            sampler.critic_request = ref_critic.critic_prompt_for_state(
                tokenizer,
                expected_messages,
                task=state.task,
                walkthrough=walkthrough,
            )
            actual_ids, _, values = await rollout.critic(state, 1)
            assert actual_ids == critic_ids and values == [0.75]
            print(f"S{boundary}: {len(state.tokens)} actor IDs, {len(critic_ids)} critic IDs matched", flush=True)
            if boundary == 2 * macro:
                break
            expected_policy_positions = list(state.policy_positions)
            for expected, completion in sampler.actor_requests[:macro]:
                expected_policy_positions.extend(range(len(expected), len(expected) + len(completion)))
            branch = await rollout.actor(state, full_episode=False)
            assert branch.endpoint is not None and branch.endpoint.policy_positions == expected_policy_positions
            assert branch.endpoint.behavior_logprobs == [-0.25] * len(expected_policy_positions)
            assert branch.sample.tokens == branch.endpoint.tokens
            active = [len(state.tokens) + i for i, keep in enumerate(branch.sample.loss_mask) if keep]
            assert active == expected_policy_positions[len(state.policy_positions) :]
            _write_states(config, index, [branch.endpoint])
            (state,) = _read_states(config, index + 1)
        final_step = max(boundaries)
        final = await rollout.actor(state, full_episode=False)
        assert final.won and final.endpoint is None and final.sample.tokens == boundaries[final_step][1]
        assert not sampler.actor_requests
        rollout.max_context = len(critic_ids) + config.critic_tokens - 1
        assert await rollout.critic(state, 1) == (critic_ids, [], [])
        assert rollout.critic_prompt_too_long == 1
    print("Datawhale parity verified on CPU at S0, S10 and S20 for messages and exact actor/critic input IDs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--game-file", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    asyncio.run(verify(tokenizer, args.game_file.resolve(), load_reference(args.reference_dir.resolve())))


if __name__ == "__main__":
    main()
