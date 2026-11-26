# ALFWorld TEMPO on Relax

This recipe fine-tunes all Qwen3.5-4B model parameters in Relax. It reuses the [Relax ALFWorld recipe](../on_policy_distillation/agentic_opd/alfworld/README.md) for the environment and held-out benchmark. New runs use Datawhale's `alfworld_step` tool protocol for the actor and its two-message prompt for the generative critic. Both roles share the same SGLang weights. [Datawhale TEMPO reproduction](https://github.com/datawhalechina/agentic-rl-lab/tree/22ebde3d5299736cbeb0cdf2dc3b9d6677bcd6ae/experiments/tempo)

Each warm-up update collects complete episodes and trains the critic against their binary outcomes at intermediate boundaries. Relax expects a fixed-size batch, so warm-up chooses eight critic groups from the collected states with the default settings. During TD, each start yields one actor group and one critic group. A branch gets the observed terminal reward or a bootstrapped value at the next boundary. The critic for the start is trained against the mean of branch returns. Relax centers rewards within each group and updates both roles in one optimizer step. Historical prefix importance weighting is outside the scope of the reference reproduction.

The rollout stores the executed actions, dialogue messages, and exact next actor input IDs at each boundary. After executing a tool call, it appends any missing assistant closing tokens, the tool result, and the next assistant generation header from the Qwen chat template. The next request starts from those saved IDs. Environment replay checks the saved observations and admissible actions. Only sampled tokens in the current segment or critic response carry loss. Samples with zero advantage stay in their reward group with a zero loss mask.

The critic independently renders a `system` and `user` pair. The user message includes the task, private walkthrough, and a compact rendering of the actor and tool messages. Dialogue text is decoded without framing tokens. Oversized critic prompts are counted under `tempo/critic_prompt_too_long`.

## Prepare the environment

Use a Relax training environment with Megatron Bridge and SGLang. Make ALFWorld and its TextWorld planner available in that Python environment or on its `PYTHONPATH`. The recipe uses Relax’s existing `prepare_data.py` to select up to 2,048 training games and the full `eval_out_of_distribution` set. Set `ALFWORLD_TRAIN_DATA` and `ALFWORLD_EVAL_DATA` to reuse the original recipe’s `train.parquet` and `test.parquet`.

```bash
python -m pip install 'alfworld==0.4.2' 'gymnasium==0.29.1' 'textworld[pddl]==1.7.0'
export MODEL_CHECKPOINT=/path/to/Qwen3.5-4B
export ALFWORLD_DATA=/path/to/alfworld
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
  --local-dir "$MODEL_CHECKPOINT"
alfworld-download --data-dir "$ALFWORLD_DATA"
```

## Run colocated training

Use a dedicated Ray head on the training host with two visible GPUs and sufficient CPUs for the Relax services. Set `TEMPO_GPU_COUNT=4` for a four-GPU colocated run with tensor parallelism of two. Relax starts its Serve proxy on port 8000. Set `RAY_ADDRESS` to that head's GCS address, `MASTER_ADDR` to its reachable IP, and include Megatron-LM in `PYTHONPATH` if the image does so through a source checkout.

```bash
export MASTER_ADDR=YOUR_RAY_HEAD_IP
export RAY_ADDRESS="$MASTER_ADDR:6379"
export TEMPO_RUN_DIR=/path/to/runs/tempo-smoke
bash examples/tempo/run.sh
```

The defaults run 4 warm-up and 4 TD updates with 4 fresh warm-up games, 4 branches per start, 4 critic samples, and 1 endpoint sample. The macro-step is 10 turns and the state store holds up to 256 snapshots. The launcher keeps the 40-turn episode limit and the 2,048-token actor generation cap. `TEMPO_MAX_STEPS`, `TEMPO_ACTOR_TOKENS`, and `TEMPO_CONTEXT_LENGTH` can select the reference budgets of 50 turns, 512 generated tokens per turn, and 12,000 context tokens. Set `TEMPO_TD_UPDATES=40 TEMPO_ENDPOINT_SAMPLES=2` for the longer comparison, using a new run directory. `TEMPO_STATES_PER_BATCH` controls TD starts and `TEMPO_GROUP_SIZE` controls both group sizes.

Relax evaluates `alfworld_unseen` before training and every 4 updates by default (`TEMPO_EVAL_INTERVAL`). Each held-out game starts from a reset environment and has one complete actor episode sampled at temperature 0.4 and top-p 1.0. `eval/alfworld_unseen` reports binary episode success averaged across the held-out games. The 4-update cadence includes the end of warm-up and the end of TD in the default smoke run.

The recipe reports to ClearML through Relax MetricsService. The project is `tempo-alfworld-exp` and the task name is the last directory component of `TEMPO_RUN_DIR`.

Use a fresh `TEMPO_RUN_DIR` when selecting a different protocol. New directories default to `TEMPO_ACTOR_PROTOCOL=datawhale`. Existing runs without a protocol field resolve to `relax` and can continue using their original `<action>` snapshots.

## Verify the protocol on CPU

Use a local checkout of Datawhale at the linked revision and a training game with an executable walkthrough. This check uses the real Qwen tokenizer and TextWorld with scripted model outputs. It compares actor and critic messages and exact input IDs at `S0`, `S10`, and `S20`. It also verifies JSON snapshot recovery, sampled token loss masks, and both forms of EOS handling.

```bash
CUDA_VISIBLE_DEVICES="" python -m examples.tempo.verify_protocol \
  --tokenizer "$MODEL_CHECKPOINT" \
  --game-file /path/to/train/game.tw-pddl \
  --reference-dir /path/to/agentic-rl-lab/experiments/tempo
```

## Compare GRPO, TEMPO and TEMPO with prefix importance sampling

Set `TEMPO_ALGORITHM` to `grpo`, `tempo` (the default), or `tempo_is`. Start each run from the same HF weights in a separate run directory. Use `TEMPO_TD_UPDATES=40 TEMPO_ENDPOINT_SAMPLES=2` for the 44-update comparison. GRPO uses all 44 updates for full-episode actor training, while each TEMPO variant uses the first 4 for critic warm-up. Compare `eval/alfworld_unseen` at the same update counts and report elapsed time separately.

- `grpo` groups full ALFWorld episodes by their initial task and uses the environment's binary terminal reward with standard GRPO normalization.
- `tempo` runs macro-step actor and critic groups with group-mean subtraction. The critic reward is `1 - (value - target)^2`, with a return span of one for the undiscounted binary ALFWorld reward. Warm-up targets are observed full-episode outcomes. TD targets are the mean branch return, with a critic estimate at each continuing endpoint.
- `tempo_is` saves actor token positions and their behavior log probabilities at each TD boundary. The current rollout weights rescore that prefix with SGLang. The exponentiated sum of log-probability differences scales the centered actor advantages for the whole branching group. Environment and template tokens have no probability factor. Fresh starts have weight one and critic advantages use the same update as `tempo`. `TEMPO_PREFIX_WEIGHT_CAP` defaults to 5 and `0` disables the upper cap. This weight corrects the historical actor policy probabilities at a sampled start. The state-pool sampling distribution is outside this correction.

Look for `TEMPO update=` in the driver log. Warm-up has zero actor samples. The first TD update writes snapshots, and later TD updates report `replayed_starts`. Per-rollout sample dumps contain role, target or endpoint value, exact token IDs, masks and rollout log probabilities. Snapshots and GRPO checkpoints live in `TEMPO_RUN_DIR/states` and `TEMPO_RUN_DIR/checkpoints`.
