"""Every setting of QMimic. The fields of ``Config`` are command-line flags of train.py (``--name value``); their
defaults are the published recipe. The constants above them complete the recipe and are not flags."""

from __future__ import annotations

import argparse
import dataclasses

# Learner
N_STEP = 3  # length of the n-step returns
POLICY_DELAY = 2  # critic updates per actor update
MAX_GRAD_NORM = 1.0
WEIGHT_DECAY = 1e-3  # actor and critic
ADAM_BETAS = (0.9, 0.95)
MUON_MOMENTUM = 0.95
ALPHA_INIT = 0.01  # entropy temperature of every group at the start
ALPHA_WEIGHT_DECAY = 0.01
LR_DECAY_ITERATIONS = 50_000  # length of the learning rates' cosine, whatever the length of the training

# Distributional critic: two Q-networks, categorical values on [-V_MAX, V_MAX]
NUM_Q = 2
NUM_ATOMS = 101
V_MAX = 5.0

# Policy: tanh of a Gaussian, whose noise is held for n steps with probability proportional to n^-NOISE_HOLD_EXPONENT
LOG_STD_MIN, LOG_STD_MAX = -5.0, 0.0
NOISE_HOLD_EXPONENT = 2.0
NOISE_HOLD_MAX = 16

LOG_EVERY = 50  # iterations between log lines; checkpoints and self-tests fall on multiples of it


def flag(default, text: str):
    return dataclasses.field(default=default, metadata={"help": text})


@dataclasses.dataclass(frozen=True)
class Config:
    # Run
    log_dir: str = flag("runs/qmimic", "directory of the run: log, settings and checkpoints")
    data_dir: str = flag("data/bones_seed", "directory of the motions (tools/prepare_data.py)")
    seed: int = flag(0, "random seed")
    iterations: int = flag(
        50_000, "training iterations; the learning rates do not depend on it, so a shorter training is the beginning of a "
        "longer one"
    )  # fmt: skip
    max_minutes: float = flag(0.0, "stop after this many minutes from the start of the program (0: train all iterations)")
    save_every: int = flag(2_500, "iterations between checkpoints")
    test_every: int = flag(
        2_500, "iterations between self-tests, from which the sampler learns where the policy is weak"
    )
    measure_every: int = flag(
        0, "iterations between further self-tests that are only for the record: the training does not learn of their "
        "results, and its clock stops meanwhile (0: none)"
    )  # fmt: skip

    # Task
    num_envs: int = flag(32_768, "parallel environments")
    action_bound: float = flag(
        6.0, "bound of the policy's offsets from the reference pose; 4 is tau_max / k_p of every joint, the offset at which "
        "a joint at its reference angle gets its maximum torque"
    )  # fmt: skip
    train_limit: float = flag(
        0.8, "training episodes already end at this share of the limits on height and tilt, and the sampler counts errors "
        "above it in a self-test as falls"
    )  # fmt: skip
    fall_price: float = flag(3.0, "subtracted from the training reward for a fall; a step earns about 0.1 at most")
    leg_cost: float = flag(0.5, "price of legs that touch, as a share of the largest reward of a step (envs/legs.py)")
    floor_friction: float = flag(
        0.3, "friction of the floor in training. The larger one of a contact counts, so with 0.3 the robot's random "
        "friction of 0.3 to 1.2 acts in its whole range"
    )  # fmt: skip
    practice_starts: float = flag(
        0.1, "extra starts per iteration of a motion in which a robot has just fallen (envs/sampler.py)"
    )
    practice_time: float = flag(250.0, "iterations after which these have halved")

    # Replay
    buffer_size: int = flag(33_554_432, "capacity in transitions, over all environments")
    recent_fraction: float = flag(0.25, "share of the samples that start in the latest --recent_window steps")
    recent_window: int = flag(64, "steps that count as recent")
    replay_threads: int = flag(16, "CPU threads that read batches from host memory")

    # Learner
    batch_size: int = flag(8_192, "transitions per gradient update")
    updates_per_iteration: int = flag(8, "critic updates per iteration (one iteration is one step of all environments)")
    warmup_steps: int = flag(100, "steps of all environments before the first update")
    critic_ahead: tuple[int, ...] = flag(
        (25, 50, 100, 200), "the critic, and only it, also sees the reference so many frames ahead (50 frames are 1 s)"
    )
    critic_width: int = flag(3_072, "units of the critic's first hidden layer; every further one has half as many")
    actor_width: int = flag(2_048, "units of the actor's first hidden layer; every further one has half as many")
    hidden_layers: int = flag(4, "hidden layers of actor and critic")
    muon_lr: float = flag(0.02, "Muon learning rate of the actor's and the critic's hidden weight matrices")
    actor_lr: float = flag(3e-4, "AdamW learning rate of the actor's other parameters")
    critic_lr: float = flag(3e-4, "AdamW learning rate of the critic's other parameters")
    alpha_lr: float = flag(3e-4, "AdamW learning rate of the entropy temperatures (not decayed)")
    final_lr_factor: float = flag(
        0.1, "the actor's and critic's learning rates fall to this factor along a cosine over 50,000 iterations and stay there"
    )
    tau: float = flag(0.05, "step size of the target critic towards the critic")
    policy_window: float = flag(
        0.077,
        "the averaged policy, which is the one saved and deployed, covers about this last share of the training so far",
    )
    noise_scale: float = flag(
        1.0, "scales the exploration noise: the target entropies refer to actions in this unit (that of --action_bound)"
    )

    # Policy groups: every pair of a target entropy and a discount is one group, ordered by entropy first
    target_entropy_ratios: tuple[float, ...] = flag(
        (-0.25, 0.0, 1.0), "target entropies, in units of -(number of joints)"
    )
    gammas: tuple[float, ...] = flag((0.97, 0.99, 0.995), "discount factors")
    deploy_group: int = flag(7, "index of the group that is saved and deployed (7: entropy ratio 1, discount 0.99)")

    def __post_init__(self):
        for name in ("iterations", "save_every", "test_every", "measure_every"):
            if getattr(self, name) % LOG_EVERY or (getattr(self, name) <= 0 and name != "measure_every"):
                raise ValueError(f"--{name} must be a positive multiple of {LOG_EVERY}")
        if self.buffer_size % self.num_envs:
            raise ValueError("--buffer_size must be a multiple of --num_envs")
        if self.batch_size * self.updates_per_iteration % self.num_envs:
            raise ValueError("--batch_size x --updates_per_iteration must be a multiple of --num_envs")
        if self.updates_per_iteration % POLICY_DELAY:
            raise ValueError(f"--updates_per_iteration must be a multiple of {POLICY_DELAY}")
        if not 0 <= self.deploy_group < len(self.groups):
            raise ValueError(f"--deploy_group {self.deploy_group}: there are only {len(self.groups)} policy groups")

    @property
    def groups(self) -> list[tuple[float, float]]:
        """(target-entropy ratio, discount) of every policy group."""
        return [(ratio, gamma) for ratio in self.target_entropy_ratios for gamma in self.gammas]


def parse_config(argv=None) -> Config:
    parser = argparse.ArgumentParser(
        description="Train QMimic.", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    for field in dataclasses.fields(Config):
        several = isinstance(field.default, tuple)
        options = {"type": type(field.default[0]), "nargs": "+"} if several else {"type": type(field.default)}
        parser.add_argument(f"--{field.name}", default=field.default, help=field.metadata["help"], **options)
    args = vars(parser.parse_args(argv))
    try:
        return Config(**{name: tuple(value) if isinstance(value, list) else value for name, value in args.items()})
    except ValueError as error:
        parser.error(str(error))
