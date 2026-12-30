"""Motion tracking as an environment for off-policy RL.

- Action: an offset from the reference's joint angles in the next frame, bounded per joint. A PD controller tracks the
  reference plus this offset.
- Actor observation: the last 10 noisy proprioceptive frames and the goal, i.e. the next 10 frames of the reference.
- Critic observation: the noise-free state, the tracking errors, what is randomized, the goal and the previous action. Its
  goal also contains the reference 0.5, 1, 2 and 4 s ahead (``critic_ahead``) and the time that is left in the motion.
- An episode ends with a fall, i.e. when the root's height or tilt is too far from the reference, at the last frame of the
  motion, or after 30 s. Only the fall is a termination, after which the critic expects nothing more.

Rewards, observations and termination are XMimic's (xmimic/mdp.py). Two terms are added to the training's reward: a price for
falling and MimicNow's cost for legs that come too close (legs.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from .legs import Legs
from .motions import LONGEST_PIECE, SHORTEST_EPISODE, load_motions
from .sampler import Sampler
from .simulator import Simulator
from .xmimic.kin import Kinematics
from .xmimic.mdp import MAX_STEP_REWARD, MDP, obs_dim

ROBOT = Path(__file__).resolve().parents[3] / "assets" / "g1" / "meta.json"
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
HISTORY_FRAMES = 10
GOAL_FRAMES = 10
CONTACT_REWARD_WEIGHT = 0.25  # of the foot contacts in the training's reward; the score leaves them out
TIME_LEFT_SCALE = 100  # frames; the critic sees exp(-time left / this)


class Box(NamedTuple):
    """Bounds of the action space, one entry per joint."""

    low: np.ndarray
    high: np.ndarray


class Observation(NamedTuple):
    """An observation without its goal, which follows from the reference frame. The replay stores it in this form."""

    history: jax.Array  # [N, HISTORY_FRAMES * frame_dim] proprioceptive frames, oldest first
    critic: jax.Array  # [N, *] critic features, then the previous action
    frame: jax.Array  # [N] current frame of the reference


class Transition(NamedTuple):
    reward: jax.Array
    done: jax.Array  # the episode ended, for any reason
    fell: jax.Array  # it ended with a fall
    led_to: Observation  # the next observation; after an episode that ended without a fall, that before the reset
    episode_length: jax.Array
    episode_return: jax.Array  # the score so far, as a share of the maximum


class TrackingEnv:
    """The training's robots, or with ``evaluation`` those of the self-tests, which share the motions of ``share``. In an
    evaluation nothing is random, and the limits for a fall are the benchmark's."""

    def __init__(self, cfg, num_envs: int, evaluation: bool = False, share: TrackingEnv | None = None):
        self.cfg, self.num_envs, self.evaluation = cfg, num_envs, evaluation
        self.meta = meta = json.loads(ROBOT.read_text())
        self.num_joints = len(meta["joint_names"])
        self.history_shape = HISTORY_FRAMES, obs_dim(self.num_joints)
        kinematics, feet = Kinematics(meta), [meta["tracked_bodies"].index(name) for name in FEET]
        self.mdp = MDP(kinematics, meta["default_joint_pos"], feet, 4 + self.num_joints)
        self.sim = Simulator(num_envs, meta, self.mdp, evaluation, cfg.floor_friction)
        self.motions, self.pieces = (
            (share.motions, share.pieces) if share else load_motions(cfg.data_dir, kinematics, feet)
        )
        self.limit = 1.0 if evaluation else cfg.train_limit
        self.legs = Legs(self.sim.robot, kinematics, meta["kin_body_names"])
        self.sampler = Sampler(self.pieces, self.motions.clip_start, cfg.practice_starts, cfg.practice_time)

        # For a joint at its reference angle, an offset of 4 asks for the maximum torque.
        bound = np.full(self.num_joints, cfg.action_bound, np.float32)
        self.action_space = Box(-bound, bound)
        goal_frame = 15 + 2 * self.num_joints  # Motions.goal
        self.actor_input_dim = int(np.prod(self.history_shape)) + GOAL_FRAMES * goal_frame
        critic_goal = (GOAL_FRAMES + len(cfg.critic_ahead)) * goal_frame + 1
        self.critic_input_dim = 13 + 2 * self.num_joints + self.mdp.critic_extra + critic_goal + self.num_joints

    # ---------------------------------------------------------------- observations
    def goal(self, motions, frame):
        return motions.goal(frame, np.arange(1, GOAL_FRAMES + 1))

    def critic_goal(self, motions, frame, goal):
        """The actor's ``goal``, the reference further ahead, and the time left."""
        ahead = motions.goal(frame, np.asarray(self.cfg.critic_ahead, np.int32)).astype(goal.dtype)
        time_left = jnp.exp(-(motions.last_frame(frame) - frame)[..., None] / TIME_LEFT_SCALE).astype(goal.dtype)
        return jnp.concatenate((goal, ahead, time_left), -1)

    def actor_input(self, obs: Observation, goal):
        return jnp.concatenate((obs.history, goal), -1)

    def critic_input(self, obs: Observation, goal):
        features, previous_action = obs.critic[:, : -self.num_joints], obs.critic[:, -self.num_joints :]
        return jnp.concatenate((features, goal, previous_action), -1)

    def observation(self, motions, sim, history) -> Observation:
        context = self.sim.scaled_context(sim)
        features = self.mdp.critic_features(motions, self.sim.robot_state(sim), sim.frame, context)
        return Observation(history.reshape(self.num_envs, -1), jnp.concatenate((features, sim.target), -1), sim.frame)

    def next_history(self, history, newest, first):
        """The last HISTORY_FRAMES proprioceptive frames; the ``first`` one of an episode is repeated."""
        repeated = jnp.broadcast_to(newest[:, None], history.shape)
        return jnp.where(first[:, None, None], repeated, jnp.concatenate((history[:, 1:], newest[:, None]), 1))

    # ---------------------------------------------------------------- reset and step
    def init(self, key) -> tuple[dict, dict, Observation]:
        """(world, state, observation). The world, i.e. the robots' properties and the motions, stays fixed. The first
        episodes start anywhere in the motions."""
        k_start, k_init, k_obs = jax.random.split(key, 3)
        n, motions = self.num_envs, self.motions
        frames = jax.random.randint(k_start, (n,), 0, len(motions.qpos))
        frames = jnp.minimum(frames, motions.last_frame(frames) - SHORTEST_EPISODE)
        robots, sim = self.sim.init(k_init, motions, frames)
        newest = self.sim.proprioception(motions, sim, k_obs)
        history = self.next_history(jnp.zeros((n, *self.history_shape)), newest, jnp.ones(n, bool))
        world = {"robots": robots, "motions": motions}
        state = {"sim": sim, "history": history, "sampler": self.sampler.init(), "return": jnp.zeros(n)}
        return world, state, self.observation(motions, sim, history)

    def act(self, world, sim, offset):
        """One control step (20 ms). Returns (simulator state, its share of the score, largest error as a share of the
        limit, whether the robot fell)."""
        motions, before = world["motions"], sim.target
        next_frame = jnp.minimum(sim.frame + 1, motions.last_frame(sim.frame))
        reference = (motions.q[next_frame] - self.sim.default_pose) / self.sim.action_scale
        sim, diverged = self.sim.step(world["robots"], sim, reference + offset)
        robot = self.sim.robot_state(sim)
        score = self.mdp.reward(motions, robot, sim.frame, sim.target, before)
        error = self.mdp.error(motions, robot, sim.frame)
        return sim, score, error, (error > self.limit) | diverged

    def step(self, world, state, obs: Observation, action, key) -> tuple[dict, Observation, Transition]:
        """One control step of all environments, whose current observation is ``obs``; ended episodes are reset."""
        motions, cfg, before = world["motions"], self.cfg, state["sim"].target
        k_noise, k_start, k_reset, k_first = jax.random.split(key, 4)
        sim, score, _, fell = self.act(world, state["sim"], action)
        robot = self.sim.robot_state(sim)
        reward = self.mdp.reward(motions, robot, sim.frame, sim.target, before, CONTACT_REWARD_WEIGHT)
        reward -= cfg.leg_cost * MAX_STEP_REWARD * self.legs.cost(robot[4], motions.q[sim.frame])
        reward -= cfg.fall_price * fell
        at_end = sim.frame >= motions.last_frame(sim.frame)
        done = fell | at_end | (sim.steps >= LONGEST_PIECE)
        newest = self.sim.proprioception(motions, sim, k_noise)
        history = self.next_history(state["history"], newest, jnp.zeros_like(done))
        after = self.observation(motions, sim, history)
        # No transition starts in the last frame of a motion, so the critic never learns its value. The return therefore
        # continues with the value of the state one step earlier.
        led_to = select(at_end & ~fell, obs, after)
        length, total = sim.steps.astype(jnp.float32), state["return"] + score

        sampler = self.sampler.after_falls(state["sampler"], sim.frame, fell)
        frames, sampler = self.sampler.starts(motions, sampler, done, k_start)
        sim = self.sim.reset(motions, sim, done, frames, k_reset)
        first = self.sim.proprioception(motions, sim, k_first)
        history = jnp.where(done[:, None, None], first[:, None], history)
        obs = select(done, self.observation(motions, sim, history), after)
        transition = Transition(
            reward, done, fell, select(done & ~fell, led_to, obs), length, total / (length * MAX_STEP_REWARD)
        )
        state = {"sim": sim, "history": history, "sampler": sampler, "return": jnp.where(done, 0.0, total)}
        return state, obs, transition


def select(mask, a: Observation, b: Observation) -> Observation:
    """a where mask [N], else b."""
    return Observation(*(jnp.where(mask.reshape((-1,) + (1,) * (x.ndim - 1)), x, y) for x, y in zip(a, b)))
