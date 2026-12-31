# QMimic

[**Project page**](https://thomasbi.me/qmimic/) · [**arXiv**](https://arxiv.org/abs/2612.49114) · [**Video**](https://thomasbi.me/qmimic/#video)

![Seven simulated humanoid robots in a row, each doing a different motion: kicks, a backflip, dances](docs/robots.webp)

*One policy. Every robot tracks a different motion.*

QMimic trains one policy that makes a simulated Unitree G1 track the 129,514 motions of
[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed), 263 hours in total, with model-free off-policy reinforcement
learning. It uses the simulator only as a source of transitions: there is no world model, no gradient passes through the
simulator, and there is no teacher. The learner is [HE-FastSAC](https://thomasbi.me/hefastsac/), scaled up to 32,768
parallel environments, a replay buffer of 32M transitions and wider networks. Everything runs in JAX on a single GPU.

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/curves_dark.svg">
  <img src="docs/curves_light.svg" alt="Failed motions and normalized return of ten trainings over the minutes. The failed motions fall from about 60 after 5 minutes to 0 within 10 minutes; the return rises to 0.966.">
</picture>

*Self-tests of ten trainings with different seeds (thin) and their median, over the minutes on one RTX 5090 from the start of the
program.*

In the table, an independent evaluation scores the same ten trainings: each policy plays every motion once, from its first
frame to its end. The simulator (MuJoCo Warp), the reward and the termination are those of
[NablaPO](https://github.com/sailab-ai/NablaPO)'s evaluation of BONES-SEED. A motion fails when the height of the robot's root
is more than 25 cm off the reference, or the vertical component of its upright axis more than 0.8. The return is normalized by
its maximum.

| Iterations | Minutes on one RTX 5090 | Seeds without a failed motion | Most failed motions of a seed | Return |
|---|---|---|---|---|
| 7,500 | 12.6 | 10 of 10 | 0 | 0.953 |
| 10,000 | 16.5 | 8 of 10 | 1 | 0.956 |
| 25,000 | 39.8 | 10 of 10 | 0 | 0.961 |
| 50,000 | 78.5 | 9 of 10 | 2 | 0.964 |

- The minutes count from the start of the program: 1.3 minutes for loading the motions and for compilation with a filled
  cache, then the training with its own self-tests. They do not contain this evaluation. The first start after the
  installation takes up to three minutes longer. The training's log counts from the first iteration, so add 1.3 minutes to
  compare it with the table.
- In self-tests every 500 iterations (`--measure_every 500`), every training passes its first one without a failed motion within
  10 minutes from the start of the program (after 8.0 to 9.8 minutes).
- Later, single motions can fail again for a while. From 7,500 iterations on, no seed failed more than two motions in any of
  these evaluations.

## Install

You need

- Linux (x86-64) with git and Python 3.12,
- an NVIDIA GPU with 32 GB of memory and a driver that supports CUDA 12,
- `nvcc` from a CUDA 12 toolkit (12.8 or newer for an RTX 50 or RTX PRO 6000 Blackwell) and a C++ compiler, with which
  NablaEngine, the simulator, builds its library when it is first used. It is found on the `PATH`, in `$CUDA_HOME/bin`, in
  `/usr/local/cuda/bin` or through `$NVCC`. The CUDA packages that pip installs do not contain it; conda's `cuda-nvcc` does,
- 64 GB of host memory,
- 60 GB of disk space, 24 GB of them for the download of BONES-SEED in `~/.cache/huggingface`, which can be deleted after the
  conversion.

```bash
git clone https://github.com/thomasbi1/qmimic.git
cd qmimic
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -e .
bash tools/setup.sh
```

Keep the `-e`, since the code reads files of the repository. (On Ubuntu, `venv` needs the package `python3.12-venv`.) The last
command fetches the robot's model and the version of MuJoCo Warp that the evaluation uses. To test the installation
in about four minutes: `pip install pytest && python -m pytest tests`.

**The motions.** BONES-SEED is licensed for academic, non-commercial use and must not be redistributed. Accept its terms on
[its page](https://huggingface.co/datasets/bones-studio/seed), log in, and let the script download and convert it:

```bash
hf auth login
python tools/prepare_data.py bones_seed
```

The conversion takes about five minutes on 16 CPU cores and needs 32 GB of host memory. The result is one file of 14 GB in
`data/bones_seed`. If you already have the data set's `g1.tar.gz`, pass it with `--archive`.

## Train

```bash
python -m qmimic.train --log_dir runs/qmimic
```

The defaults are the published recipe. One line appears every 50 iterations, and the result of a self-test every 2,500:

```
iteration   7500 |  11.17 min | 12.0 it/s | episodes: return 0.753 (deployed group 0.830), length 309, falls 1% | critic loss 2.547 | entropy -7.3
self-test at iteration 7500: 0 of 129514 motions failed, score 0.9555 (22 s)
```

QMimic trains nine policies at once, one for each combination of three target entropies and three discount factors, all in
the same networks. The one with the lowest entropy and a discount factor of 0.99 is the deployed one, which is saved and
evaluated. The run directory contains the policy every 2,500 iterations (`checkpoint_<iteration>.npz`, 25 MB each), the log
(`train.csv`), the self-tests (`self_tests.csv`) and all settings (`config.json`).

In a self-test, the current policy plays all motions once in the training's simulator, and the training then starts more
episodes where the policy was weak. This is part of the training, and its time counts. `--measure_every 500` adds self-tests
that are only for the record: the training does not learn of their results, and its clock stops meanwhile.

## Evaluate

```bash
python -m qmimic.evaluate runs/qmimic --iterations 7500 50000
```

plays all motions with these checkpoints in the independent evaluation (without `--iterations`: with all of them) and prints
the number of failed motions and the return. This takes about four minutes per checkpoint.

**To reproduce the table above**, run the training with `--seed` 0 to 9 and evaluate its checkpoints 7500, 10000, 25000 and
50000. The GPU does not add numbers in a fixed order, so two trainings with the same seed are different trainings.

## A small data set to try things out

The 40 LAFAN1 motions need no login, and the same recipe learns them in a few minutes:

```bash
python tools/prepare_data.py lafan1
python -m qmimic.train --data_dir data/lafan1 --log_dir runs/lafan1 --iterations 10000
python -m qmimic.evaluate runs/lafan1
```

On an RTX 5090, this training takes 14 minutes. With one seed, no motion fails from 5,000 iterations (7
minutes) on, and the last checkpoint has a return of 0.89. (The robot and the evaluation are not those of the usual LAFAN1
benchmark, so this cannot be compared with its published numbers.)

Your own motions work in the same way, if you write them into a file of the same name with the same fields as
`tools/prepare_data.py` does.

## Settings

The settings are flags; `python -m qmimic.train --help` lists them with their defaults. `src/qmimic/config.py` contains them
and a few constants. Those most likely to be of interest:

| Flag | Default | |
|---|---|---|
| `--iterations` | 50000 | length of the training; the learning-rate decay stretches over it |
| `--num_envs`, `--buffer_size` | 32768, 33554432 | fewer environments and a smaller buffer need less memory |
| `--batch_size`, `--updates_per_iteration` | 8192, 8 | gradient updates |
| `--actor_width`, `--critic_width`, `--hidden_layers` | 2048, 3072, 4 | sizes of the networks |
| `--action_bound` | 6 | bound of the policy's offsets, in quarters of τ<sub>max</sub>/k<sub>p</sub> |
| `--fall_price`, `--leg_cost` | 3, 0.5 | price of a fall and of legs that touch |
| `--practice_starts` | 0.1 | extra starts per iteration for a motion in which a robot has just fallen |

The replay buffer keeps its observations in host memory, 21 GB of them. JAX reserves 90 % of the GPU's memory at the start,
whatever is needed; `XLA_PYTHON_CLIENT_PREALLOCATE=false` turns this off.

## How it works

**Policy.** The policy sees the last states of the robot and the next frames of the reference motion. For each joint, it outputs
an offset from the reference pose, and a PD controller tracks the reference plus this offset.

**Learner.** HE-FastSAC, with Muon for the hidden weight matrices, a quarter of the samples from the latest 64 steps, learning
rates that decay along a cosine to 10 %, and the robot's left-right symmetry built into the networks. The deployed policy is
an average of the actor over about the last thirteenth of the training so far.

**Critic.** The critic also sees what the actor does not: the noise-free state, the tracking errors, what is randomized, the
reference 0.5, 1, 2 and 4 s ahead, and the time that is left in the motion. The end of a motion is not a fall: the return goes
on with the critic's value there, counted as at least 0.

**Which motions are trained.** A motion in which a robot has just fallen gets 0.1 extra starts per iteration, half as many
every 250 iterations. Of all other starts, half go to all motions in turn, and half by how weak they were in the last
self-test. At the start of a training every motion counts as one in which a robot has just fallen.

**Reward.** The tracking reward and the domain randomization are those of [XMimic](https://github.com/nico-bohlinger/xmimic).
The training adds a price for falling and a cost for legs that come too close, after
[MimicNow](https://github.com/wangyenjen/MimicNow)'s, ends episodes at 80 % of the limits, and lets the robot's friction vary
between 0.3 and 1.2.

```
src/qmimic/
  config.py             all settings
  train.py              the training loop
  self_test.py          the policy plays all motions during the training
  evaluate.py           the independent evaluation
  agent/
    hefastsac.py        the learner: exploration, critic and actor updates
    networks.py         actor and distributional critic
    symmetry.py         the robot's left-right symmetry in their inputs and outputs
    replay.py           the replay buffer
    optimizers.py       AdamW and Muon
    normalizers.py      running statistics of observations and rewards
  envs/
    tracking.py         motion tracking as an environment
    motions.py          the reference motions on the GPU
    sampler.py          where the episodes start
    simulator.py        the robot in NablaEngine
    legs.py             the cost for legs that come too close
    mirror.py           the mirror images of observations and actions
    xmimic/             kinematics, observations and rewards of XMimic
```

## Citation

```bibtex
@misc{bi2026qmimic,
  title         = {{QMimic}: Simple and Fast Humanoid Motion Tracking
                   with Model-Free Off-Policy Reinforcement Learning},
  author        = {Bi, Thomas and Sferrazza, Carmelo and D'Andrea, Raffaello},
  year          = {2026},
  eprint        = {2612.49114},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.49114}
}
```

## Credits

The learner is based on *[HE-FastSAC](https://thomasbi.me/hefastsac/): Heterogeneous Training Objectives for
Massively Parallel Off-Policy Reinforcement Learning* (Bi, Sferrazza, D'Andrea, ICLR 2027), which builds on FastSAC in
[holosoma](https://github.com/amazon-far/holosoma) and takes reward normalization and noise repeat from
[FlashSAC](https://github.com/Holiday-Robot/FlashSAC). Observations, rewards and randomization come from
[XMimic](https://github.com/nico-bohlinger/xmimic), which ports them from
[BlinkMimic](https://github.com/fuyichen0725/blinkmimic) and [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack).
The physics is [NablaEngine](https://github.com/sailab-ai/NablaEngine); the robot, the conversion of the motions and the
evaluation are [NablaPO](https://github.com/sailab-ai/NablaPO)'s. The selection of 129,514 motions is SuperMimic's, as
published by [MimicNow](https://github.com/wangyenjen/MimicNow). (NablaPO's own benchmark has 129,418 motions, which it
selected by SuperMimic's rules; 129,373 of them are in both.)

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the
BONES Motion Capture Dataset License Agreement. The LAFAN1 motions derive from Ubisoft La Forge's data set (CC BY-NC-ND 4.0).
No motions are part of this repository. The robots in the animation are rollouts of the policy.

QMimic is released under the Apache License 2.0 (`LICENSE`). `NOTICE` and `THIRD_PARTY_LICENSES` list the parts taken from
others and their licenses.
