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

*Ten trainings with different seeds (thin lines) and their median, on one RTX 5090.*

**The test:** the policy plays all 129,514 motions once in [NablaEngine](https://github.com/sailab-ai/NablaEngine), the simulator
it is trained in. A motion fails if the robot is more than 25 cm too high or too low, or tilts too far (the vertical component of
its upright axis is off by more than 0.8). A return of 1 would be perfect tracking.

| Training time | Iterations | Failed motions | Return |
|---|---|---|---|
| 5 min | 2,500 | 58 | 0.904 |
| **10 min** | 5,500 | **0** | 0.951 |
| 13 min | 7,500 | 0 | 0.956 |
| 40 min | 25,000 | 0 | 0.964 |
| 78 min | 50,000 | 0 | 0.966 |

*Median of the ten seeds.*

**0 failures within 10 minutes** means that by then, each of the ten seeds has passed this test once without a single failed
motion. Later, up to three motions can fail again now and then.

**In a different simulator**, MuJoCo Warp instead of NablaEngine, the return is 0.003 lower. Eight of the ten seeds pass the test
there within 10 minutes, and all ten within 12. Table 3 of the [report](https://arxiv.org/abs/2612.49114) has the numbers at fixed
times, and [Evaluate](#evaluate) runs this test.

**The times** include the startup, which was about 1.3 minutes for these trainings. It is about 35 seconds shorter now (see
[Updates](#updates)). The very first run takes up to three minutes longer, because it has to compile everything. The training
tests itself every 2,500 iterations, and this is included too. The extra tests for the curves (`--measure_every 500`, 22 seconds
each) are not, since they are not used by the training.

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

This is the full training from the report, 50,000 iterations. If you just want a policy that can do all motions, stop earlier:
`--iterations 7500` takes 13 minutes.

Every 2,500 iterations, the training tests itself on all motions, and then practices the ones it is bad at more often. This is part
of the training, so its time counts.

To see more exactly when it gets to 0 failed motions, add `--measure_every 500`. These extra tests only give you a finer curve of
the failed motions and the return. The training does not use them, so their time does not count. All results are in
`self_tests.csv`.

The policy is saved every 2,500 iterations too. `--save_every 500` also keeps the ones in between.

One line appears every 50 iterations, and one for every self-test:

```
iteration   7500 |  12.88 min | 12.1 it/s | episodes: return 0.755 (deployed group 0.834), length 301, falls 1% | critic loss 2.449 | entropy -7.2
self-test at iteration 7500: 0 of 129514 motions failed, score 0.9555 (22 s)
```

QMimic trains nine policies at once, one for each combination of three target entropies and three discount factors, all in
the same networks. The one with the lowest entropy and a discount factor of 0.99 is the deployed one, which is saved and
evaluated. The run directory contains the saved policies (`checkpoint_<iteration>.npz`, 25 MB each), the log (`train.csv`), the
self-tests (`self_tests.csv`) and all settings (`config.json`).

## Evaluate

```bash
python -m qmimic.evaluate runs/qmimic --iterations 7500
```

tests the policy after 7,500 iterations in a simulator that it has never seen (MuJoCo Warp, with
[NablaPO](https://github.com/sailab-ai/NablaPO)'s evaluation), and prints the failed motions and the return. You can list several
checkpoints, or leave out `--iterations` to test all of them. Each one takes about four minutes.

**To reproduce the table above**, train with `--measure_every 500` and `--seed` 0 to 9, each with its own `--log_dir`. The numbers
are in `self_tests.csv`. They will not match exactly, because GPUs do not compute the same thing twice, even with the same seed.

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
| `--iterations` | 50000 | length of the training; it does not change the learning rates |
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
rates that decay along a cosine to 10 % over 50,000 iterations, and the robot's left-right symmetry built into the networks. The
deployed policy is an average of the actor over about the last thirteenth of the training so far.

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

## Updates

- **2 January 2027:** The startup is about 35 seconds faster. The training itself is the same.
- **1 January 2027:** The learning rates no longer depend on `--iterations`. The minutes in the log now include the startup (the
  times in the report and in this README already did).
- **30 December 2026:** First release, the version of the report (`v1.0`).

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

## Acknowledgements

QMimic builds on the work of many others:

- **Learner:** [HE-FastSAC](https://thomasbi.me/hefastsac/), our earlier method (Bi, Sferrazza, D'Andrea, ICLR 2027). It adds
  heterogeneous training objectives to FastSAC: groups of environments learn with different entropies and discount factors, all in
  the same networks. FastSAC is from [holosoma](https://github.com/amazon-far/holosoma), reward normalization and noise repeat are
  from [FlashSAC](https://github.com/Holiday-Robot/FlashSAC), and the hidden layers are trained with
  [Muon](https://kellerjordan.github.io/posts/muon/).
- **Motion tracking:** Observations, rewards and randomization come from [XMimic](https://github.com/nico-bohlinger/xmimic), which
  ports them from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) and
  [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack). The cost for legs that come too close and the slippery floor
  follow [MimicNow](https://github.com/wangyenjen/MimicNow).
- **Simulation and evaluation:** The physics is [NablaEngine](https://github.com/sailab-ai/NablaEngine). The robot, the conversion
  of the motions and the second evaluation are from [NablaPO](https://github.com/sailab-ai/NablaPO).
- **Motions:** The 129,514 motions were selected by [SuperMimic](https://github.com/hybridrobotics/supermimic), and MimicNow
  published the list. (NablaPO's list has 129,418, of which 129,373 are in both.)

Other fast methods for the same task (not a complete list) are SuperMimic, MimicNow, XMimic, NablaPO and
[BlinkMimic 2](https://github.com/jyl681/blinkmimic2). [FlashMimic](https://github.com/caozx1110/FlashMimic) is concurrent work with
the same idea as QMimic: off-policy reinforcement learning without a world model.

Training data includes [Motion Data by Bones Studio](https://bones.studio/). Use of the underlying dataset is subject to the
BONES Motion Capture Dataset License Agreement. The LAFAN1 motions derive from Ubisoft La Forge's data set (CC BY-NC-ND 4.0).
No motions are part of this repository. The robots in the animation are rollouts of the policy.

QMimic is released under the Apache License 2.0 (`LICENSE`). `NOTICE` and `THIRD_PARTY_LICENSES` list the parts taken from
others and their licenses.
