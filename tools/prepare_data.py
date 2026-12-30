"""Download the motions and convert them for the training: 50 Hz, one file, data/<name>/bones_seed_raw_compact.npz.

    python tools/prepare_data.py bones_seed [--archive g1.tar.gz]     # 129,514 motions
    python tools/prepare_data.py lafan1                               # 40 motions, to try things out

BONES-SEED is gated: accept its terms at https://huggingface.co/datasets/bones-studio/seed and log in with ``hf auth login``.
It is licensed for academic, non-commercial use and must not be redistributed. --archive takes the data set's g1.tar.gz if it is
already there. The selection of 129,514 motions is the one that SuperMimic and MimicNow use; MimicNow publishes it as numbers.
The conversion is NablaPO's, without its selection of motions: positions and angles interpolated, velocities as central
differences."""

import argparse
import concurrent.futures
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

import numpy as np

BONES_SEED = "bones-studio/seed", "2f59b2077b9da34dd4e43618e705c7cb962c9a66"
LAFAN1 = "lvhaidong/LAFAN1_Retargeting_Dataset", "07ff8845a94d59d4195a8ac04fe918d4e6338239"
SELECTION = (
    "https://raw.githubusercontent.com/wangyenjen/MimicNow/5b88138e0ceebb16f29b692da0d216090c216c86/"
    "configs/bones_seed_paper_129514_indices.txt"
)


def bones_seed_motion(path: str, text: str):
    """(path, qpos, qvel) of one of BONES-SEED's CSV files, at the recorded height."""
    from nablapo.tasks.tracking import bones_seed
    from nablapo.tasks.tracking.motion import reference_qpos_qvel

    raw, height = bones_seed.read_raw(text)
    if len(raw) < 3:
        return path, None, None
    qpos, qvel = (x.astype(np.float32) for x in reference_qpos_qvel(bones_seed._model(), raw, 50.0, 120.0))
    z = qpos[:, 2].astype(np.float64)  # (moved so that the feet stand on the floor; moved back here)
    qpos[:, 2] = z - float(z[0] - height)
    return path, qpos, qvel


def lafan1_motion(path: str):
    """(path, qpos, qvel) of one of LAFAN1's CSV files, moved so that the feet stand on the floor."""
    from nablapo.tasks.tracking import bones_seed
    from nablapo.tasks.tracking.motion import reference_qpos_qvel

    raw = np.loadtxt(path, delimiter=",")
    return path, *(x.astype(np.float32) for x in reference_qpos_qvel(bones_seed._model(), raw, 50.0, 30.0))


def prepare_bones_seed(archive: str | None, workers: int | None) -> list:
    if archive is None:
        from huggingface_hub import hf_hub_download

        archive = hf_hub_download(BONES_SEED[0], "g1.tar.gz", repo_type="dataset", revision=BONES_SEED[1])
    with urllib.request.urlopen(SELECTION) as page:
        selection = page.read().decode().splitlines()
    motions, waiting = {}, set()

    def collect(futures):
        for future in futures:
            path, qpos, qvel = future.result()
            motions[path] = qpos, qvel
            if len(motions) % 10_000 == 0:
                print(f"{len(motions)} motions converted", flush=True)

    with concurrent.futures.ProcessPoolExecutor(workers) as pool, tarfile.open(archive, "r|gz") as files:
        for file in files:
            if file.isfile() and file.name.endswith(".csv"):
                text = files.extractfile(file).read().decode()
                waiting.add(pool.submit(bones_seed_motion, file.name.removeprefix("./"), text))
            if len(waiting) > 500:
                done, waiting = concurrent.futures.wait(waiting, return_when=concurrent.futures.FIRST_COMPLETED)
                collect(done)
        collect(waiting)
    paths = sorted(motions)  # what the selection's numbers refer to
    names = hashlib.sha256("".join(f"{path}\n" for path in paths).encode()).hexdigest()
    if f"# catalog-sha256 {names}" not in selection:
        raise SystemExit(f"{archive} does not hold the motions of BONES-SEED, revision {BONES_SEED[1]}")
    chosen = [paths[int(line)] for line in selection if line and not line.startswith("#")]
    return [(PurePosixPath(path).stem, *motions[path]) for path in chosen]


def prepare_lafan1(workers: int | None) -> list:
    from huggingface_hub import snapshot_download

    folder = snapshot_download(LAFAN1[0], repo_type="dataset", revision=LAFAN1[1], allow_patterns="g1/*.csv")
    with concurrent.futures.ProcessPoolExecutor(workers) as pool:
        converted = pool.map(lafan1_motion, map(str, sorted(Path(folder).glob("g1/*.csv"))))
        return [(Path(path).stem, qpos, qvel) for path, qpos, qvel in converted]


def main():
    from nablapo.tasks.tracking import bones_seed, env

    from qmimic.envs.motions import FILE

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("name", choices=("bones_seed", "lafan1"))
    parser.add_argument("--archive", help="BONES-SEED's g1.tar.gz, if it is already there")
    parser.add_argument("--workers", type=int, help="processes (default: one per CPU)")
    parser.add_argument("--out", type=Path, help="directory (default: data/<name>)")
    args = parser.parse_args()
    motions = prepare_lafan1(args.workers) if args.name == "lafan1" else prepare_bones_seed(args.archive, args.workers)
    names, qpos, qvel = zip(*motions)
    lengths = np.asarray([len(x) for x in qpos])
    starts = np.cumsum(lengths) - lengths
    # The fields besides ours are those that NablaPO's evaluation reads.
    fingerprint = bones_seed.library_fingerprint(names, lengths)
    out = args.out or Path("data") / args.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / FILE,
        qpos=np.concatenate(qpos),
        qvel=np.concatenate(qvel),
        names=np.asarray(names),
        starts=starts,
        lengths=lengths,
        last=np.repeat(starts + lengths - 1, lengths).astype(np.int32),
        meta=json.dumps(fingerprint | {"fps": 50.0, "ref_height": "raw", "bodies": env.BODIES}),
    )
    print(f"{len(names)} motions, {lengths.sum() / 180_000:.1f} hours -> {out / FILE}")


if __name__ == "__main__":
    main()
