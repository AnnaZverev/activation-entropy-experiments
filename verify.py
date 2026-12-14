"""Verify the T4 results and rebuild tables 2–6 and plot coordinates without training."""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

from experiment_tables import (
    BAND, CIFAR_CUTS, SCALES, VIDEO_CUTS, cut_rows, render_tables, scale_means,
    figure_coordinates,
)
from validate_clips import SEEDS, check_main, require

ROOT = Path(__file__).resolve().parent
COUNTS = {"cifar10": (600, 200), "ped2": (388, 384), "avenue": (800, 400)}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_files():
    names = {p.relative_to(ROOT).as_posix() for folder in ("environment", "results")
             for p in (ROOT / folder).rglob("*") if p.is_file() and not p.name.startswith(".")}
    names.update(("colab_entropy_experiment.py", "colab_entropy_real_video.py"))
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(name in names and sha(ROOT / name) == digest, f"SHA256: {name}")
        names.remove(name)
    require(not names, f"Missing checksums: {names}")


def normalized(packages):
    return {re.sub(r"[-_.]+", "-", k).lower(): v for k, v in packages.items()}


def check_environment():
    folder = ROOT / "environment"
    meta = load(folder / "runs.json")
    for name in ("colab_entropy_experiment.py", "colab_entropy_real_video.py"):
        require(sha(ROOT / name) == meta["code_sha256"][name], name)
    packages = normalized(load(folder / "packages-before.json"))
    lines = (folder / "packages-before.txt").read_text(encoding="utf-8").splitlines()
    require(len(packages) == len(lines) == 722 and
            packages == normalized(dict(s.split("==", 1) for s in lines)), "pip")
    aliases = {"PIL": "pillow", "sklearn": "scikit-learn", "numpy": "numpy",
               "scipy": "scipy", "torch": "torch", "torchvision": "torchvision",
               "matplotlib": "matplotlib"}
    for ds in COUNTS:
        env = load(ROOT / "results" / ds / "environment.json")
        require(env["device"] == "cuda" and env["gpu"] == meta["gpu_name"] == "Tesla T4" and
                env["python"] == meta["python"].split()[0] and env["torch"] == meta["torch"] and
                env["cuda"] == meta["torch_cuda"] and env["cudnn"] == meta["cudnn"] and
                meta["series"][ds]["returncode"] == 0, f"{ds}: runtime")
        require(normalized(env["packages"]) == packages, f"{ds}: packages")
        for key, entries in env["duplicate_distributions"].items():
            require(len(entries) >= 2 and entries[0]["version"] == packages[key], f"{ds}: {key}")
        modules = {name: packages[dist] for name, dist in aliases.items()}
        if ds == "avenue":
            modules["cv2"] = "4.14.0"  # Three installed distributions provide the same import.
        require(env["imported_modules"] == modules, f"{ds}: imports")
    print(f"OK: both experiment scripts, three environments, {len(packages)} Python packages.")


def check_inputs(ds, folder, info):
    specs = load(folder / "clip_specs.json")
    groups = ("train" if ds == "cifar10" else "fit", "eval")
    require(set(specs) == set(groups), ds)
    for group, n in zip(groups, COUNTS[ds]):
        clips = specs[group]
        require(len(clips) == n and all(len(x) == 3 and x[2] in (0, 1) for x in clips)
                and sum(x[2] for x in clips) == n // 2, f"{ds}/{group}: class counts")
    if ds == "cifar10":
        require((info["n_train"], info["n_test"]) == COUNTS[ds], ds)
        for group, start in zip(groups, (0, 5000)):
            pool = range(start, start + 5000)
            clips = specs[group]
            require(len({x[0] for x in clips}) == len(clips) and
                    all(b in pool and q in pool and b != q for b, q, _ in clips), f"{ds}/{group}: pool")
    else:
        split = load(folder / "data_info.json")
        require((split["T"], split["stride"]) == (15, 4), ds)
        names = ([f"Train{i:03}" for i in range(1, 17)] + [f"Test{i:03}" for i in range(1, 13)]
                 if ds == "ped2" else
                 [f"train_{i:02}.avi" for i in range(1, 17)] + [f"test_{i:02}.avi" for i in range(1, 22)])
        for i, group in enumerate(groups):
            part, clips = split[group], specs[group]
            # There are 16 Train videos in both datasets, so parity restarts at Test.
            require(part["videos"] == names[i::2], f"{ds}/{group}: video split")
            count = min(part["available_normal"], part["available_anomalous"], (400, 200)[i])
            require(count == part["clips_per_class"] == info[f"clips_per_class_{group}"]
                    == part["anomalous_used"] and part["clips_used"] == len(clips) == count * 2,
                    f"{ds}/{group}: totals")
            require(len({(v, s) for v, s, _ in clips}) == len(clips) and
                    all(v in part["videos"] and s >= 0 and s % 4 == 0 and
                        (not y or v.lower().startswith("test")) for v, s, y in clips),
                    f"{ds}/{group}: clips")
    return [x[2] for x in specs["eval"]]


def check_td(td, main):
    keys = {(int(x["T"]), int(x["d"]), x["state"], x["seed"]) for x in td}
    expected = {(t, d, st, i) for t in (5, 10, 15) for d in (64, 256, 768)
                for st, seeds in SEEDS.items() for i in seeds}
    require(len(td) == len(expected) and keys == expected, "td_runs: grid")
    for x in td:
        require(0 <= float(x["delta_min"]) <= float(x["delta_mean"])
                <= float(x["delta_max"]) < BAND and 0 <= float(x["auc"]) <= 1, "td_runs: range")
        if (x["T"], x["d"]) == ("15", "768"):
            ref = main["vit_ln", "lstm", x["state"], x["seed"]]
            require(all(x[k] == ref[k] for k in ("delta_mean", "delta_max", "auc")),
                    "td_runs: reference configuration")


def check_scale(ds, info, scale, main):
    cuts = CIFAR_CUTS if ds == "cifar10" else VIDEO_CUTS
    expected = {(cut, c, st, seed) for cut in cuts for c in SCALES
                for st, seed in (("random", "0"), ("trained", "0"), ("trained", "1"))}
    keys = {(x["cut"], float(x["c"]), x["state"], x["seed"]) for x in scale}
    require(len(scale) == len(expected) and keys == expected, f"{ds}: scale runs")
    for x in scale:
        require(x.get("dataset", ds) == ds and 0 <= float(x["auc"]) <= 1, str(x))
        require(float(x["H_E"]) >= 0 and math.isfinite(float(x["UG"])) and
                x["sign"] == ("+" if float(x["UG"]) > 0 else "-"), f"{ds}: invalid scale value")
        if float(x["c"]) == 1:
            ref = main[x["cut"], "lstm", x["state"], x["seed"]]
            for k in ("H_E", "UG", "auc"):
                require(float(ref[k]) == float(x[k]), f"{ds}: c=1 mismatch: {k} in {x}")
    results = scale_means(info, scale, cuts)
    print("cut,c,H_E,UG,AUC (mean over trained seeds)")
    for (cut, c), triple in results.items():
        print(cut, float(c), *(f"{v:.5f}" for v in triple), sep=",")
    return results


def check_outputs(folder, generated, write):
    if write:
        folder.mkdir(exist_ok=True)
        for name, text in generated.items():
            (folder / name).write_bytes(text.encode("utf-8"))
    for name, text in generated.items():
        path = folder / name
        require(path.is_file() and path.read_bytes() == text.encode("utf-8"),
                f"Missing or different file: {folder.name}/{name}. Check the inputs and calculation.")


def check(write_tables=False):
    check_files()
    check_environment()
    print(f"Bound = {BAND:.8f} bits")
    summaries, scales = {}, {}
    total = 0
    for ds in COUNTS:
        folder = ROOT / "results" / ds
        info = summaries[ds] = load(folder / "summary.json")
        labels = check_inputs(ds, folder, info)
        main = check_main(ds, folder, info, rows(folder / "main_runs.csv"), labels)
        print("cut,H_E,lower_open,upper_closed,UG_random,UG_trained,AUC_trained")
        for cut, *values in cut_rows(info):
            print(cut, *(f"{v:.5f}" for v in values), sep=",")
        scale = rows(folder / "scale_runs.csv")
        scales[ds] = check_scale(ds, info, scale, main)
        total += len(main) + len(scale)
        if ds == "cifar10":
            td = rows(folder / "td_runs.csv")
            check_td(td, main)
            total += len(td)
    tables = render_tables(summaries, scales)
    coords = figure_coordinates(summaries["cifar10"], scales["cifar10"])
    check_outputs(ROOT / "tables", tables, write_tables)
    check_outputs(ROOT / "figures", coords, write_tables)
    print(f"\nOK: {total} records, 702 arrays, 221400 per-clip deficits, 132840 for bounded models.")
    print("OK: tables 2-6 and coordinates for figures 2-3 match the T4 measurements.")
    print("AUC is checked at run level. Individual classifier scores were not saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-tables", action="store_true",
                        help="Regenerate tables and figure coordinates after validating measurements.")
    check(parser.parse_args().write_tables)
