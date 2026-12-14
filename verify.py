"""Verify the frozen archives and reproduce tables 2–6 without training."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from experiment_tables import (
    BAND, CIFAR_CUTS, CUTS, MODELS, SCALES, VIDEO_CUTS, cut_rows, render_tables, scale_means,
)

ROOT = Path(__file__).resolve().parent
BOUNDED = {"lstm", "gru", "rnn_tanh"}
SEEDS = {"random": ("0", "1", "2"), "trained": ("0", "1")}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_main(ds, info, main):
    require((info["T"], info["d"], info["epochs"]) == (15, 768, 20), f"{ds}: protocol")
    require(set(info["cuts"]) == set(CUTS), f"{ds}: cuts")
    require(abs(info["band_bits"] - 0.5 / math.log(2)) < 1e-9, f"{ds}: archive bound")
    index = {(x["cut"], x["kind"], x["state"], x["seed"]): x for x in main}
    expected = {(c, k, st, seed) for c in CUTS for k in MODELS
                for st, seeds in SEEDS.items() for seed in seeds}
    require(len(main) == len(expected) and index.keys() == expected, f"{ds}: main runs")
    bounded = []
    for (cut, kind, state, seed), x in index.items():
        item = info["cuts"][cut]
        run = item["runs"][f"{kind}/{state}"]
        label = f"{ds}/{cut}/{kind}/{state}/{seed}"
        require(x.get("dataset", ds) == ds, label)
        require(abs(float(x["H_out"]) - float(x["H_E"]) - float(x["UG"])) < 0.00016, label)
        require(float(x["H_E"]) == round(item["H_E_mean"], 4), label)
        for col in ("delta_max", "delta_mean", "UG", "auc", "inside"):
            require(len(run[col]) == len(SEEDS[state]), f"{label}: {col} count")
            field = "share_inside_interval" if col == "inside" else col
            require(float(x[field]) == round(run[col][int(seed)], 4), f"{label}: {col}")
        if kind in BOUNDED:
            bounded.append(run["delta_max"][int(seed)])
    require(len(bounded) == 135 and max(bounded) < BAND, f"{ds}: bounded outputs")
    print(f"\n{ds}: {len(main)} runs, {len(bounded)} bounded, maximum deficit {max(bounded):.4f}")
    print("cut,H_E,lower_open,upper_closed,UG_random,UG_trained,AUC_trained")
    for cut, *values in cut_rows(info):
        print(cut, *(f"{v:.5f}" for v in values), sep=",")
    return index


def check_scale(ds, info, scale, main):
    cuts = CIFAR_CUTS if ds == "cifar10" else VIDEO_CUTS
    expected = {(cut, c, st, seed) for cut in cuts for c in SCALES
                for st, seed in (("random", "0"), ("trained", "0"), ("trained", "1"))}
    keys = {(x["cut"], float(x["c"]), x["state"], x["seed"]) for x in scale}
    require(len(scale) == len(expected) and keys == expected, f"{ds}: scale runs")
    for x in scale:
        require(x.get("dataset", ds) == ds and 0 <= float(x["auc"]) <= 1, str(x))
        if float(x["c"]) == 1:
            ref = main[x["cut"], "lstm", x["state"], x["seed"]]
            for k in ("H_E", "UG", "auc"):
                require(float(ref[k]) == float(x[k]), f"{ds}: c=1 mismatch: {k} in {x}")
    results = scale_means(info, scale, cuts)
    print("cut,c,H_E,UG,AUC (mean over trained seeds)")
    for (cut, c), triple in results.items():
        print(cut, float(c), *(f"{v:.5f}" for v in triple), sep=",")
    return results


def check_inputs(ds, folder, info):
    if ds == "cifar10":
        require((info["n_train"], info["n_test"]) == (600, 200), ds)
        td = rows(folder / "td_runs.csv")
        keys = {(int(x["T"]), int(x["d"]), x["state"], x["seed"]) for x in td}
        expected = {(t, d, st, i) for t in (5, 10, 15) for d in (64, 256, 768)
                    for st, seeds in SEEDS.items() for i in seeds}
        require(len(td) == len(expected) and keys == expected, "td_runs: grid")
        require(all(0 <= float(x["delta_min"]) <= float(x["delta_mean"])
                    <= float(x["delta_max"]) < BAND for x in td), "td_runs: range")
        return len(td)

    split = json.loads((folder / "data_info.json").read_text(encoding="utf-8"))
    require((split["T"], split["stride"]) == (15, 4), ds)
    require(set(split["fit"]["videos"]).isdisjoint(split["eval"]["videos"]), ds)
    for group, cap in (("fit", 400), ("eval", 200)):
        part = split[group]
        count = min(part["available_normal"], part["available_anomalous"], cap)
        require(count == part["clips_per_class"] == info[f"clips_per_class_{group}"], ds)
    return 0


def check(write_tables=False):
    for line in (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    print(f"Bound = {BAND:.8f} bits")
    summaries, scales = {}, {}
    total = 0
    for ds in ("cifar10", "ped2", "avenue"):
        folder = ROOT / "results" / ds
        info = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        summaries[ds] = info
        main = check_main(ds, info, rows(folder / "main_runs.csv"))
        scale = rows(folder / "scale_runs.csv")
        scales[ds] = check_scale(ds, info, scale, main)
        total += len(main) + len(scale) + check_inputs(ds, folder, info)

    generated = render_tables(summaries, scales)
    folder = ROOT / "tables"
    if write_tables:
        folder.mkdir(exist_ok=True)
        for name, text in generated.items():
            (folder / name).write_bytes(text.encode("utf-8"))
    for name, text in generated.items():
        path = folder / name
        require(path.is_file() and path.read_bytes() == text.encode("utf-8"),
                f"Missing or different file: tables/{name}. Check the inputs and calculation.")
    print(f"OK: {total} archived records. Historical shares use the wider bound.")
    print("OK: tables 2-6 match the archived measurements recalculated with the sharp bound.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-tables", action="store_true",
                        help="Regenerate tables/README.md and the five CSV tables after validation.")
    check(parser.parse_args().write_tables)
