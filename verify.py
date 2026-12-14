"""Check archived runs and rebuild cut and scale summaries using the standard library."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
r = 2 / (-math.expm1(-2))
BAND = (r - 1 - math.log(r)) / math.log(2)
BOUNDED = {"lstm", "gru", "rnn_tanh"}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
    print(f"Bound = {BAND:.8f} bits")
    for ds in ("cifar10", "ped2", "avenue"):
        folder = ROOT / "results" / ds
        info = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        main = rows(folder / "main_runs.csv")
        keys = {(x["cut"], x["kind"], x["state"], x["seed"]) for x in main}
        expected = {(c, k, st, str(i)) for c in info["cuts"]
                    for k in BOUNDED | {"lstm_proj", "rnn_relu"}
                    for st, n in [("random", 3), ("trained", 2)] for i in range(n)}
        require(len(main) == 225 and keys == expected, ds)
        require(abs(info["band_bits"] - 0.5 / math.log(2)) < 1e-9, ds)
        bounded = [x for x in main if x["kind"] in BOUNDED]
        maximum = max(float(x["delta_max"]) for x in bounded)
        require(len(bounded) == 135 and maximum + 0.00005 < BAND, ds)
        for x in main:
            require(abs(float(x["H_out"]) - float(x["H_E"]) - float(x["UG"])) < 0.00016, str(x))
            run = info["cuts"][x["cut"]]["runs"][x["kind"] + "/" + x["state"]]
            for col in ("delta_max", "delta_mean", "UG", "auc"):
                require(abs(float(x[col]) - run[col][int(x["seed"])]) <= 0.000051, str(x))
        print(f"\n{ds}: 225 runs, 135 bounded, maximum deficit {maximum:.4f}")
        print("cut,H_E,lower_open,upper_closed,UG_random,UG_trained,AUC_trained")
        for cut, item in info["cuts"].items():
            he = item["H_E_mean"]
            hi = math.log2(info["T"] * info["d"]) - he
            a, b = [item["runs"]["lstm/" + state] for state in ("random", "trained")]
            print(cut, *(f"{v:.5f}" for v in (he, hi-BAND, hi, mean(a["UG"]),
                  mean(b["UG"]), mean(b["auc"]))), sep=",")
        scale = rows(folder / "scale_runs.csv")
        require(len(scale) == (30 if ds == "cifar10" else 45), ds)
        print("cut,c,H_E,UG,AUC (mean over trained seeds)")
        for cut, c in sorted({(x["cut"], float(x["c"])) for x in scale}):
            pair = [x for x in scale if x["cut"] == cut and float(x["c"]) == c and x["state"] == "trained"]
            require(len(pair) == 2, (cut, c))
            print(cut, c, *(f"{mean(float(x[k]) for x in pair):.5f}" for k in ("H_E", "UG", "auc")), sep=",")
        if ds == "cifar10":
            td = rows(folder / "td_runs.csv")
            require(len(td) == 45 and max(float(x["delta_max"]) for x in td) < BAND, ds)
        else:
            split = json.loads((folder / "data_info.json").read_text(encoding="utf-8"))
            require(set(split["fit"]["videos"]).isdisjoint(split["eval"]["videos"]), ds)
    print("OK: 840 archived records. Historical shares use the wider bound.")


if __name__ == "__main__":
    check()
