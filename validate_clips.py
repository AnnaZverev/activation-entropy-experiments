"""Check the per-clip observations with Python's standard library."""
import ast
import math
import struct
from statistics import fmean
from zipfile import ZipFile

from experiment_tables import BAND, CUTS, MODELS

BOUNDED = {"lstm", "gru", "rnn_tanh"}
SEEDS = {"random": ("0", "1", "2"), "trained": ("0", "1")}
DIMS = (1176, 1152, 864, 1280, 768, 768, 768, 768, 768)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def vector(archive, key, n, dtype):
    """Read only the two 1D, little-endian numeric NPY 1.0 layouts used here."""
    name = key + ".npy"
    require(archive.getinfo(name).file_size <= 1024 + 8 * n, name)
    data = archive.read(name)
    require(data[:8] == b"\x93NUMPY\x01\x00", name)
    offset = 10 + int.from_bytes(data[8:10], "little")
    header = ast.literal_eval(data[10:offset].decode("ascii").strip())
    require(header == {"descr": dtype, "fortran_order": False, "shape": (n,)}, name)
    values = struct.unpack(f"<{n}" + {"<f4": "f", "<f8": "d"}[dtype], data[offset:])
    require(all(map(math.isfinite, values)), name)
    return values


def sd(values):
    avg = fmean(values)
    return math.sqrt(fmean((v - avg) ** 2 for v in values))


def check_encoder(ds, cut, item, he, labels, limit):
    label = f"{ds}/{cut}"
    require(min(he) >= 0 and item["p_dim"] == DIMS[CUTS.index(cut)], label)
    require(abs(item["H_E_mean"] - fmean(he)) < 1e-10, label + ": H_E")
    require(abs(item["H_E_sd"] - sd(he)) < 1e-10, label + ": H_E_sd")
    hi = limit - fmean(he)
    lo_json, hi_json = item["interval_mean"]
    require(max(abs(hi - hi_json), abs(hi - BAND - lo_json)) < 1e-10, label + ": interval")
    sign = "+" if max(he) <= limit - BAND else "-" if min(he) > limit else "?"
    require(item["sign_predicted"] == sign, label + ": sign")
    if ds != "cifar10":
        for y, field in enumerate(("H_E_normal", "H_E_anomalous")):
            m = fmean(h for h, cls in zip(he, labels) if cls == y)
            require(abs(item[field] - m) < 1e-10, label + ": " + field)


def check_run(label, row, run, seed, he, delta, limit32):
    """CSV includes rounded values. The saved shares retain full precision."""
    i = int(seed)
    require(min(delta) >= 0 and max(delta) <= limit32, label + ": deficit range")
    inside = sum(d < BAND for d in delta) / len(delta)
    legacy = sum(d <= 0.5 / math.log(2) + 1e-4 for d in delta) / len(delta)
    require(float(row["share_legacy"]) == legacy, label + ": legacy share")
    require(float(row["share_inside_interval"]) == run["inside"][i] == inside, label + ": share")
    require(0 <= run["auc"][i] <= 1, label + ": AUC")
    for field in ("delta_mean", "delta_max", "UG", "auc"):
        require(float(row[field]) == round(run[field][i], 4), label + ": " + field)
    # The original subtraction and mean of delta used float32. Recompute in double.
    ug = [limit32 - d - h for h, d in zip(he, delta)]
    require(abs(fmean(delta) - run["delta_mean"][i]) < 2e-6, label + ": mean deficit")
    require(max(delta) == run["delta_max"][i], label + ": max deficit")
    require(abs(fmean(ug) - run["UG"][i]) < 1e-7, label + ": mean UG")
    require(float(row["H_E"]) == round(fmean(he), 4), label + ": H_E")
    require(abs(float(row["H_out"]) - (limit32 - fmean(delta))) < 5.5e-5, label + ": H_out")
    require(abs(float(row["UG_sd"]) - sd(ug)) < 5.1e-5, label + ": UG_sd")


def check_main(ds, folder, info, main, labels):
    limit = math.log2(info["T"] * info["d"])
    limit32 = struct.unpack("<f", struct.pack("<f", limit))[0]
    require((info["T"], info["d"], info["epochs"]) == (15, 768, 20), f"{ds}: protocol")
    require(info.get("dataset", ds) == ds and set(info["cuts"]) == set(CUTS), f"{ds}: cuts")
    require(abs(info["band_bits"] - BAND) < 1e-12 and abs(info["log2_Td"] - limit) < 1e-12,
            f"{ds}: bound or entropy limit")
    index = {(x["cut"], x["kind"], x["state"], x["seed"]): x for x in main}
    expected = {(c, k, st, i) for c in CUTS for k in MODELS
                for st, seeds in SEEDS.items() for i in seeds}
    require(len(main) == len(expected) and index.keys() == expected, f"{ds}: main runs")
    names = {c + "__H_E.npy" for c in CUTS} | {"__".join(k) + ".npy" for k in expected}
    n = len(labels)
    bounds = []
    with ZipFile(folder / "main_clips.npz") as archive:
        require(len(archive.namelist()) == len(names) and set(archive.namelist()) == names,
                f"{ds}: unexpected, duplicate or missing arrays")
        for cut in CUTS:
            item = info["cuts"][cut]
            he = vector(archive, cut + "__H_E", n, "<f8")
            check_encoder(ds, cut, item, he, labels, limit)
            require(set(item["runs"]) == {f"{k}/{st}" for k in MODELS for st in SEEDS}, cut)
            for kind in MODELS:
                for state, seeds in SEEDS.items():
                    run = item["runs"][f"{kind}/{state}"]
                    for key in ("delta_mean", "delta_max", "UG", "inside", "auc"):
                        values = run[key]
                        require(len(values) == len(seeds) and
                                abs(fmean(values) - run[key + "_mean"]) < 1e-10,
                                f"{ds}/{cut}/{kind}/{state}: {key}")
                    for seed in seeds:
                        keys = cut, kind, state, seed
                        row = index[keys]
                        label = ds + "/" + "/".join(keys)
                        require(row.get("dataset", ds) == ds, label)
                        delta = vector(archive, "__".join(keys), n, "<f4")
                        check_run(label, row, run, seed, he, delta, limit32)
                        if kind in BOUNDED:
                            require(max(delta) < BAND, label + ": sharp bound")
                            bounds.append((min(delta), max(delta)))
    require(len(bounds) == 135 and info["violations_bounded"] == 0, f"{ds}: bounded outputs")
    print(f"\n{ds}: {len(main)} main runs, {len(names)} arrays, {len(main) * n} deficits")
    print(f"{len(bounds)} bounded runs, {len(bounds) * n} values, "
          f"range [{min(lo for lo, _ in bounds):.9f}, {max(hi for _, hi in bounds):.9f}] bits")
    return index
