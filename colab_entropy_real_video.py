"""Расчет с точной границей. Протокол и команды запуска приведены в README.md."""

import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import subprocess
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LN2 = math.log(2.0)
RATIO = 2.0 / (-math.expm1(-2.0))
BAND = (RATIO - 1.0 - math.log(RATIO)) / LN2
OLD_BAND = 0.5 / LN2

URLS = {
    "ucsd": ("http://www.svcl.ucsd.edu/projects/anomaly/UCSD_Anomaly_Dataset.tar.gz", "UCSD_Anomaly_Dataset.tar.gz"),
    "avenue": ("http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/Avenue_Dataset.zip", "Avenue_Dataset.zip"),
    "avenue_gt": ("http://www.cse.cuhk.edu.hk/leojia/projects/detectabnormal/ground_truth_demo.zip",
                  "ground_truth_demo.zip"),
}

BOUNDED = ["lstm", "gru", "rnn_tanh"]
UNBOUNDED = ["lstm_proj", "rnn_relu"]
KIND_NAMES = {"lstm": "LSTM", "gru": "GRU", "rnn_tanh": "RNN-tanh", "lstm_proj": "LSTM + проекция",
              "rnn_relu": "RNN-ReLU"}
MNV2_CUTS = {"mnv2_b3": 3, "mnv2_b6": 6, "mnv2_b13": 13, "mnv2_b18": 18}
VIT_CUTS = {"vit_l2": 2, "vit_l5": 5, "vit_l8": 8, "vit_l11": 11, "vit_ln": "ln"}
CUT_NAMES = {
    "mnv2_b3": "MobileNetV2, блок 3", "mnv2_b6": "MobileNetV2, блок 6", "mnv2_b13": "MobileNetV2, блок 13",
    "mnv2_b18": "MobileNetV2, блок 18", "vit_l2": "ViT-B/16, блок 2", "vit_l5": "ViT-B/16, блок 5",
    "vit_l8": "ViT-B/16, блок 8", "vit_l11": "ViT-B/16, блок 11", "vit_ln": "ViT-B/16, выход (LayerNorm)",
}
SCALE_CUTS = ["mnv2_b3", "vit_l11", "vit_ln"]
SCALES = [0.1, 0.3, 1.0, 3.0, 10.0]


# ----------------------------------------------------------------------------------------------
# скачивание и распаковка
# ----------------------------------------------------------------------------------------------
def fetch(key, cache):
    url, name = URLS[key]
    os.makedirs(cache, exist_ok=True)
    dest = os.path.join(cache, name)
    done = dest + ".done"
    if os.path.isfile(dest) and os.path.exists(done):
        print(f"  {name}: уже скачан", flush=True)
        return dest
    print(f"  скачивание {name} ...", flush=True)
    for attempt in range(5):
        r = subprocess.run(["wget", "-c", "-q", "--show-progress", "--tries=3", "--timeout=60", url, "-O", dest])
        if r.returncode == 0:
            open(done, "w").close()
            return dest
        print(f"  обрыв, повтор {attempt + 2}/5", flush=True)
    raise RuntimeError(f"Не удалось скачать {url}. Скачайте вручную и положите в {cache} под именем {name}, "
                       f"затем создайте пустой файл {name}.done")


def unpack(archive, work):
    os.makedirs(work, exist_ok=True)
    mark = os.path.join(work, os.path.basename(archive) + ".unpacked")
    if os.path.exists(mark):
        return
    print(f"  распаковка {os.path.basename(archive)} ...", flush=True)
    if archive.endswith(".tar.gz"):
        subprocess.run(["tar", "-xzf", archive, "-C", work], check=True)
    else:
        subprocess.run(["unzip", "-q", "-o", archive, "-d", work], check=True)
    open(mark, "w").close()


# ----------------------------------------------------------------------------------------------
# разметка наборов
# ----------------------------------------------------------------------------------------------
def parse_ped2_m(path, n_test):
    txt = open(path, encoding="latin-1").read()
    blocks = re.findall(r"gt_frame\s*=\s*\[([^\]]*)\]", txt)
    if len(blocks) != n_test:
        return None
    out = []
    for b in blocks:
        frames = []
        for tok in re.split(r"[,\s]+", b.strip()):
            if not tok:
                continue
            if ":" in tok:
                a, c = tok.split(":")[:2]
                frames.extend(range(int(a), int(c) + 1))
            else:
                frames.append(int(tok))
        out.append(frames)  # номера кадров с 1
    return out


def prepare_ped2(work):
    from PIL import Image

    roots = [p for p in glob.glob(os.path.join(work, "**", "UCSDped2"), recursive=True) if os.path.isdir(p)]
    if not roots:
        raise RuntimeError("Не найдена папка UCSDped2 после распаковки")
    root = roots[0]
    train_dirs = sorted(d for d in glob.glob(os.path.join(root, "Train", "Train*")) if re.search(r"Train\d+$", d))
    test_dirs = sorted(d for d in glob.glob(os.path.join(root, "Test", "Test*")) if re.search(r"Test\d+$", d))
    mfiles = glob.glob(os.path.join(root, "**", "UCSDped2.m"), recursive=True)
    gt = parse_ped2_m(mfiles[0], len(test_dirs)) if mfiles else None
    videos = []
    for d in train_dirs:
        fr = sorted(glob.glob(os.path.join(d, "*.tif")))
        videos.append({"name": os.path.basename(d), "group": "train", "frames": fr, "labels": np.zeros(len(fr), int)})
    for k, d in enumerate(test_dirs):
        fr = sorted(glob.glob(os.path.join(d, "*.tif")))
        lab = np.zeros(len(fr), int)
        if gt is not None:
            for f in gt[k]:
                if 1 <= f <= len(fr):
                    lab[f - 1] = 1
            src = "UCSDped2.m"
        else:
            masks = sorted(glob.glob(d + "_gt" + os.sep + "*.bmp"))
            if len(masks) != len(fr):
                raise RuntimeError(f"Нет покадровой разметки для {d}")
            lab = np.array([int(np.array(Image.open(m)).max() > 0) for m in masks])
            src = "маски *_gt"
        videos.append({"name": os.path.basename(d), "group": "test", "frames": fr, "labels": lab})
    print(f"  Ped2: {len(train_dirs)} обучающих и {len(test_dirs)} тестовых видео, разметка: {src}", flush=True)
    return videos


def prepare_avenue(work):
    import cv2
    import scipy.io

    # ищем сами видеофайлы: папок с такими именами может быть несколько (служебные __MACOSX, папки разметки)
    avis = [f for f in glob.glob(os.path.join(work, "**", "*"), recursive=True)
            if f.lower().endswith(".avi") and "__MACOSX" not in f and not os.path.basename(f).startswith("._")]
    tr_files = sorted(f for f in avis if "training_videos" in f.replace("\\", "/"))
    te_files = sorted(f for f in avis if "testing_videos" in f.replace("\\", "/"))
    print(f"  найдено avi: обучающих {len(tr_files)}, тестовых {len(te_files)}", flush=True)
    if not tr_files or not te_files:
        dirs = sorted({os.path.dirname(f) for f in avis})
        raise RuntimeError("Не найдены видео Avenue. Папки с avi: " + "; ".join(dirs[:10]))
    labs = {}
    found = glob.glob(os.path.join(work, "**", "*_label.mat"), recursive=True)
    preferred = [f for f in found if "testing_label_mask" in f.replace("\\", "/")]
    for f in (preferred or found):
        m = re.search(r"(\d+)_label\.mat$", os.path.basename(f))
        if m:
            labs[int(m.group(1))] = f
    if not labs:
        raise RuntimeError("Не найдены файлы testing_label_mask/*_label.mat из ground_truth_demo.zip")
    videos = []
    for f in tr_files:
        cap = cv2.VideoCapture(f)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        videos.append({"name": "train_" + os.path.basename(f), "group": "train", "path": f, "n": n,
                       "labels": np.zeros(n, int)})
    missing = []
    for f in te_files:
        num = int(re.sub(r"\D", "", os.path.basename(f)))
        if num not in labs:
            missing.append(os.path.basename(f))
            continue
        vol = scipy.io.loadmat(labs[num])["volLabel"]
        lab = np.array([int(np.asarray(vol[0, i]).max() > 0) for i in range(vol.shape[1])])
        videos.append({"name": "test_" + os.path.basename(f), "group": "test", "path": f, "n": len(lab),
                       "labels": lab})
    print(f"  Avenue: {sum(v['group'] == 'train' for v in videos)} обучающих и "
          f"{sum(v['group'] == 'test' for v in videos)} тестовых видео", flush=True)
    if missing:
        print(f"  нет разметки для: {', '.join(missing)}", flush=True)
    if not any(v["group"] == "test" for v in videos):
        raise RuntimeError("Нет тестовых видео Avenue с разметкой")
    return videos


# ----------------------------------------------------------------------------------------------
# клипы
# ----------------------------------------------------------------------------------------------
def select_clips(videos, T, stride, n_fit, n_eval, rng):
    """Делит видео на две группы (fit и eval) и отбирает сбалансированные клипы (номер видео, начало, метка)."""
    part = {}
    for g in ("train", "test"):
        idx = [i for i, v in enumerate(videos) if v["group"] == g]
        for j, i in enumerate(idx):
            part[i] = "fit" if j % 2 == 0 else "eval"
    pools = {(p, y): [] for p in ("fit", "eval") for y in (0, 1)}
    for i, v in enumerate(videos):
        lab = v["labels"]
        n = len(lab) if "frames" not in v else min(len(lab), len(v["frames"]))
        for s in range(0, n - T + 1, stride):
            frac = lab[s:s + T].mean()
            if frac == 0:
                pools[(part[i], 0)].append((i, s, 0))
            elif frac >= 0.5:
                pools[(part[i], 1)].append((i, s, 1))
    out = {}
    info = {}
    for p, n_want in (("fit", n_fit), ("eval", n_eval)):
        k = min(n_want // 2, len(pools[(p, 0)]), len(pools[(p, 1)]))
        sel = []
        for y in (0, 1):
            pool = pools[(p, y)]
            pick = rng.choice(len(pool), size=k, replace=False)
            sel += [pool[j] for j in pick]
        rng.shuffle(sel)
        out[p] = sel
        info[p] = {"clips_per_class": int(k), "available_normal": len(pools[(p, 0)]),
                   "available_anomalous": len(pools[(p, 1)]),
                   "videos": [videos[i]["name"] for i in range(len(videos)) if part[i] == p]}
    return out, info


def load_frames(videos, clips, T, size=224):
    """Читает только нужные кадры, уменьшенные до size x size, в словарь (видео, кадр) -> uint8 HxWx3."""
    from PIL import Image

    need = {}
    for i, s, _ in clips:
        need.setdefault(i, set()).update(range(s, s + T))
    cache = {}
    t0 = time.time()
    for i, frames in need.items():
        v = videos[i]
        if "frames" in v:
            for f in frames:
                im = Image.open(v["frames"][f]).convert("RGB").resize((size, size), Image.BILINEAR)
                cache[(i, f)] = np.asarray(im, dtype=np.uint8)
        else:
            import cv2

            cap = cv2.VideoCapture(v["path"])
            k, last = 0, max(frames)
            while k <= last:
                ok, fr = cap.read()
                if not ok:
                    break
                if k in frames:
                    fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                    cache[(i, k)] = cv2.resize(fr, (size, size), interpolation=cv2.INTER_LINEAR)
                k += 1
            cap.release()
    print(f"  прочитано кадров: {len(cache)}, {time.time() - t0:.0f} с", flush=True)
    return cache


IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def clip_tensor(cache, i, s, T, device):
    arr = np.stack([cache[(i, f)] for f in range(s, s + T)])  # (T, H, W, 3)
    x = torch.from_numpy(arr).to(device).permute(0, 3, 1, 2).float() / 255.0
    return (x - IMNET_MEAN.to(device)) / IMNET_STD.to(device)


# ----------------------------------------------------------------------------------------------
# энтропия и кодировщики
# ----------------------------------------------------------------------------------------------
def ent_bits(a):
    a = a.double()
    lz = torch.logsumexp(a, dim=-1)
    p = torch.softmax(a, dim=-1)
    return ((lz - (p * a).sum(dim=-1)) / LN2).float()


def build_encoders(device):
    import torchvision.models as tvm

    mnv2 = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1).features.eval().to(device)
    vit = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1).eval().to(device)
    return mnv2, vit


@torch.no_grad()
def encode_clip(frames, mnv2, vit):
    out_h, out_p, out_hs = {}, {}, {}
    T = frames.shape[0]
    x = frames
    for i, layer in enumerate(mnv2):
        x = layer(x)
        for name, idx in MNV2_CUTS.items():
            if idx == i:
                flat = x.reshape(1, -1)
                out_h[name] = ent_bits(flat).item()
                g = max(1, int(math.sqrt(1200 / x.shape[1])))
                out_p[name] = F.adaptive_max_pool2d(x, g).reshape(T, -1).float().cpu()
                if name in SCALE_CUTS:
                    out_hs[name] = [ent_bits(c * flat).item() for c in SCALES]
    feats, hooks = {}, []
    for name, idx in VIT_CUTS.items():
        mod = vit.encoder.ln if idx == "ln" else vit.encoder.layers[idx]
        hooks.append(mod.register_forward_hook(lambda m, i, o, name=name: feats.__setitem__(name, o)))
    tok = vit._process_input(frames)
    tok = torch.cat([vit.class_token.expand(T, -1, -1), tok], dim=1)
    vit.encoder(tok)
    for h in hooks:
        h.remove()
    for name, o in feats.items():
        flat = o.reshape(1, -1)
        out_h[name] = ent_bits(flat).item()
        out_p[name] = o[:, 0, :].float().cpu()
        if name in SCALE_CUTS:
            out_hs[name] = [ent_bits(c * flat).item() for c in SCALES]
    return out_h, out_p, out_hs


def extract(clips, cache, mnv2, vit, T, device, tag):
    names = list(MNV2_CUTS) + list(VIT_CUTS)
    H = {n: [] for n in names}
    P = {n: [] for n in names}
    HS = {n: [] for n in SCALE_CUTS}
    Y = []
    t0 = time.time()
    for k, (i, s, y) in enumerate(clips):
        h, p, hs = encode_clip(clip_tensor(cache, i, s, T, device), mnv2, vit)
        for n in names:
            H[n].append(h[n])
            P[n].append(p[n])
        for n in SCALE_CUTS:
            HS[n].append(hs[n])
        Y.append(float(y))
        if (k + 1) % 100 == 0 or k + 1 == len(clips):
            print(f"  {tag}: {k + 1}/{len(clips)} клипов, {time.time() - t0:.0f} с", flush=True)
    return ({n: np.array(v) for n, v in H.items()}, {n: torch.stack(v) for n, v in P.items()},
            {n: np.array(v) for n, v in HS.items()}, torch.tensor(Y))


# ----------------------------------------------------------------------------------------------
# модуляторы
# ----------------------------------------------------------------------------------------------
class Modulator(nn.Module):
    def __init__(self, kind, p_in, d):
        super().__init__()
        if kind in ("lstm", "lstm_proj"):
            self.rnn = nn.LSTM(p_in, d, batch_first=True)
        elif kind == "gru":
            self.rnn = nn.GRU(p_in, d, batch_first=True)
        elif kind == "rnn_tanh":
            self.rnn = nn.RNN(p_in, d, nonlinearity="tanh", batch_first=True)
        elif kind == "rnn_relu":
            self.rnn = nn.RNN(p_in, d, nonlinearity="relu", batch_first=True)
        else:
            raise ValueError(kind)
        self.proj = nn.Linear(d, d) if kind == "lstm_proj" else None
        self.head = nn.Linear(d, 1)

    def seq(self, x):
        h, _ = self.rnn(x)
        return self.proj(h) if self.proj is not None else h

    def forward(self, x):
        return self.head(self.seq(x)[:, -1]).squeeze(-1)


def auc(scores, y):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y.numpy(), scores.numpy()))


def run_one(kind, state, seed, Xtr, Ytr, Xte, Yte, d, epochs, device):
    torch.manual_seed(1000 * seed + 17)
    mod = Modulator(kind, Xtr.shape[-1], d).to(device)
    if state == "trained":
        g = torch.Generator().manual_seed(seed)
        opt = torch.optim.Adam(mod.parameters(), lr=1e-3)
        mod.train()
        for _ in range(epochs):
            perm = torch.randperm(Xtr.shape[0], generator=g)
            for i in range(0, len(perm), 64):
                b = perm[i:i + 64]
                loss = F.binary_cross_entropy_with_logits(mod(Xtr[b].to(device)), Ytr[b].to(device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
                opt.step()
    mod.eval()
    hs, sc = [], []
    with torch.no_grad():
        for i in range(0, Xte.shape[0], 128):
            h = mod.seq(Xte[i:i + 128].to(device))
            hs.append(ent_bits(h.reshape(h.shape[0], -1)).cpu())
            sc.append(mod.head(h[:, -1]).squeeze(-1).cpu())
    return torch.cat(hs).numpy(), auc(torch.cat(sc), Yte)


# ----------------------------------------------------------------------------------------------
# один набор данных
# ----------------------------------------------------------------------------------------------
def run_dataset(ds, args, device, encoders):
    out = os.path.join(args.out, ds)
    os.makedirs(out, exist_ok=True)
    T, D_HID = 15, 768
    n_fit, n_eval, epochs = (64, 48, 3) if args.quick else (args.n_fit, args.n_eval, 20)
    seeds_random = [0, 1, 2]
    seeds_trained = [0] if args.quick else [0, 1]
    rng = np.random.default_rng(2026)

    print(f"\n=== {ds} ===", flush=True)
    if ds == "ped2":
        unpack(fetch("ucsd", args.cache), args.work)
        videos = prepare_ped2(args.work)
    else:
        unpack(fetch("avenue", args.cache), args.work)
        unpack(fetch("avenue_gt", args.cache), args.work)
        videos = prepare_avenue(args.work)
    clips, info = select_clips(videos, T, args.stride, n_fit, n_eval, rng)
    info.update({"T": T, "stride": args.stride, "rule": "0: нет аномальных кадров; 1: не меньше половины"})
    print(f"  клипов на класс: обучение {info['fit']['clips_per_class']}, проверка {info['eval']['clips_per_class']}",
          flush=True)
    cache = load_frames(videos, clips["fit"] + clips["eval"], T)
    for p in ("fit", "eval"):  # число кадров в заголовке avi бывает завышено: убираем клипы с недочитанными кадрами
        before = len(clips[p])
        clips[p] = [c for c in clips[p] if all((c[0], f) in cache for f in range(c[1], c[1] + T))]
        if len(clips[p]) < before:
            print(f"  {p}: убрано клипов с недочитанными кадрами: {before - len(clips[p])}", flush=True)
        info[p]["clips_used"] = len(clips[p])
        info[p]["anomalous_used"] = int(sum(c[2] for c in clips[p]))
    with open(os.path.join(out, "clip_specs.json"), "w", encoding="utf-8") as fh:
        json.dump({part: [(videos[i]["name"], int(start), int(label)) for i, start, label in group]
                   for part, group in clips.items()}, fh, indent=1)
    with open(os.path.join(out, "data_info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)
    mnv2, vit = encoders
    Htr, Ptr, _, Ytr = extract(clips["fit"], cache, mnv2, vit, T, device, "обучение")
    Hte, Pte, HSte, Yte = extract(clips["eval"], cache, mnv2, vit, T, device, "проверка")
    del cache

    log2Td = math.log2(T * D_HID)
    summary = {"dataset": ds, "T": T, "d": D_HID, "log2_Td": log2Td, "band_bits": BAND,
               "clips_per_class_fit": info["fit"]["clips_per_class"],
               "clips_per_class_eval": info["eval"]["clips_per_class"], "epochs": epochs, "cuts": {},
               "violations_bounded": 0}
    rows = []
    per_clip = {}
    yte = Yte.numpy()
    print("Эксперимент 1: срезы x модуляторы", flush=True)
    for cut in list(MNV2_CUTS) + list(VIT_CUTS):
        hE = Hte[cut]
        lo, hi = log2Td - BAND - hE, log2Td - hE
        cs = {"name": CUT_NAMES[cut], "p_dim": int(Pte[cut].shape[-1]), "H_E_mean": float(hE.mean()),
              "H_E_sd": float(hE.std()), "H_E_normal": float(hE[yte == 0].mean()),
              "H_E_anomalous": float(hE[yte == 1].mean()),
              "interval_mean": [float(lo.mean()), float(hi.mean())],
              "sign_predicted": ("+" if hE.max() <= log2Td - BAND else "-" if hE.min() > log2Td else "?"),
              "runs": {}}
        for kind in BOUNDED + UNBOUNDED:
            for state, seeds in (("random", seeds_random), ("trained", seeds_trained)):
                for seed in seeds:
                    h_out, a = run_one(kind, state, seed, Ptr[cut], Ytr, Pte[cut], Yte, D_HID, epochs, device)
                    ug, delta = h_out - hE, log2Td - h_out
                    inside = float(np.mean((delta >= -1e-6) & (delta < BAND)))
                    legacy = float(np.mean((delta >= -1e-4) & (delta <= OLD_BAND + 1e-4)))
                    per_clip[f"{cut}__{kind}__{state}__{seed}"] = delta.copy()
                    per_clip[f"{cut}__H_E"] = hE.copy()
                    if kind in BOUNDED:
                        summary["violations_bounded"] += int(np.sum((delta < -1e-6) | (delta >= BAND)))
                    r = cs["runs"].setdefault(f"{kind}/{state}",
                                              {"UG": [], "delta_mean": [], "delta_max": [], "inside": [], "auc": []})
                    r["UG"].append(float(ug.mean()))
                    r["delta_mean"].append(float(delta.mean()))
                    r["delta_max"].append(float(delta.max()))
                    r["inside"].append(inside)
                    r["auc"].append(a)
                    rows.append({"dataset": ds, "cut": cut, "kind": kind, "state": state, "seed": seed,
                                 "H_E": round(float(hE.mean()), 4), "H_out": round(float(h_out.mean()), 4),
                                 "UG": round(float(ug.mean()), 4), "UG_sd": round(float(ug.std()), 4),
                                 "delta_mean": round(float(delta.mean()), 4),
                                 "delta_max": round(float(delta.max()), 4),
                                 "share_inside_interval": inside, "share_legacy": legacy, "auc": round(a, 4)})
        summary["cuts"][cut] = cs
        print(f"  {CUT_NAMES[cut]}: H_E = {cs['H_E_mean']:.2f} бит, интервал UG "
              f"[{cs['interval_mean'][0]:.2f}; {cs['interval_mean'][1]:.2f}], "
              f"UG LSTM случ. {np.mean(cs['runs']['lstm/random']['UG']):+.2f}, "
              f"обуч. {np.mean(cs['runs']['lstm/trained']['UG']):+.2f}, "
              f"AUC обуч. {np.mean(cs['runs']['lstm/trained']['auc']):.3f}", flush=True)
    np.savez_compressed(os.path.join(out, "main_clips.npz"), **per_clip)
    write_csv(os.path.join(out, "main_runs.csv"), rows)

    print("Эксперимент 3: масштаб активаций кодировщика", flush=True)
    sc_rows = []
    for cut in SCALE_CUTS:
        for j, c in enumerate(SCALES):
            hE = HSte[cut][:, j]
            for state, seeds in (("random", [0]), ("trained", seeds_trained)):
                for seed in seeds:
                    h_out, a = run_one("lstm", state, seed, c * Ptr[cut], Ytr, c * Pte[cut], Yte, D_HID, epochs,
                                       device)
                    ug = h_out - hE
                    sc_rows.append({"dataset": ds, "cut": cut, "c": c, "state": state, "seed": seed,
                                    "H_E": round(float(hE.mean()), 4), "UG": round(float(ug.mean()), 4),
                                    "sign": "+" if ug.mean() > 0 else "-", "auc": round(a, 4)})
            tr = [r for r in sc_rows if r["cut"] == cut and r["c"] == c and r["state"] == "trained"]
            print(f"  {CUT_NAMES[cut]}, c = {c}: H_E = {hE.mean():.2f} бит, UG обуч. "
                  f"{np.mean([r['UG'] for r in tr]):+.2f}, AUC {np.mean([r['auc'] for r in tr]):.3f}", flush=True)
    write_csv(os.path.join(out, "scale_runs.csv"), sc_rows)

    for cs in summary["cuts"].values():
        for r in cs["runs"].values():
            for k in list(r):
                r[k + "_mean"] = float(np.mean(r[k]))
    with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    write_table(os.path.join(out, "table_main.tex"), summary)
    make_figure(os.path.join(out, f"entropy_real_{ds}.png"), summary, rows, sc_rows, log2Td, ds)
    save_environment(out, device)
    print(f"Нарушений полосы у ограниченных модуляторов ({ds}, должно быть 0): {summary['violations_bounded']}",
          flush=True)


def save_environment(out, device):
    """Фиксирует версии в процессе опыта. Скрипт можно запускать отдельным файлом."""
    import platform
    import re
    import sys
    from importlib.metadata import distributions

    # Одинаковые имена из системного каталога и каталога Python встречаются в Colab.
    # Храним первую запись и все варианты в порядке обнаружения, включая равные версии.
    records = {}
    for dist in distributions():
        name = dist.metadata.get("Name")
        if name:
            key = re.sub(r"[-_.]+", "-", name).lower()
            records.setdefault(key, []).append({"name": name, "version": dist.version})
    packages = {items[0]["name"]: items[0]["version"] for items in records.values()}
    duplicates = {key: items for key, items in records.items() if len(items) > 1}

    # Метаданные дистрибутива и версия загруженного модуля могут различаться,
    # в частности несколько вариантов OpenCV предоставляют один и тот же cv2.
    imported = {}
    for name in ("numpy", "torch", "torchvision", "PIL", "sklearn", "scipy", "cv2", "matplotlib"):
        module = sys.modules.get(name)
        if module is not None:
            version = getattr(module, "__version__", None)
            imported[name] = str(version) if version is not None else None
    cuda = str(device).split(":")[0] == "cuda"
    meta = {
        "python": platform.python_version(), "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "packages": packages, "duplicate_distributions": duplicates, "imported_modules": imported,
    }
    with open(os.path.join(out, "environment.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2, sort_keys=True)
        fh.write("\n")


def write_csv(path, rows):
    if rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def fmt(x, sign=False):
    return "$" + (f"{x:+.2f}" if sign else f"{x:.2f}").replace(".", "{,}") + "$"


def write_table(path, summary):
    lines = ["\\begin{tabular}{|l|c|c|c|c|c|c|}", "\\hline",
             "Срез & $H_E$, бит & Интервал $\\mathrm{UG}$ & $\\mathrm{UG}$, случ. & $\\mathrm{UG}$, обуч. "
             "& $\\delta$, обуч. & AUC \\\\", "\\hline"]
    for cs in summary["cuts"].values():
        r, t = cs["runs"]["lstm/random"], cs["runs"]["lstm/trained"]
        lo, hi = cs["interval_mean"]
        interval = f"$[{lo:+.2f};\\,{hi:+.2f}]$".replace(".", "{,}")
        lines.append(f"{cs['name']} & {fmt(cs['H_E_mean'])} & {interval} & {fmt(r['UG_mean'], True)} & "
                     f"{fmt(t['UG_mean'], True)} & {fmt(t['delta_mean_mean'])} & {fmt(t['auc_mean'])} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_figure(path, summary, rows, sc_rows, log2Td, ds):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    xs = np.linspace(0, 23, 200)
    ax[0].fill_between(xs, log2Td - BAND - xs, log2Td - xs, color="0.8", label="предсказанный интервал")
    ax[0].axhline(0, color="k", lw=0.6)
    for cut, cs in summary["cuts"].items():
        col = "tab:blue" if cut.startswith("mnv2") else "tab:red"
        ax[0].plot(cs["H_E_mean"], cs["runs"]["lstm/random"]["UG_mean"], "o", mfc="none", color=col, ms=9)
        ax[0].plot(cs["H_E_mean"], cs["runs"]["lstm/trained"]["UG_mean"], "o", color=col, ms=4)
    ax[0].plot([], [], "o", color="tab:blue", label="MobileNetV2")
    ax[0].plot([], [], "o", color="tab:red", label="ViT-B/16")
    ax[0].plot([], [], "o", mfc="none", color="k", label="случайные веса")
    ax[0].set_xlabel("$H_E$, бит")
    ax[0].set_ylabel("UG, бит")
    ax[0].set_title(f"(а) {ds}: LSTM, UG и энтропия кодировщика")
    ax[0].legend(fontsize=8)
    data, labels_ = [], []
    for kind in BOUNDED + UNBOUNDED:
        for state in ("random", "trained"):
            data.append([r["delta_mean"] for r in rows if r["kind"] == kind and r["state"] == state])
            labels_.append(KIND_NAMES[kind] + ("\nслуч." if state == "random" else "\nобуч."))
    ax[1].boxplot(data)
    ax[1].set_xticks(range(1, len(labels_) + 1))
    ax[1].set_xticklabels(labels_, fontsize=7, rotation=60)
    ax[1].axhline(BAND, color="tab:green", ls="--", label="0,685 бита")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_yscale("symlog", linthresh=1.0)
    ax[1].set_ylabel("$\\log_2(Td) - H_{act}(h)$, бит")
    ax[1].set_title("(б) Положение выхода относительно полосы")
    ax[1].legend(fontsize=8)
    for cut, col in zip(SCALE_CUTS, ("tab:blue", "tab:orange", "tab:red")):
        rr = [r for r in sc_rows if r["cut"] == cut and r["state"] == "trained"]
        ug = [np.mean([r["UG"] for r in rr if r["c"] == c]) for c in SCALES]
        ax[2].plot(SCALES, ug, "o-", color=col, label=CUT_NAMES[cut])
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("множитель масштаба c")
    ax[2].set_ylabel("UG, бит (обученный LSTM)")
    ax[2].set_title("(в) Масштаб кодировщика и знак UG")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Энтропия выхода рекуррентного модулятора на UCSD Ped2 и CUHK Avenue")
    ap.add_argument("--quick", action="store_true", help="быстрая проверка на малых выборках")
    ap.add_argument("--dataset", choices=["ped2", "avenue", "both"], default="both")
    ap.add_argument("--cache", default="./vad_data", help="папка для скачанных архивов (можно на Google Диске)")
    ap.add_argument("--work", default="./vad_work", help="папка для распаковки")
    ap.add_argument("--out", default="real_video_results")
    ap.add_argument("--n_fit", type=int, default=800, help="клипов для обучения модуляторов (оба класса)")
    ap.add_argument("--n_eval", type=int, default=400, help="клипов для измерений (оба класса)")
    ap.add_argument("--stride", type=int, default=4, help="шаг между началами клипов, кадров")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Устройство:", device, torch.cuda.get_device_name(0) if device == "cuda" else "")
    os.makedirs(args.out, exist_ok=True)
    encoders = build_encoders(device)
    for ds in (["ped2", "avenue"] if args.dataset == "both" else [args.dataset]):
        run_dataset(ds, args, device, encoders)
        shutil.make_archive(args.out, "zip", args.out)
    print(f"\nГотово. Результаты: {args.out}/ и {args.out}.zip")


if __name__ == "__main__":
    main()
