"""Вычислительный эксперимент к статье в ПСТА: энтропия активаций на выходе рекуррентного модулятора.

КАК ЗАПУСТИТЬ В GOOGLE COLAB
  1. «Среда выполнения» -> «Сменить среду выполнения» -> GPU (T4).
  2. Загрузите этот файл (значок папки слева -> «Загрузить в сессионное хранилище») и выполните в ячейке
         !python colab_entropy_experiment.py --quick
     Это проверка, что все работает (3-5 минут). Если все прошло, запустите полный вариант:
         !python colab_entropy_experiment.py
     Полный запуск: примерно 20-30 минут на T4.
  3. Результаты в папке entropy_experiment_results/ и в архиве entropy_experiment_results.zip
     (его можно скачать из панели файлов слева):
       summary.json          сводка по всем срезам и модуляторам;
       main_runs.csv         все запуски эксперимента 1 (по одной строке на запуск);
       td_runs.csv           эксперимент 2 (длина фрагмента T и размерность d);
       scale_runs.csv        эксперимент 3 (масштаб активаций кодировщика);
       table_main.tex        таблица для статьи;
       entropy_experiment.png  рисунок из трех панелей.

ЧТО ПРОВЕРЯЕТСЯ
  Обозначения статьи: H_act(a) = -sum_i P_i log2 P_i, P = softmax(a), вектор a есть тензор активаций
  всего фрагмента из T кадров. Приращение энтропии на модуляторе UG = H_act(h_1..h_T) - H_E, где H_E есть
  энтропия последнего анализируемого блока кодировщика. Для модулятора с выходом в (-1, 1) (LSTM, GRU,
  RNN с tanh) по предложению об ограниченном диапазоне
      log2(T d) - 1/(2 ln 2) <= H_act(h_1..h_T) <= log2(T d),
  т.е. delta = log2(T d) - H_act(h) лежит в [0; 0,7213] бита при любых весах, и
      log2(T d) - 0,7213 - H_E <= UG <= log2(T d) - H_E.

  Эксперимент 1 (главный). Предобученные на ImageNet кодировщики MobileNetV2 (сверточный) и ViT-B/16
    (трансформерный), срезы на нескольких глубинах. Для каждого среза: энтропия блока H_E на тестовых клипах,
    затем модуляторы со случайными весами (3 зерна) и обученные на задаче обнаружения (2 зерна):
      ограниченные: LSTM, GRU, RNN-tanh;
      для контраста неограниченные: LSTM с линейной проекцией выхода, RNN с ReLU.
    Вопросы: (а) попадает ли UG в предсказанный интервал; (б) где внутри полосы шириной 0,72 бита лежит
    выход и насколько это зависит от обучения весов; (в) знак UG по одной энтропии кодировщика;
    (г) нарушается ли полоса у модуляторов без ограничения диапазона.
  Эксперимент 2. Зависимость от длины фрагмента T и размерности d: положение выхода LSTM в полосе.
  Эксперимент 3. Масштаб: кодировщик умножается на c > 0. Информация в кодах не меняется, качество
    обнаружения почти не меняется, а H_E и знак UG меняются (предложение о масштабе). Это показывает,
    что знак UG не говорит о функции весов модулятора.

ДАННЫЕ
  Синтетические видеоклипы из изображений CIFAR-10 (скачиваются автоматически, около 170 МБ): каждый клип
  есть медленный дрейф и приближение камеры над одним изображением, T = 15 кадров 224x224. В аномальных
  клипах (половина) с кадра t0 из [4; 10] в кадре появляется и движется посторонний объект, вырезанный
  из изображения другого класса. Обучающие и тестовые клипы строятся из разных изображений.
"""
import argparse
import csv
import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LN2 = math.log(2.0)
BAND = 1.0 / (2.0 * LN2)  # 0,7213 бита

BOUNDED = ["lstm", "gru", "rnn_tanh"]
UNBOUNDED = ["lstm_proj", "rnn_relu"]
KIND_NAMES = {
    "lstm": "LSTM",
    "gru": "GRU",
    "rnn_tanh": "RNN-tanh",
    "lstm_proj": "LSTM + проекция",
    "rnn_relu": "RNN-ReLU",
}


# ----------------------------------------------------------------------------------------------
# энтропия активаций
# ----------------------------------------------------------------------------------------------
def ent_bits(a):
    """Энтропия H_act в битах для каждой строки тензора a формы (N, D); считается в float64."""
    a = a.double()
    lz = torch.logsumexp(a, dim=-1)
    p = torch.softmax(a, dim=-1)
    h = lz - (p * a).sum(dim=-1)
    return (h / LN2).float()


# ----------------------------------------------------------------------------------------------
# синтетические клипы
# ----------------------------------------------------------------------------------------------
IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_cifar(root):
    import torchvision

    ds = torchvision.datasets.CIFAR10(root=root, train=False, download=True)
    imgs = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 255.0  # (10000, 3, 32, 32)
    labels = torch.tensor(ds.targets)
    return imgs, labels


def make_clip(base, patch, anomalous, T, rng, device):
    """Один клип (T, 3, 224, 224), нормированный по статистикам ImageNet."""
    big = F.interpolate(base[None].to(device), size=256, mode="bilinear", align_corners=False)
    big = big.expand(T, -1, -1, -1)
    s0 = rng.uniform(0.75, 0.9)
    s1 = s0 * rng.uniform(0.9, 1.0)  # медленное приближение
    tx0, ty0 = rng.uniform(-0.08, 0.08, size=2)
    vx, vy = rng.uniform(-0.008, 0.008, size=2)
    theta = torch.zeros(T, 2, 3, device=device)
    for t in range(T):
        s = s0 + (s1 - s0) * t / max(T - 1, 1)
        theta[t, 0, 0] = s
        theta[t, 1, 1] = s
        theta[t, 0, 2] = tx0 + vx * t
        theta[t, 1, 2] = ty0 + vy * t
    grid = F.affine_grid(theta, (T, 3, 224, 224), align_corners=False)
    frames = F.grid_sample(big, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    if anomalous:
        size = int(rng.integers(56, 88))
        p = F.interpolate(patch[None].to(device), size=size, mode="bilinear", align_corners=False)[0]
        t0 = int(rng.integers(4, 11))
        x0, y0 = rng.integers(0, 224 - size, size=2)
        dx, dy = rng.integers(-4, 5, size=2)
        for t in range(t0, T):
            x = int(np.clip(x0 + dx * (t - t0), 0, 224 - size))
            y = int(np.clip(y0 + dy * (t - t0), 0, 224 - size))
            frames[t, :, y:y + size, x:x + size] = p
    frames = (frames - IMNET_MEAN.to(device)) / IMNET_STD.to(device)
    return frames


def clip_specs(n, pool, labels, rng):
    """Список (индекс основы, индекс вставки, аномальный ли клип); половина клипов аномальные."""
    specs = []
    idx = rng.permutation(pool)
    for k in range(n):
        b = int(idx[k % len(idx)])
        anomalous = k % 2 == 1
        while True:
            q = int(pool[rng.integers(0, len(pool))])
            if labels[q] != labels[b]:
                break
        specs.append((b, q, anomalous))
    rng.shuffle(specs)
    return specs


# ----------------------------------------------------------------------------------------------
# кодировщики и срезы
# ----------------------------------------------------------------------------------------------
MNV2_CUTS = {"mnv2_b3": 3, "mnv2_b6": 6, "mnv2_b13": 13, "mnv2_b18": 18}
VIT_CUTS = {"vit_l2": 2, "vit_l5": 5, "vit_l8": 8, "vit_l11": 11, "vit_ln": "ln"}
CUT_NAMES = {
    "mnv2_b3": "MobileNetV2, блок 3",
    "mnv2_b6": "MobileNetV2, блок 6",
    "mnv2_b13": "MobileNetV2, блок 13",
    "mnv2_b18": "MobileNetV2, блок 18",
    "vit_l2": "ViT-B/16, блок 2",
    "vit_l5": "ViT-B/16, блок 5",
    "vit_l8": "ViT-B/16, блок 8",
    "vit_l11": "ViT-B/16, блок 11",
    "vit_ln": "ViT-B/16, выход (LayerNorm)",
}


def build_encoders(device):
    import torchvision.models as tvm

    mnv2 = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1).features.eval().to(device)
    vit = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1).eval().to(device)
    return mnv2, vit


@torch.no_grad()
def encode_clip(frames, mnv2, vit, scale_cuts, scales):
    """Для одного клипа: H_E каждого среза, входы модулятора P(z_t) и H_E(c) для срезов эксперимента 3."""
    out_h, out_p, out_hs = {}, {}, {}
    T = frames.shape[0]
    # MobileNetV2: проход по модулям features, P = адаптивный максимум до сетки g x g (размерность около 1200)
    x = frames
    for i, layer in enumerate(mnv2):
        x = layer(x)
        for name, idx in MNV2_CUTS.items():
            if idx == i:
                flat = x.reshape(1, -1)
                out_h[name] = ent_bits(flat).item()
                C = x.shape[1]
                g = max(1, int(math.sqrt(1200 / C)))
                out_p[name] = F.adaptive_max_pool2d(x, g).reshape(T, -1).float().cpu()
                if name in scale_cuts:
                    out_hs[name] = [ent_bits(c * flat).item() for c in scales]
    # ViT-B/16: выходы блоков кодировщика (197 токенов x 768), P = классификационный токен
    feats = {}
    hooks = []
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
        if name in scale_cuts:
            out_hs[name] = [ent_bits(c * flat).item() for c in scales]
    return out_h, out_p, out_hs, None


def extract(specs, imgs, mnv2, vit, T, rng, device, scale_cuts, scales, tag):
    H = {n: [] for n in list(MNV2_CUTS) + list(VIT_CUTS)}
    P = {n: [] for n in H}
    HS = {n: [] for n in scale_cuts}
    Y = []
    t_start = time.time()
    for k, (b, q, anomalous) in enumerate(specs):
        frames = make_clip(imgs[b], imgs[q], anomalous, T, rng, device)
        h, p, hs, _ = encode_clip(frames, mnv2, vit, scale_cuts, scales)
        for n in H:
            H[n].append(h[n])
            P[n].append(p[n])
        for n in HS:
            HS[n].append(hs[n])
        Y.append(1.0 if anomalous else 0.0)
        if (k + 1) % 50 == 0 or k + 1 == len(specs):
            print(f"  {tag}: {k + 1}/{len(specs)} клипов, {time.time() - t_start:.0f} с", flush=True)
    H = {n: np.array(v) for n, v in H.items()}
    P = {n: torch.stack(v) for n, v in P.items()}  # (N, T, p)
    HS = {n: np.array(v) for n, v in HS.items()}  # (N, len(scales))
    return H, P, HS, torch.tensor(Y)


# ----------------------------------------------------------------------------------------------
# модуляторы
# ----------------------------------------------------------------------------------------------
class Modulator(nn.Module):
    def __init__(self, kind, p_in, d):
        super().__init__()
        self.kind = kind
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
        if self.proj is not None:
            h = self.proj(h)
        return h  # (N, T, d): выходы модулятора на всех шагах

    def forward(self, x):
        return self.head(self.seq(x)[:, -1]).squeeze(-1)


def auc(scores, y):
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y.numpy(), scores.numpy()))


def train_mod(mod, Xtr, Ytr, epochs, device, seed):
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(mod.parameters(), lr=1e-3)
    n = Xtr.shape[0]
    mod.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 64):
            b = perm[i:i + 64]
            x = Xtr[b].to(device)
            y = Ytr[b].to(device)
            loss = F.binary_cross_entropy_with_logits(mod(x), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
    mod.eval()
    return mod


@torch.no_grad()
def measure(mod, Xte, Yte, device):
    hs, sc = [], []
    for i in range(0, Xte.shape[0], 64):
        x = Xte[i:i + 64].to(device)
        h = mod.seq(x)
        hs.append(ent_bits(h.reshape(h.shape[0], -1)).cpu())
        sc.append(mod.head(h[:, -1]).squeeze(-1).cpu())
    return torch.cat(hs).numpy(), auc(torch.cat(sc), Yte)


def run_one(kind, state, seed, Xtr, Ytr, Xte, Yte, d, epochs, device):
    torch.manual_seed(1000 * seed + 17)
    mod = Modulator(kind, Xtr.shape[-1], d).to(device)
    if state == "trained":
        train_mod(mod, Xtr, Ytr, epochs, device, seed)
    else:
        mod.eval()
    h_out, a = measure(mod, Xte, Yte, device)
    return h_out, a


# ----------------------------------------------------------------------------------------------
# главный сценарий
# ----------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Эксперимент: энтропия выхода рекуррентного модулятора")
    ap.add_argument("--quick", action="store_true", help="быстрая проверка на малых выборках")
    ap.add_argument("--out", default="entropy_experiment_results")
    ap.add_argument("--data", default="./data")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Устройство:", device)
    T, D_HID = 15, 768
    n_tr, n_te, epochs = (64, 32, 3) if args.quick else (600, 200, 20)
    seeds_random = [0, 1, 2]
    seeds_trained = [0] if args.quick else [0, 1]
    scales = [0.1, 0.3, 1.0, 3.0, 10.0]
    scale_cuts = ["mnv2_b3", "vit_ln"]
    os.makedirs(args.out, exist_ok=True)

    imgs, labels = load_cifar(args.data)
    rng = np.random.default_rng(2026)
    pool_tr = np.arange(0, 5000)
    pool_te = np.arange(5000, 10000)
    specs_tr = clip_specs(n_tr, pool_tr, labels.numpy(), rng)
    specs_te = clip_specs(n_te, pool_te, labels.numpy(), rng)

    mnv2, vit = build_encoders(device)
    print("Извлечение признаков...")
    Htr, Ptr, HStr, Ytr = extract(specs_tr, imgs, mnv2, vit, T, rng, device, scale_cuts, scales, "обучение")
    Hte, Pte, HSte, Yte = extract(specs_te, imgs, mnv2, vit, T, rng, device, scale_cuts, scales, "тест")
    del mnv2, vit
    if device == "cuda":
        torch.cuda.empty_cache()

    log2Td = math.log2(T * D_HID)
    summary = {"T": T, "d": D_HID, "log2_Td": log2Td, "band_bits": BAND, "n_train": n_tr, "n_test": n_te,
               "epochs": epochs, "cuts": {}, "violations_bounded": 0}
    rows = []

    # ---------------- эксперимент 1 ----------------
    print("Эксперимент 1: срезы x модуляторы")
    for cut in list(MNV2_CUTS) + list(VIT_CUTS):
        hE = Hte[cut]
        lo = log2Td - BAND - hE
        hi = log2Td - hE
        cs = {"name": CUT_NAMES[cut], "p_dim": int(Pte[cut].shape[-1]),
              "H_E_mean": float(hE.mean()), "H_E_sd": float(hE.std()),
              "interval_mean": [float(lo.mean()), float(hi.mean())],
              "sign_predicted": ("+" if hE.max() < log2Td - BAND else "-" if hE.min() > log2Td else "?"),
              "runs": {}}
        for kind in BOUNDED + UNBOUNDED:
            for state, seeds in (("random", seeds_random), ("trained", seeds_trained)):
                for seed in seeds:
                    h_out, a = run_one(kind, state, seed, Ptr[cut], Ytr, Pte[cut], Yte, D_HID, epochs, device)
                    ug = h_out - hE
                    delta = log2Td - h_out
                    inside = float(np.mean((ug >= lo - 1e-4) & (ug <= hi + 1e-4)))
                    if kind in BOUNDED:
                        summary["violations_bounded"] += int(np.sum((delta < -1e-4) | (delta > BAND + 1e-4)))
                    key = f"{kind}/{state}"
                    r = cs["runs"].setdefault(key, {"UG": [], "delta_mean": [], "delta_max": [], "inside": [],
                                                     "auc": []})
                    r["UG"].append(float(ug.mean()))
                    r["delta_mean"].append(float(delta.mean()))
                    r["delta_max"].append(float(delta.max()))
                    r["inside"].append(inside)
                    r["auc"].append(a)
                    rows.append({"cut": cut, "kind": kind, "state": state, "seed": seed,
                                 "H_E": round(float(hE.mean()), 4), "H_out": round(float(h_out.mean()), 4),
                                 "UG": round(float(ug.mean()), 4), "UG_sd": round(float(ug.std()), 4),
                                 "delta_mean": round(float(delta.mean()), 4),
                                 "delta_max": round(float(delta.max()), 4),
                                 "share_inside_interval": round(inside, 4), "auc": round(a, 4)})
        summary["cuts"][cut] = cs
        lstm_r = cs["runs"]["lstm/random"]["UG"]
        lstm_t = cs["runs"]["lstm/trained"]["UG"]
        print(f"  {CUT_NAMES[cut]}: H_E = {cs['H_E_mean']:.2f} бит, интервал UG "
              f"[{cs['interval_mean'][0]:.2f}; {cs['interval_mean'][1]:.2f}], "
              f"UG LSTM случ. {np.mean(lstm_r):+.2f}, обуч. {np.mean(lstm_t):+.2f}, "
              f"AUC обуч. {np.mean(cs['runs']['lstm/trained']['auc']):.3f}", flush=True)
    write_csv(os.path.join(args.out, "main_runs.csv"), rows)

    # ---------------- эксперимент 2 ----------------
    print("Эксперимент 2: длина фрагмента T и размерность d (LSTM, срез ViT LayerNorm)")
    td_rows = []
    cut = "vit_ln"
    for Tk in ([5, 15] if args.quick else [5, 10, 15]):
        for dk in ([64, 768] if args.quick else [64, 256, 768]):
            for state, seeds in (("random", seeds_random), ("trained", seeds_trained)):
                for seed in seeds:
                    h_out, a = run_one("lstm", state, seed, Ptr[cut][:, :Tk], Ytr, Pte[cut][:, :Tk], Yte, dk,
                                       epochs, device)
                    delta = math.log2(Tk * dk) - h_out
                    td_rows.append({"T": Tk, "d": dk, "state": state, "seed": seed,
                                    "delta_mean": round(float(delta.mean()), 4),
                                    "delta_min": round(float(delta.min()), 4),
                                    "delta_max": round(float(delta.max()), 4), "auc": round(a, 4)})
    write_csv(os.path.join(args.out, "td_runs.csv"), td_rows)

    # ---------------- эксперимент 3 ----------------
    print("Эксперимент 3: масштаб активаций кодировщика")
    sc_rows = []
    for cut in scale_cuts:
        for j, c in enumerate(scales):
            hE = HSte[cut][:, j]
            for state, seeds in (("random", [0]), ("trained", seeds_trained)):
                for seed in seeds:
                    h_out, a = run_one("lstm", state, seed, c * Ptr[cut], Ytr, c * Pte[cut], Yte, D_HID, epochs,
                                       device)
                    ug = h_out - hE
                    sc_rows.append({"cut": cut, "c": c, "state": state, "seed": seed,
                                    "H_E": round(float(hE.mean()), 4), "UG": round(float(ug.mean()), 4),
                                    "sign": "+" if ug.mean() > 0 else "-", "auc": round(a, 4)})
            print(f"  {CUT_NAMES[cut]}, c = {c}: H_E = {hE.mean():.2f} бит", flush=True)
    write_csv(os.path.join(args.out, "scale_runs.csv"), sc_rows)

    # ---------------- выводы ----------------
    for cut, cs in summary["cuts"].items():
        for key, r in cs["runs"].items():
            for k in list(r):
                r[k + "_mean"] = float(np.mean(r[k]))
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    write_table(os.path.join(args.out, "table_main.tex"), summary)
    make_figure(os.path.join(args.out, "entropy_experiment.png"), summary, rows, td_rows, sc_rows, log2Td)

    print()
    print("Нарушений полосы у ограниченных модуляторов (должно быть 0):", summary["violations_bounded"])
    shutil.make_archive(args.out, "zip", args.out)
    print(f"Готово. Результаты: {args.out}/ и {args.out}.zip")


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(x, sign=False):
    s = f"{x:+.2f}" if sign else f"{x:.2f}"
    return "$" + s.replace(".", "{,}") + "$"


def write_table(path, summary):
    lines = [
        "% Таблица эксперимента 1: срез, H_E, интервал UG, UG для LSTM со случайными и обученными весами,",
        "% положение выхода в полосе delta = log2(Td) - H_act(h) (среднее по обученным), AUC обученного LSTM.",
        "\\begin{tabular}{|l|c|c|c|c|c|c|}",
        "\\hline",
        "Срез & $H_E$, бит & Интервал $\\mathrm{UG}$ & $\\mathrm{UG}$, случ. & $\\mathrm{UG}$, обуч. & $\\delta$, обуч. & AUC \\\\",
        "\\hline",
    ]
    for cut, cs in summary["cuts"].items():
        r = cs["runs"]["lstm/random"]
        t = cs["runs"]["lstm/trained"]
        lo, hi = cs["interval_mean"]
        lines.append(f"{cs['name']} & {fmt(cs['H_E_mean'])} & $[{lo:+.2f};\\,{hi:+.2f}]$".replace(".", "{,}")
                     + f" & {fmt(r['UG_mean'], True)} & {fmt(t['UG_mean'], True)} & {fmt(t['delta_mean_mean'])}"
                     + f" & {fmt(t['auc_mean'])} \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_figure(path, summary, rows, td_rows, sc_rows, log2Td):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    # (а) UG против H_E: полоса предсказания и точки LSTM
    xs = np.linspace(0, 23, 200)
    ax[0].fill_between(xs, log2Td - BAND - xs, log2Td - xs, color="0.8", label="предсказанный интервал")
    ax[0].axhline(0, color="k", lw=0.6)
    for cut, cs in summary["cuts"].items():
        col = "tab:blue" if cut.startswith("mnv2") else "tab:red"
        ax[0].plot(cs["H_E_mean"], cs["runs"]["lstm/random"]["UG_mean"], "o", mfc="none", color=col)
        ax[0].plot(cs["H_E_mean"], cs["runs"]["lstm/trained"]["UG_mean"], "o", color=col)
    ax[0].plot([], [], "o", color="tab:blue", label="MobileNetV2")
    ax[0].plot([], [], "o", color="tab:red", label="ViT-B/16")
    ax[0].plot([], [], "o", mfc="none", color="k", label="случайные веса")
    ax[0].set_xlabel("$H_E$, бит")
    ax[0].set_ylabel("UG, бит")
    ax[0].set_title("(а) LSTM: UG и энтропия кодировщика")
    ax[0].legend(fontsize=8)
    # (б) положение выхода в полосе по видам модуляторов
    kinds = BOUNDED + UNBOUNDED
    data, labels_ = [], []
    for kind in kinds:
        for state in ("random", "trained"):
            data.append([r["delta_mean"] for r in rows if r["kind"] == kind and r["state"] == state])
            labels_.append(KIND_NAMES[kind] + ("\nслуч." if state == "random" else "\nобуч."))
    ax[1].boxplot(data)
    ax[1].set_xticks(range(1, len(labels_) + 1))
    ax[1].set_xticklabels(labels_, fontsize=7, rotation=60)
    ax[1].axhline(BAND, color="tab:green", ls="--", label="0,72 бита")
    ax[1].axhline(0, color="k", lw=0.6)
    ax[1].set_yscale("symlog", linthresh=1.0)
    ax[1].set_ylabel("$\\log_2(Td) - H_{act}(h)$, бит")
    ax[1].set_title("(б) Положение выхода относительно полосы")
    ax[1].legend(fontsize=8)
    # (в) масштаб
    for cut, col in (("mnv2_b3", "tab:blue"), ("vit_ln", "tab:red")):
        rr = [r for r in sc_rows if r["cut"] == cut and r["state"] == "trained"]
        cs_ = sorted(set(r["c"] for r in rr))
        ug = [np.mean([r["UG"] for r in rr if r["c"] == c]) for c in cs_]
        ax[2].plot(cs_, ug, "o-", color=col, label=CUT_NAMES[cut])
    ax[2].axhline(0, color="k", lw=0.6)
    ax[2].set_xscale("log")
    ax[2].set_xlabel("множитель масштаба c")
    ax[2].set_ylabel("UG, бит (обученный LSTM)")
    ax[2].set_title("(в) Масштаб кодировщика и знак UG")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


if __name__ == "__main__":
    main()
