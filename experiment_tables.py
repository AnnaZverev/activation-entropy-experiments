"""Deterministic tables for the T4 experiments. Entry point: verify.py."""
import csv
import io
import math
from decimal import Decimal, ROUND_HALF_EVEN
from statistics import mean
from typing import NamedTuple

RATIO = 2 / (-math.expm1(-2))
BAND = (RATIO - 1 - math.log(RATIO)) / math.log(2)
SCALES = (0.1, 0.3, 1, 3, 10)
VIDEO_CUTS = ("mnv2_b3", "vit_l11", "vit_ln")
CIFAR_CUTS = ("mnv2_b3", "vit_ln")
CUTS = ("mnv2_b3", "mnv2_b6", "mnv2_b13", "mnv2_b18",
        "vit_l2", "vit_l5", "vit_l8", "vit_l11", "vit_ln")
MODELS = {
    "lstm": "LSTM",
    "gru": "GRU",
    "rnn_tanh": "RNN с tanh",
    "lstm_proj": "LSTM с проекцией",
    "rnn_relu": "RNN с ReLU",
}
STATES = {"random": "случайные", "trained": "обученные"}


class Measurement(NamedTuple):
    he: float
    ug: float
    auc: float


def trained_lstm(item):
    run = item["runs"]["lstm/trained"]
    return Measurement(item["H_E_mean"], mean(run["UG"]), mean(run["auc"]))


def scale_means(info, scale, cuts):
    """Use full precision at c=1 only after checking the matching CSV entries."""
    result = {}
    for cut in cuts:
        for c in SCALES:
            pair = [x for x in scale if x["cut"] == cut and float(x["c"]) == c
                    and x["state"] == "trained"]
            if sorted(x["seed"] for x in pair) != ["0", "1"]:
                raise ValueError(f"Missing or duplicate scale run: {cut}, c={c}")
            if c == 1:
                result[cut, c] = trained_lstm(info["cuts"][cut])
            else:
                result[cut, c] = Measurement(*(float(mean(Decimal(x[k]) for x in pair))
                                               for k in ("H_E", "UG", "auc")))
    return result


def model_rows(info):
    """One observation per (cut, seed). A run can contribute at most one exit."""
    for kind in MODELS:
        for state in STATES:
            runs = [info["cuts"][cut]["runs"][f"{kind}/{state}"] for cut in CUTS]
            means = [v for run in runs for v in run["delta_mean"]]
            maxima = [v for run in runs for v in run["delta_max"]]
            outside = sum(v >= BAND for v in maxima)
            auc = mean(v for run in runs for v in run["auc"]) if state == "trained" else None
            shares = [v for run in runs for v in run["inside"]]
            yield (kind, state, min(means), max(means), max(maxima), outside, len(maxima), auc,
                   min(shares), max(shares))


def cut_rows(info):
    limit = math.log2(info["T"] * info["d"])
    for cut in CUTS:
        item = info["cuts"][cut]
        he, ug, auc = trained_lstm(item)
        hi = limit - he
        yield cut, he, hi - BAND, hi, mean(item["runs"]["lstm/random"]["UG"]), ug, auc


def video_scale_rows(scales):
    for ds in ("ped2", "avenue"):
        for cut in VIDEO_CUTS:
            series = [scales[ds][cut, c] for c in SCALES]
            auc = [v.auc for v in series]
            yield (ds, cut, *(v.ug for v in series), min(auc), max(auc))


def csv_value(x):
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.12f}".rstrip("0").rstrip(".")
    return str(x)


def number(x, places=2):
    if x is None:
        return ""
    unit = Decimal(1).scaleb(-places)
    return str(Decimal(csv_value(x)).quantize(unit, rounding=ROUND_HALF_EVEN)).replace(".", ",")


def markdown_row(fields):
    return "| " + " | ".join(fields) + " |"


def render_tables(summaries, scales):
    """Produce the CSV files and their human-readable view from the same rows."""
    files = {}
    doc = [
        "# Энтропия активаций. Таблицы 2–6",
        "",
        "Все таблицы построены по [измерениям на Tesla T4 от 14 декабря 2026 года](../results/) без повторного обучения. "
        "Проверка из корня репозитория выполняется командой `python verify.py`. "
        "Для повторного создания файлов используйте `python verify.py --write-tables`.",
        "",
        "Энтропии и их разности указаны в битах. Во всех пяти таблицах T = 15 и d = 768. "
        "UG = H_out − H_E, δ = log₂(Td) − H_out. Используется граница "
        f"B = κ(2)/ln 2 ≈ {number(BAND, 8)} бита. Сравнения выполняются до округления.",
        "",
        "Основные измерения взяты из `summary.json`. При c = 1 скрипт сверяет каждую "
        "инициализацию с обеими сериями CSV и использует более точные значения JSON. "
        "При прочих c доступны только `scale_runs.csv` с четырьмя знаками после запятой. "
        "В итоговых CSV сохраняется до 12 знаков. Если значение оказывается точно посередине, "
        "последнюю цифру выбирают четной. AUC приведена с четырьмя знаками. "
        "[Рисунки и координаты](../figures/README.md) построены по тем же данным.",
    ]
    cifar = summaries["cifar10"]
    labels = {c: cifar["cuts"][c]["name"].replace("выход (LayerNorm)", "LayerNorm") for c in CUTS}

    def add(n, title, note, columns, headers, rows, display):
        filename = f"table_{n}.csv"
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(columns)
        doc.extend(["", f"## Таблица {n}. {title}", "", note, "",
                    f"[Открыть CSV]({filename})", "", markdown_row(headers),
                    markdown_row(["---"] + ["---:"] * (len(headers) - 1))])
        for row in rows:
            writer.writerow(map(csv_value, row))
            doc.append(markdown_row(display(*row)))
        files[filename] = buf.getvalue()

    def model_line(kind, state, lo, hi, maximum, outside, count, auc, low, high):
        shares = number(low, 3) if low == high else f"{number(low, 3)}–{number(high, 3)}"
        return [MODELS[kind], STATES[state], f"{number(lo, 5)}–{number(hi, 5)}",
                number(maximum, 5), f"{outside} из {count}", shares, number(auc, 4)]

    add(2, "Модуляторы на синтетических клипах CIFAR-10",
        "Для каждого запуска усредняли δ по 200 проверочным клипам. Показаны диапазон этих "
        "средних, максимум по всем клипам и запускам и средняя AUC обученных моделей. "
        "**Выход за границу** засчитывается один раз за запуск, если хотя бы на одном "
        "клипе δ ≥ B. Знаменатель равен числу сочетаний среза и инициализации. "
        "Столбец «Доля внутри» показывает минимум и максимум доли клипов с 0 ≤ δ < B по запускам. "
        "У обученной RNN с ReLU в каждом из 18 запусков нашелся хотя бы один клип с δ ≥ B. "
        "При этом в одном из запусков внутри интервала остались 146 из 200 клипов.",
        ["kind", "state", "delta_mean_min", "delta_mean_max", "delta_max",
         "runs_outside", "runs_total", "auc_mean", "share_inside_min", "share_inside_max"],
        ["Модулятор", "Веса", "Диапазон средних δ", "Максимум δ", "Запуски с δ ≥ B", "Доля внутри", "AUC"],
        model_rows(cifar), model_line)

    add(3, "Срезы кодировщиков и LSTM на CIFAR-10",
        "Интервал для среднего UG имеет открытую левую и закрытую правую границы. "
        "Обе границы вычислены по среднему H_E и округлены для отображения. "
        "UG усреднено по трем инициализациям при случайных весах и по двум после обучения.",
        ["cut", "H_E", "lower_open", "upper_closed", "UG_random", "UG_trained", "auc_trained"],
        ["Срез", "H_E", "Интервал UG", "UG, случ.", "UG, обуч.", "AUC"],
        cut_rows(cifar),
        lambda c, he, lo, hi, rnd, ug, auc: [
            labels[c], number(he), f"({number(lo)}; {number(hi)}]", number(rnd), number(ug), number(auc, 4)])

    def metrics(values):
        return [number(v, 4 if i % 3 == 2 else 2) for i, v in enumerate(values)]

    fields = ("H_E", "UG", "auc")
    add(4, "Масштаб активаций и LSTM на CIFAR-10",
        "Первые три показателя относятся к блоку 3 MobileNetV2, следующие три к выходу ViT-B/16 после LayerNorm. "
        "Для каждого множителя c модулятор обучался заново. Приведены средние двух обучений.",
        ["c"] + [f"{cut}_{k}" for cut in CIFAR_CUTS for k in fields],
        ["c", "MobileNetV2 H_E", "UG", "AUC", "ViT H_E", "UG", "AUC"],
        ((c, *(v for cut in CIFAR_CUTS for v in scales["cifar10"][cut, c])) for c in SCALES),
        lambda c, *vs: [str(c).replace(".", ","), *metrics(vs)])

    add(5, "LSTM на UCSD Ped2 и CUHK Avenue",
        "Средние значения для обученной LSTM при исходном масштабе. "
        "Использовано [собственное разбиение видео](../PROTOCOL.md) для обучения с учителем.",
        ["cut"] + [f"{ds}_{k}" for ds in ("ped2", "avenue") for k in fields],
        ["Срез", "Ped2 H_E", "UG", "AUC", "Avenue H_E", "UG", "AUC"],
        ((c, *trained_lstm(summaries["ped2"]["cuts"][c]),
          *trained_lstm(summaries["avenue"]["cuts"][c])) for c in CUTS),
        lambda c, *vs: [labels[c], *metrics(vs)])

    add(6, "Масштаб активаций на реальных видео",
        "В пяти столбцах приведено среднее UG обученной LSTM для каждого c. "
        "Диапазон AUC образуют минимум и максимум пяти средних по двум инициализациям.",
        ["dataset", "cut"] + [f"UG_c_{c}" for c in SCALES] + ["auc_min", "auc_max"],
        ["Набор", "Срез"] + [f"c = {c}".replace(".", ",") for c in SCALES] + ["AUC"],
        video_scale_rows(scales),
        lambda ds, c, *vs: [ds.capitalize(), labels[c], *(number(v) for v in vs[:-2]),
                            f"{number(vs[-2], 4)}–{number(vs[-1], 4)}"])

    files["README.md"] = "\n".join(doc) + "\n"
    return files


def figure_coordinates(info, scale):
    """Compute x before rounding the encoder entropies for display."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["source", "series", "case", "T", "d", "H_E", "x", "UG"])
    limit = math.log2(info["T"] * info["d"])
    for cut, he, _, _, _, ug, _ in cut_rows(info):
        series = "MobileNetV2" if cut.startswith("mnv2") else "ViT-B/16"
        writer.writerow(["cifar10", series, cut, info["T"], info["d"],
                         csv_value(he), csv_value(he - limit), csv_value(ug)])
    other = io.StringIO()
    writer = csv.writer(other, lineterminator="\n")
    writer.writerow(["cut", "c", "UG"])
    for cut in CIFAR_CUTS:
        for c in SCALES:
            writer.writerow([cut, c, csv_value(scale[cut, c].ug)])
    return {"figure_2.csv": buf.getvalue(), "figure_3.csv": other.getvalue()}
