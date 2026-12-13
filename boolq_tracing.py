"""Causal Tracing na BoolQ (część I, punkt 3): gpt2-xl i utahnlp/boolq_gpt2-xl_seed-1.

Oba modele to ten sam ``GPT2Model``; różnią się tylko funkcją odczytu o kolumnach
``[No, Yes]``. Interwencje pyvene wykonuje moduł ``causal_tracing`` z punktu 2.
"""
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from plotnine import (
    aes, element_blank, element_text, facet_grid, facet_wrap, geom_col, geom_tile, ggplot,
    labs, position_dodge, scale_fill_gradient2, scale_fill_manual, scale_x_continuous,
    scale_y_reverse, theme, theme_minimal,
)
from transformers import AutoTokenizer, GPT2ForSequenceClassification, GPT2Model

import causal_tracing as ct

CLF_NAME = "utahnlp/boolq_gpt2-xl_seed-1"
BASE_NAME = "gpt2-xl"
MODEL_KEYS = ("boolq", "base")
MODEL_LABELS = {"boolq": "boolq_gpt2-xl", "base": "gpt2-xl"}
NO, YES = 0, 1  # kolumny funkcji odczytu
N_SAMPLES, SEED = 10, 1

SUBJECT_ROLES = (
    "podmiot w pytaniu: wcześniejsze",
    "podmiot w pytaniu: ostatni token",
    "podmiot w pasażu",
)
ROLES = SUBJECT_ROLES + (
    "reszta pytania", "reszta pasażu (blok)", "reszta promptu", "ostatni token",
)

# ----------------------------------------------------------------- formaty wejścia
# Format to lista segmentów (rola, tekst); tokeny segmentów są sklejane.

CLF_FORMATS = {
    "pair_qp": lambda q, p: [("question", q), ("passage", p)],
    "pair_pq": lambda q, p: [("passage", p), ("question", q)],
    "labelled": lambda q, p: [("other", "question:"), ("question", " " + q),
                              ("other", " passage:"), ("passage", " " + p)],
    "pq_mark": lambda q, p: [("passage", p), ("question", " " + q + "?")],
}


def _qa(q, p, suffix=""):
    return [("passage", p), ("other", "\nQuestion:"), ("question", " " + q + "?"),
            ("other", suffix + "\nAnswer:")]


def base_formats(demos=()):
    """Prompty dla gpt2-xl. ``demos``: krótkie przykłady (pytanie, pasaż, odpowiedź)."""
    formats = {
        "qa": lambda q, p: _qa(q, p),
        "yesno": lambda q, p: _qa(q, p, " Answer yes or no."),
        # ta sama kolejność (pytanie, potem pasaż) co w wejściu klasyfikatora
        "question_first": lambda q, p: [("other", "Question:"), ("question", " " + q + "?"),
                                        ("other", "\n"), ("passage", p), ("other", "\nAnswer:")],
        "no_passage": lambda q, p: [("other", "Question:"), ("question", " " + q + "?"),
                                    ("other", "\nAnswer:")],
    }
    if demos:
        shots = "".join(f"{d['passage']}\nQuestion: {d['question']}?\nAnswer: "
                        f"{'Yes' if d['answer'] else 'No'}\n\n" for d in demos)
        formats["fewshot"] = lambda q, p: [("other", shots)] + _qa(q, p)
    return formats


# --------------------------------------------------------------------------- modele

@dataclass
class Backend:
    key: str
    name: str
    model: object      # GPT2Model, na którym działają interwencje
    tokenizer: object
    readout: object    # hidden -> (batch, 2) = [P(No), P(Yes)]
    device: str
    loading_info: dict


# Logity liczone są w float32: w fp16 mają krok ~0.01, co przekłada się na błąd P rzędu 0.003.

def classifier_readout(score):
    """Głowa klasyfikatora czyta ostatni token (bez paddingu); etykiety {0: False, 1: True}."""
    def readout(hidden):
        bias = None if score.bias is None else score.bias.float()
        logits = torch.nn.functional.linear(hidden[:, -1, :].float(), score.weight.float(), bias)
        return torch.softmax(logits, dim=-1)
    return readout


def lm_readout(model, tokenizer, chunk=8192):
    """P(" No") + P(" no") oraz P(" Yes") + P(" yes") jako następny token."""
    groups = [[tokenizer.encode(w)[0] for w in words]
              for words in ((" No", " no"), (" Yes", " yes"))]

    def readout(hidden):
        last = hidden[:, -1, :].float()
        # słownik w kawałkach, żeby nie trzymać drugiej kopii embeddingów w float32
        logits = torch.cat([last @ part.float().T for part in model.wte.weight.split(chunk)], dim=-1)
        probs = torch.softmax(logits, dim=-1)
        return torch.stack([probs[:, ids].sum(-1) for ids in groups], dim=-1)
    return readout


def load_backend(key, device=None, dtype=None):
    """Ładuje jeden model (na 8 GB GPU trzymamy w pamięci tylko jeden naraz)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.float16 if device.startswith("cuda") else torch.float32)
    kwargs = dict(dtype=dtype, attn_implementation="eager", output_loading_info=True)
    name = {"boolq": CLF_NAME, "base": BASE_NAME}[key]
    tokenizer = AutoTokenizer.from_pretrained(name)
    if key == "boolq":
        full, info = GPT2ForSequenceClassification.from_pretrained(name, **kwargs)
        full = full.to(device).eval()
        model, readout = full.transformer, classifier_readout(full.score)
    else:
        model, info = GPT2Model.from_pretrained(name, **kwargs)
        model = model.to(device).eval()
        readout = lm_readout(model, tokenizer)
    model.config.use_cache = False  # bez cache kluczy/wartości: mniej pamięci
    info = {k: sorted(map(str, v)) for k, v in info.items()}
    return Backend(key, name, model, tokenizer, readout, device, info)


# --------------------------------------------------------------------------- wejście

@dataclass
class Built:
    input_ids: torch.Tensor  # (1, L)
    tokens: list
    roles: list              # rola segmentu, z którego pochodzi token
    segment_index: list
    offsets: list            # (początek, koniec) w tekście segmentu
    segments: list


def build_input(tokenizer, segments, max_len=1024, device="cpu"):
    """Tokenizuje segmenty osobno i skleja; nadmiar ponad ``max_len`` ucina z pasażu."""
    encoded = [tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
               for _, text in segments]
    overflow = max(0, sum(len(e["input_ids"]) for e in encoded) - max_len)
    ids, roles, segment_index, offsets = [], [], [], []
    for k, ((role, _), enc) in enumerate(zip(segments, encoded)):
        seg_ids, seg_offsets = enc["input_ids"], enc["offset_mapping"]
        if role == "passage" and overflow:
            keep = max(0, len(seg_ids) - overflow)
            seg_ids, seg_offsets = seg_ids[:keep], seg_offsets[:keep]
        ids += seg_ids
        offsets += list(seg_offsets)
        roles += [role] * len(seg_ids)
        segment_index += [k] * len(seg_ids)
    return Built(
        input_ids=torch.tensor([ids], device=device),
        tokens=[tokenizer.decode([i]).strip() or "·" for i in ids],
        roles=roles,
        segment_index=segment_index,
        offsets=offsets,
        segments=list(segments),
    )


def find_noise_positions(built, noise, scope=("question", "passage")):
    """Pozycje do zaszumienia.

    ``noise``: frazy (wszystkie wystąpienia w segmentach ze ``scope``, całe słowa,
    bez rozróżniania wielkości liter) i/lub gotowe indeksy tokenów.
    """
    positions = set()
    for item in noise:
        if isinstance(item, (int, np.integer)):
            if not 0 <= item < len(built.tokens):
                raise ValueError(f"Indeks {item} poza wejściem o długości {len(built.tokens)}")
            positions.add(int(item))
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(item)}(?!\w)", re.IGNORECASE)
        found = False
        for k, (role, text) in enumerate(built.segments):
            if role not in scope:
                continue
            spans = [m.span() for m in pattern.finditer(text)]
            for i, (seg, (a, b)) in enumerate(zip(built.segment_index, built.offsets)):
                if seg != k:
                    continue
                while a < b and text[a].isspace():  # token GPT-2 niesie spację przed słowem
                    a += 1
                if any(a < end and b > start for start, end in spans):
                    positions.add(i)
                    found = True
        if not found:
            raise ValueError(f"Frazy {item!r} nie ma w segmentach {scope}")
    return sorted(positions)


def _single_role(built, i, noised):
    if i in noised:
        if built.roles[i] == "question":
            last = i + 1 not in noised
            return SUBJECT_ROLES[1] if last else SUBJECT_ROLES[0]
        return "podmiot w pasażu" if built.roles[i] == "passage" else "reszta promptu"
    if i == len(built.tokens) - 1:
        return "ostatni token"
    return "reszta pytania" if built.roles[i] == "question" else "reszta promptu"


def make_rows(built, noise_pos, n_blocks=5):
    """Wiersze mapy: pojedynczo tokeny zaszumione, pytanie i ostatni token;
    reszta w ok. ``n_blocks`` ciągłych blokach przywracanych razem."""
    length = len(built.tokens)
    noised = set(noise_pos)
    single = noised | {length - 1} | {i for i, r in enumerate(built.roles) if r == "question"}
    rest = [i for i in range(length) if i not in single]
    size = max(1, math.ceil(len(rest) / n_blocks))
    blocks = []
    for i in rest:
        if (blocks and blocks[-1][-1] == i - 1 and built.roles[i - 1] == built.roles[i]
                and len(blocks[-1]) < size):
            blocks[-1].append(i)
        else:
            blocks.append([i])
    rows = [{"positions": [i], "role": _single_role(built, i, noised),
             "label": f"{i} {built.tokens[i]}{'*' if i in noised else ''}"}
            for i in sorted(single)]
    for block in blocks:
        passage = built.roles[block[0]] == "passage"
        rows.append({"positions": block,
                     "role": "reszta pasażu (blok)" if passage else "reszta promptu",
                     "label": f"[{block[0]}–{block[-1]}] {'pasaż' if passage else 'prompt'}"})
    return sorted(rows, key=lambda row: row["positions"][0])


@dataclass
class Run:
    """Jeden przykład przygotowany dla jednego modelu."""
    built: Built
    enc: ct.Encoded
    rows: list


def prepare(backend, question, passage, fmt, noise, scope=("question", "passage"),
            key="custom", n_blocks=5):
    """Dowolny przykład -> wejście, pozycje do zaszumienia i wiersze mapy."""
    built = build_input(backend.tokenizer, fmt(question, passage), 1024, backend.device)
    positions = find_noise_positions(built, noise, scope)
    enc = ct.Encoded(ct.Example(key, "", "", "", ""), {"input_ids": built.input_ids},
                     built.tokens, positions, [NO, YES])
    return Run(built, enc, make_rows(built, positions, n_blocks))


# ------------------------------------------------------------------------ obliczenia

def probabilities(backend, run, n_samples=N_SAMPLES, seed=SEED, noise_level=ct.NOISE_LEVEL):
    """P(No) i P(Yes) w przebiegu czystym i zaszumionym (średnia po próbkach)."""
    # Przebieg czysty to szum o poziomie 0 w tym samym batchu: w fp16 wynik zależy
    # lekko od rozmiaru batcha, a wszystkie trzy przebiegi mają być porównywalne.
    clean = ct.corrupted_probs(backend.model, run.enc, n_samples=n_samples, seed=seed,
                               noise_level=0.0, readout=backend.readout).mean(0).cpu()
    noisy = ct.corrupted_probs(backend.model, run.enc, n_samples=n_samples, seed=seed,
                               noise_level=noise_level, readout=backend.readout).mean(0).cpu()
    return {"p_no_clean": clean[NO].item(), "p_yes_clean": clean[YES].item(),
            "p_no_corr": noisy[NO].item(), "p_yes_corr": noisy[YES].item()}


def gold_share(p_no, p_yes, gold):
    """P(poprawnej odpowiedzi) wśród {Yes, No}."""
    return (p_yes if gold else p_no) / (p_no + p_yes)


def trace_rows(backend, run, stream, n_samples=N_SAMPLES, seed=SEED,
               noise_level=ct.NOISE_LEVEL, window=None, reuse_clean=True):
    """Mapa warstwa x wiersz: P(No), P(Yes) po przywróceniu (średnia po próbkach)."""
    model, readout, enc = backend.model, backend.readout, run.enc
    kwargs = dict(n_samples=n_samples, seed=seed, noise_level=noise_level, readout=readout)
    corrupted = ct.corrupted_probs(model, enc, **kwargs).mean(0).cpu()
    cache = ct.collect_clean(model, enc, stream, n_samples) if reuse_clean else None
    first_noised = min(enc.subj_pos)
    records = []
    for layer in range(model.config.n_layer):
        for r, row in enumerate(run.rows):
            if max(row["positions"]) < first_noised:
                probs = corrupted  # model autoregresywny: tam szum niczego nie zmienił
            else:
                probs = ct.restored_probs(model, enc, stream, layer, row["positions"],
                                          window=window, clean_cache=cache,
                                          **kwargs).mean(0).cpu()
            records.append((layer, r, probs[NO].item(), probs[YES].item()))
    return pd.DataFrame(records, columns=["layer", "row", "p_no", "p_yes"])


def cached_trace(backend, run, stream, out_dir, tag, n_samples=N_SAMPLES, seed=SEED,
                 noise_level=ct.NOISE_LEVEL):
    """``trace_rows`` z zapisem CSV; plik jest używany ponownie tylko przy zgodnych parametrach."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{tag}_{stream}.csv"
    meta_path = csv_path.with_suffix(".json")
    meta = {
        "model": backend.name,
        "dtype": str(next(backend.model.parameters()).dtype),
        "input_ids": run.built.input_ids[0].tolist(),
        "noised": run.enc.subj_pos,
        "rows": [row["positions"] for row in run.rows],
        "window": ct.WINDOWS[stream],
        "n_samples": n_samples,
        "seed": seed,
        "noise_level": noise_level,
    }
    if (csv_path.exists() and meta_path.exists()
            and json.loads(meta_path.read_text(encoding="utf-8")) == meta):
        return pd.read_csv(csv_path)
    df = trace_rows(backend, run, stream, n_samples=n_samples, seed=seed, noise_level=noise_level)
    tmp = csv_path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(csv_path)  # przerwanie w trakcie nie zostawi połowy pliku
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return df


def trace_example(backend, question, passage, noise, fmt, out_dir, tag,
                  scope=("question", "passage"), streams=ct.STREAMS, **kwargs):
    """Punkt 3a/3b: dowolny przykład, wybrane tokeny szumu, P(Yes) i P(No) w każdej komórce."""
    run = prepare(backend, question, passage, fmt, noise, scope, key=tag)
    probs = probabilities(backend, run)
    traces = {s: cached_trace(backend, run, s, out_dir, tag, **kwargs) for s in streams}
    return run, probs, traces


# --------------------------------------------------------------- bramka i przesiew

@torch.no_grad()
def predict(backend, items, fmt, max_len=512):
    """Tensor (liczba przykładów, 2): P(No), P(Yes). Po jednym przykładzie, bez paddingu."""
    out = []
    for item in items:
        built = build_input(backend.tokenizer, fmt(item["question"], item["passage"]),
                            max_len, backend.device)
        hidden = backend.model(input_ids=built.input_ids).last_hidden_state
        out.append(backend.readout(hidden)[0].cpu())
    return torch.stack(out)


def accuracy(probs, answers):
    predicted = (probs[:, YES] > probs[:, NO]).numpy()
    answers = np.asarray(answers, dtype=bool)
    return {
        "accuracy": float((predicted == answers).mean()),
        "recall_yes": float(predicted[answers].mean()),
        "recall_no": float((~predicted[~answers]).mean()),
        "share_pred_yes": float(predicted.mean()),
    }


_STOP = set("is are was were do does did can could has have had will would should the a an of "
            "in on at to and or there it its be been any you your for from by with same as than "
            "that this first new one all ever still only".split())


def guess_entities(question, passage):
    """Kandydaci na podmiot: fragmenty pytania, które w pasażu są pisane wielką literą."""
    words = re.findall(r"[\w'’.-]+", question)
    for n in range(4, 0, -1):
        found = []
        for i in range(len(words) - n + 1):
            gram = words[i:i + n]
            if gram[0].lower() in _STOP or gram[-1].lower() in _STOP:
                continue
            phrase = " ".join(gram)
            for m in re.finditer(rf"(?<!\w){re.escape(phrase)}(?!\w)", passage, re.IGNORECASE):
                capitals = sum(w[0].isupper() for w in m.group(0).split())
                before = passage[:m.start()].rstrip()
                sentence_start = not before or before.endswith((".", "?", "!"))
                if capitals and (not sentence_start or capitals > 1):
                    found.append(phrase)
                    break
        if found:
            return found
    return []


# ------------------------------------------------------------------- analiza wyników

def add_effects(df, probs, gold):
    """Kolumny: effect = IE dla P(poprawnej wśród Yes/No)."""
    base = gold_share(probs["p_no_corr"], probs["p_yes_corr"], gold)
    return df.assign(effect=gold_share(df["p_no"], df["p_yes"], gold) - base)


def total_effect(probs, gold):
    return (gold_share(probs["p_no_clean"], probs["p_yes_clean"], gold)
            - gold_share(probs["p_no_corr"], probs["p_yes_corr"], gold))


def aggregate_by_role(results, min_te=0.1):
    """results: słowniki {key, model, gold, probs, rows, traces}.

    Średni IE/TE według roli; tylko przykłady z |TE| >= ``min_te`` (inaczej iloraz nic nie znaczy).
    """
    frames = []
    for r in results:
        te = total_effect(r["probs"], r["gold"])
        if abs(te) < min_te:
            continue
        roles = {i: row["role"] for i, row in enumerate(r["rows"])}
        for stream, df in r["traces"].items():
            d = add_effects(df, r["probs"], r["gold"])
            d = d.assign(role=d["row"].map(roles), share=d["effect"] / te)
            d = d.groupby(["role", "layer"], as_index=False)["share"].mean()
            frames.append(d.assign(stream=stream, model=r["model"], key=r["key"]))
    return (pd.concat(frames)
            .groupby(["model", "stream", "role", "layer"], as_index=False)
            .agg(share=("share", "mean"), n_examples=("key", "nunique")))


def mean_effect_by_role(results):
    """Średnie surowe IE (bez dzielenia przez TE) według roli, ze wszystkich przykładów.

    Uzupełnia ``aggregate_by_role``: pokazuje też wielkość efektów i obejmuje przykłady z małym TE.
    """
    frames = []
    for r in results:
        roles = {i: row["role"] for i, row in enumerate(r["rows"])}
        for stream, df in r["traces"].items():
            d = add_effects(df, r["probs"], r["gold"])
            d = d.assign(role=d["row"].map(roles))
            d = d.groupby(["role", "layer"], as_index=False)["effect"].mean()
            frames.append(d.assign(stream=stream, model=r["model"], key=r["key"]))
    return (pd.concat(frames)
            .groupby(["model", "stream", "role", "layer"], as_index=False)
            .agg(effect=("effect", "mean"), n_examples=("key", "nunique")))


def load_result(out_dir, tag):
    """Wczytuje zapisane przez run_boolq.py wyniki jednej pary (przykład, model)."""
    out_dir = Path(out_dir)
    result = json.loads((out_dir / "runs" / f"{tag}.json").read_text(encoding="utf-8"))
    result["traces"] = {s: pd.read_csv(out_dir / "csv" / f"{tag}_{s}.csv") for s in ct.STREAMS}
    return result


def summarize(results, min_te=0.1):
    """Dla każdej mapy: gdzie przywrócenie daje najwięcej (udziały IE/TE, gdy |TE| >= min_te)."""
    groups = {"podmiot w pytaniu": SUBJECT_ROLES[:2], "podmiot w pasażu": SUBJECT_ROLES[2:],
              "ostatni token": ("ostatni token",)}
    table = []
    for r in results:
        te = total_effect(r["probs"], r["gold"])
        roles = {i: row["role"] for i, row in enumerate(r["rows"])}
        for stream, df in r["traces"].items():
            d = add_effects(df, r["probs"], r["gold"])
            d["role"] = d["row"].map(roles)
            d["share"] = d["effect"] / te if abs(te) >= min_te else np.nan
            entry = {"przykład": r["key"], "model": MODEL_LABELS[r["model"]],
                     "strumień": stream, "TE": te}
            for name, members in groups.items():
                part = d[d["role"].isin(members)].dropna(subset=["share"])
                if len(part):
                    top = part.loc[part["share"].idxmax()]
                    entry[f"{name}: max IE/TE"] = top["share"]
                    entry[f"{name}: warstwa"] = int(top["layer"])
            end = d[(d["role"] == "ostatni token") & (d["share"] >= 0.5)]
            entry["ostatni token: 1. warstwa IE/TE>=0.5"] = int(end["layer"].min()) if len(end) else None
            table.append(entry)
    return pd.DataFrame(table)


def weight_changes(base_file, clf_files):
    """Względna zmiana wag po dostrajaniu, ||W_boolq - W_base|| / ||W_base||, na warstwę i część.

    Wagi czytane są tensor po tensorze (safetensors), bez ładowania całych modeli.
    """
    from safetensors import safe_open

    totals = {}
    with safe_open(base_file, framework="pt") as base:
        base_keys = set(base.keys())
        for path in clf_files:
            with safe_open(path, framework="pt") as clf:
                for key in clf.keys():
                    name = key.removeprefix("transformer.")
                    if name not in base_keys or name.endswith((".attn.bias", ".masked_bias")):
                        continue
                    a, b = base.get_tensor(name).float(), clf.get_tensor(key).float()
                    parts = name.split(".")
                    if parts[0] == "h":
                        part = (int(parts[1]), {"attn": "attention", "mlp": "mlp"}.get(parts[2], "layernorm"))
                    else:
                        part = (-1, parts[0])
                    diff, norm = totals.get(part, (0.0, 0.0))
                    totals[part] = (diff + (b - a).pow(2).sum().item(), norm + a.pow(2).sum().item())
    return pd.DataFrame(
        [{"layer": layer, "part": part, "relative_change": math.sqrt(d / n)}
         for (layer, part), (d, n) in sorted(totals.items())])


# --------------------------------------------------------------------------- wykresy

def _diverging(limit, name):
    return scale_fill_gradient2(low="#d95f0e", mid="#f2f2f2", high="#3f007d", midpoint=0,
                                limits=(-limit, limit), name=name)


def plot_maps(traces, probs, gold, rows, title, limit, path=None):
    """Trzy strumienie obok siebie: IE dla P(poprawnej odpowiedzi); wspólna skala."""
    data = pd.concat([add_effects(df, probs, gold).assign(stream=stream)
                      for stream, df in traces.items()])
    data["stream"] = pd.Categorical(data["stream"], categories=list(ct.STREAMS), ordered=True)
    n = len(rows)
    plot = (
        ggplot(data, aes(x="layer", y="row"))
        + geom_tile(aes(fill="effect"))
        + facet_wrap("stream", nrow=1)
        + _diverging(limit, "IE")
        + scale_x_continuous(breaks=list(range(0, 48, 10)))
        + scale_y_reverse(limits=(-0.5, n - 0.5), breaks=list(range(n)),
                          labels=[row["label"] for row in rows])
        + labs(x="warstwa (dla mlp i attention: środek okna)", y="", title=title)
        + theme_minimal()
        + theme(figure_size=(13, max(4.0, 0.24 * n + 1.4)), panel_grid=element_blank(),
                plot_title=element_text(size=10), axis_text_y=element_text(size=8))
    )
    if path is not None:
        plot.save(path, dpi=130, verbose=False)
    return plot


def plot_probs(table, path=None):
    """P(Yes) i P(No) przed i po zaszumieniu (punkt 3b).

    table: kolumny przykład, model, warunek, token, p.
    """
    plot = (
        ggplot(table, aes(x="warunek", y="p", fill="token"))
        + geom_col(position=position_dodge(width=0.8), width=0.74)
        + facet_grid("model", "przykład")
        + scale_fill_manual(values={"Yes": "#257de0", "No": "#f47230"}, name="")
        + labs(x="", y="prawdopodobieństwo", title="P(Yes) i P(No): przebieg czysty i zaszumiony")
        + theme_minimal()
        + theme(figure_size=(15, 5), legend_position="top", plot_title=element_text(size=11),
                axis_text_x=element_text(rotation=90, size=8), strip_text=element_text(size=8))
    )
    if path is not None:
        plot.save(path, dpi=130, verbose=False)
    return plot


def plot_aggregate(aggregate, path=None, value="share", name="IE / TE",
                   title="BoolQ: średni IE/TE według roli tokenu"):
    data = aggregate.assign(
        role=pd.Categorical(aggregate["role"], categories=list(reversed(ROLES)), ordered=True),
        stream=pd.Categorical(aggregate["stream"], categories=list(ct.STREAMS), ordered=True),
    )
    limit = float(data[value].abs().max())
    plot = (
        ggplot(data, aes(x="layer", y="role"))
        + geom_tile(aes(fill=value))
        + facet_grid("model", "stream")
        + _diverging(limit, name)
        + scale_x_continuous(breaks=list(range(0, 48, 10)))
        + labs(x="warstwa (dla mlp i attention: środek okna)", y="", title=title)
        + theme_minimal()
        + theme(figure_size=(14, 6), panel_grid=element_blank(), plot_title=element_text(size=11))
    )
    if path is not None:
        plot.save(path, dpi=130, verbose=False)
    return plot
