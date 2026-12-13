"""Causal Tracing (ROME) dla GPT-2 z użyciem pyvene.

Uogólnienie tutorialu pyvene ``Causal_Tracing.ipynb``: dowolny prompt, podmiot
w dowolnym miejscu zdania, dowolna odpowiedź i wiele próbek szumu naraz
(próbki są wymiarem batcha). Szumione są wyłącznie tokeny podmiotu.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from plotnine import (
    aes, element_blank, element_text, facet_wrap, geom_col, geom_tile, ggplot,
    labs, position_dodge, scale_fill_gradient2, scale_fill_manual,
    scale_x_continuous, scale_y_reverse, theme, theme_minimal,
)
from plotnine.scales import scale_fill_cmap
from pyvene import (
    ConstantSourceIntervention, IntervenableConfig, IntervenableModel,
    LocalistRepresentationIntervention, RepresentationConfig,
    VanillaIntervention, create_gpt2,
)
from tqdm import tqdm

# Stała z tutorialu: 3 x odchylenie standardowe embeddingów podmiotów (jak w ROME).
NOISE_LEVEL = 0.13462981581687927

STREAMS = ("block_output", "mlp_activation", "attention_output")
WINDOWS = {"block_output": 1, "mlp_activation": 10, "attention_output": 10}
COLORS = {"block_output": "Purples", "mlp_activation": "Greens", "attention_output": "Reds"}
TITLES = {
    "block_output": "warstwa z przywróconym block_output",
    "mlp_activation": "środek okna 10 warstw: mlp_activation",
    "attention_output": "środek okna 10 warstw: attention_output",
}
ROLES = (
    "pierwszy token podmiotu",
    "środkowe tokeny podmiotu",
    "ostatni token podmiotu",
    "pierwszy po podmiocie",
    "dalsze tokeny",
    "ostatni token zdania",
)


@dataclass(frozen=True)
class Example:
    key: str
    relation: str
    prompt: str
    subject: str
    answer: str  # ze spacją na początku, np. " Rome"


SPACE_NEEDLE = Example("space_needle", "zabytek -> miasto",
                       "The Space Needle is in downtown", "The Space Needle", " Seattle")

CANDIDATES = [
    Example("miles", "muzyk -> instrument",
            "Miles Davis plays the", "Miles Davis", " trumpet"),
    Example("colosseum", "zabytek -> miasto",
            "The Colosseum is located in the city of", "The Colosseum", " Rome"),
    Example("merkel", "osoba -> język ojczysty",
            "The mother tongue of Angela Merkel is", "Angela Merkel", " German"),
    Example("japan", "kraj -> stolica",
            "The capital of Japan is", "Japan", " Tokyo"),
    Example("iphone", "produkt -> firma",
            "The iPhone was developed by", "iPhone", " Apple"),
]

BACKUPS = [
    Example("lebron", "sportowiec -> dyscyplina",
            "LeBron James professionally plays the sport of", "LeBron James", " basketball"),
    Example("brazil", "kraj -> język urzędowy",
            "The official language of Brazil is", "Brazil", " Portuguese"),
    Example("microsoft", "firma -> założyciel",
            "Microsoft was founded by Bill", "Microsoft", " Gates"),
    Example("eiffel", "zabytek -> miasto",
            "The Eiffel Tower is located in the city of", "The Eiffel Tower", " Paris"),
    Example("hamlet", "dzieło -> autor",
            "The play Hamlet was written by", "Hamlet", " William"),
    Example("romeo", "dzieło -> autor",
            "Romeo and Juliet was written by William", "Romeo and Juliet", " Shakespeare"),
    Example("hendrix", "muzyk -> instrument",
            "Jimi Hendrix was famous for playing the", "Jimi Hendrix", " guitar"),
    Example("france", "kraj -> stolica",
            "The capital city of France is", "France", " Paris"),
    Example("russia", "kraj -> stolica",
            "The capital of Russia is", "Russia", " Moscow"),
]


@dataclass
class Encoded:
    """Przykład po tokenizacji."""
    example: Example
    inputs: dict
    tokens: list
    subj_pos: list
    answer_ids: list  # tokeny, których prawdopodobieństwo śledzimy


# --------------------------------------------------------------------------- dane

def load_model(name="gpt2-xl", device=None):
    """Ładuje model tak jak tutorial (GPT2Model + tokenizer)."""
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    _, tokenizer, model = create_gpt2(name=name)
    return model.to(device).eval(), tokenizer, device


def find_subject_positions(tokenizer, prompt, subject):
    """Indeksy tokenów, które pokrywają się z podmiotem w tekście promptu."""
    start = prompt.index(subject)  # ValueError, gdy podmiotu nie ma w prompcie
    end = start + len(subject)
    offsets = tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]
    positions = []
    for i, (a, b) in enumerate(offsets):
        while a < b and prompt[a].isspace():  # token GPT-2 zawiera spację przed słowem
            a += 1
        if a < end and b > start:
            positions.append(i)
    return positions


def encode(tokenizer, example, device="cpu"):
    inputs = dict(tokenizer(example.prompt, return_tensors="pt").to(device))
    answer_ids = tokenizer.encode(example.answer)
    if len(answer_ids) != 1:
        raise ValueError(f"Odpowiedź {example.answer!r} to {len(answer_ids)} tokenów, a nie 1")
    return Encoded(
        example=example,
        inputs=inputs,
        tokens=[tokenizer.decode([i]).strip() for i in inputs["input_ids"][0].tolist()],
        subj_pos=find_subject_positions(tokenizer, example.prompt, example.subject),
        answer_ids=answer_ids,
    )


# --------------------------------------------------------------------- interwencje

def make_noise_cls(seed=1, noise_level=NOISE_LEVEL):
    """Klasa interwencji dodającej szum gaussowski o kształcie wybranych tokenów.

    Dla seed=1, jednej próbki i 4 tokenów daje dokładnie szum z tutorialu.
    """
    class SubjectNoise(ConstantSourceIntervention, LocalistRepresentationIntervention):
        def __init__(self, embed_dim, **kwargs):
            super().__init__()
            self.interchange_dim = embed_dim

        def forward(self, base, source=None, subspaces=None):
            # base: (liczba próbek, liczba szumionych tokenów, wymiar)
            noise = np.random.RandomState(seed).randn(*base.shape)
            base[..., : self.interchange_dim] += (
                torch.from_numpy(noise) * noise_level).to(base.device)
            return base

    return SubjectNoise


def next_token_probs(model, hidden):
    """Rozkład następnego tokenu (batch, słownik); wagi wyjściowe = embeddingi (GPT-2)."""
    return torch.softmax(hidden[:, -1, :] @ model.wte.weight.T, dim=-1)


def _repeat(inputs, n):
    return {k: v.repeat(n, 1) for k, v in inputs.items()}


def _read(model, hidden, readout):
    """Domyślnie rozkład następnego tokenu; ``readout`` pozwala podać inną głowę (punkt 3)."""
    return next_token_probs(model, hidden) if readout is None else readout(hidden)


# te same moduły, które pyvene przypisuje strumieniom w GPT-2
STREAM_MODULES = {
    "block_output": lambda model, layer: model.h[layer],
    "mlp_activation": lambda model, layer: model.h[layer].mlp.act,
    "attention_output": lambda model, layer: model.h[layer].attn.resid_dropout,
}


@torch.no_grad()
def collect_clean(model, enc, stream, n_samples=1):
    """Czyste aktywacje strumienia we wszystkich warstwach: {warstwa: (tokeny, wymiar)}.

    Przekazane do ``restored_probs`` zastępują przebieg źródłowy w każdej komórce mapy.
    """
    cache, handles = {}, []
    for layer in range(model.config.n_layer):
        def keep(module, args, output, layer=layer):
            output = output[0] if isinstance(output, tuple) else output
            cache[layer] = output[0].detach().clone()
        handles.append(STREAM_MODULES[stream](model, layer).register_forward_hook(keep))
    try:
        model(**_repeat(enc.inputs, n_samples))
    finally:
        for handle in handles:
            handle.remove()
    return cache


@torch.no_grad()
def clean_probs(model, enc, readout=None):
    """Przebieg czysty: wektor prawdopodobieństw (domyślnie o długości słownika)."""
    return _read(model, model(**enc.inputs).last_hidden_state, readout)[0]


@torch.no_grad()
def corrupted_probs(model, enc, positions=None, n_samples=1, seed=1, noise_level=NOISE_LEVEL,
                    readout=None):
    """Przebieg zaszumiony: tensor (n_samples, wyniki)."""
    positions = enc.subj_pos if positions is None else list(positions)
    config = IntervenableConfig(
        model_type=type(model),
        representations=[RepresentationConfig(0, "block_input")],
        intervention_types=make_noise_cls(seed, noise_level),
    )
    _, out = IntervenableModel(config, model)(
        _repeat(enc.inputs, n_samples),
        unit_locations={"base": [[positions] * n_samples]},
    )
    return _read(model, out.last_hidden_state, readout)


def restore_config(model, layer, stream, window, noise_cls):
    """Szum na wejściu warstwy 0 + przywrócenie okna warstw wybranego strumienia."""
    start = max(0, layer - window // 2)
    end = min(model.config.n_layer, layer - (-window // 2))
    # group_key=1 sprawia, że wszystkie przywracane warstwy są zbierane
    # w jednym przebiegu źródłowym (zamiast osobnego przebiegu dla każdej).
    representations = [RepresentationConfig(0, "block_input", group_key=0)] + [
        RepresentationConfig(i, stream, group_key=1) for i in range(start, end)
    ]
    return IntervenableConfig(
        model_type=type(model),
        representations=representations,
        intervention_types=[noise_cls] + [VanillaIntervention] * (end - start),
    )


@torch.no_grad()
def restored_probs(model, enc, stream, layer, positions, window=None,
                   n_samples=1, seed=1, noise_level=NOISE_LEVEL, readout=None,
                   clean_cache=None):
    """Przebieg z przywróceniem aktywacji czystych: tensor (n_samples, wyniki).

    ``clean_cache`` to wynik ``collect_clean`` dla tego samego przykładu i strumienia.
    """
    window = WINDOWS[stream] if window is None else window
    config = restore_config(model, layer, stream, window, make_noise_cls(seed, noise_level))
    n = len(config.representations) - 1
    batch = _repeat(enc.inputs, n_samples)
    restore = [list(positions)] * n_samples
    corrupt = [enc.subj_pos] * n_samples
    locations = {"sources->base": ([None] + [restore] * n, [corrupt] + [restore] * n)}
    intervenable = IntervenableModel(config, model)
    if clean_cache is None:
        # grupa 0: szum (bez źródła), grupa 1: przebieg czysty
        _, out = intervenable(batch, [None, batch], locations)
    else:
        ready = {
            key: clean_cache[rep.layer][list(positions)].unsqueeze(0).repeat(n_samples, 1, 1)
            for key, rep in zip(intervenable.sorted_keys[1:], config.representations[1:])
        }
        _, out = intervenable(batch, unit_locations=locations, source_representations=ready)
    return _read(model, out.last_hidden_state, readout)


def trace(model, enc, stream, n_samples=10, seed=1, noise_level=NOISE_LEVEL,
          progress=True):
    """Przywraca każdą parę (warstwa, token); prawdopodobieństwo uśrednione po próbkach."""
    rows = []
    layers = range(model.config.n_layer)
    for layer in tqdm(layers, desc=f"{enc.example.key}/{stream}", disable=not progress):
        for pos in range(len(enc.tokens)):
            probs = restored_probs(model, enc, stream, layer, [pos], n_samples=n_samples,
                                   seed=seed, noise_level=noise_level)
            means = probs[:, enc.answer_ids].mean(dim=0).tolist()
            for answer_id, prob in zip(enc.answer_ids, means):
                rows.append({"layer": layer, "pos": pos, "answer_id": answer_id, "prob": prob})
    return pd.DataFrame(rows)


def cached_trace(model, enc, stream, out_dir, n_samples=10, seed=1,
                 noise_level=NOISE_LEVEL, progress=True):
    """``trace`` z zapisem CSV; plik jest używany ponownie tylko przy zgodnych parametrach."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{enc.example.key}_{stream}.csv"
    meta_path = csv_path.with_suffix(".json")
    meta = {
        "model": model.config._name_or_path,
        "prompt": enc.example.prompt,
        "subject_positions": enc.subj_pos,
        "answer_ids": enc.answer_ids,
        "n_samples": n_samples,
        "seed": seed,
        "noise_level": noise_level,
        "window": WINDOWS[stream],
    }
    if (csv_path.exists() and meta_path.exists()
            and json.loads(meta_path.read_text(encoding="utf-8")) == meta):
        return pd.read_csv(csv_path)
    df = trace(model, enc, stream, n_samples=n_samples, seed=seed,
               noise_level=noise_level, progress=progress)
    df.to_csv(csv_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return df


# ------------------------------------------------------------------------- analiza

def screen(model, tokenizer, examples, device, n_samples=10, seed=1):
    """Czy model zna fakt i czy szum na podmiocie wystarczająco go psuje."""
    rows = []
    for example in examples:
        enc = encode(tokenizer, example, device)
        clean = clean_probs(model, enc)
        answer_id = enc.answer_ids[0]
        p_clean = clean[answer_id].item()
        p_corr = corrupted_probs(model, enc, n_samples=n_samples,
                                 seed=seed)[:, answer_id].mean().item()
        rank = int((clean > clean[answer_id]).sum().item()) + 1
        top = torch.topk(clean, 3)
        rows.append({
            "key": example.key,
            "prompt": example.prompt,
            "answer": example.answer.strip(),
            "rank": rank,
            "p_clean": p_clean,
            "p_corrupted": p_corr,
            "top3": ", ".join(f"{tokenizer.decode([i]).strip()} ({v:.2f})"
                              for v, i in zip(top.values.tolist(), top.indices.tolist())),
            "accepted": rank == 1 and p_clean >= 0.3 and p_corr <= 0.5 * p_clean,
        })
    return pd.DataFrame(rows)


def token_roles(n_tokens, subj_pos):
    """Rola każdej pozycji; None przed podmiotem (tam efekt jest zerowy z konstrukcji)."""
    roles = []
    for p in range(n_tokens):
        if p < subj_pos[0]:
            roles.append(None)
        elif p == subj_pos[-1]:
            roles.append("ostatni token podmiotu")
        elif p == subj_pos[0]:
            roles.append("pierwszy token podmiotu")
        elif p in subj_pos:
            roles.append("środkowe tokeny podmiotu")
        elif p == n_tokens - 1:
            roles.append("ostatni token zdania")
        elif p == subj_pos[-1] + 1:
            roles.append("pierwszy po podmiocie")
        else:
            roles.append("dalsze tokeny")
    return roles


def add_effect(df, p_clean, p_corr):
    """Kolumna effect = IE / TE (0 = jak po zaszumieniu, 1 = jak w przebiegu czystym)."""
    return df.assign(effect=(df["prob"] - p_corr) / (p_clean - p_corr))


def summarize(results):
    """results: lista słowników {enc, p_clean, p_corr, traces: {strumień: df}}."""
    rows = []
    for r in results:
        enc = r["enc"]
        last = len(enc.tokens) - 1
        for stream, df in r["traces"].items():
            d = add_effect(df, r["p_clean"], r["p_corr"])
            subj = d[d["pos"].isin(enc.subj_pos)]
            best_subj = subj.loc[subj["effect"].idxmax()]
            end = d[d["pos"] == last].sort_values("layer")
            best_end = end.loc[end["effect"].idxmax()]
            half = end[end["effect"] >= 0.5]
            rows.append({
                "przykład": enc.example.key,
                "strumień": stream,
                "p_clean": r["p_clean"],
                "p_corrupted": r["p_corr"],
                "podmiot: max IE/TE": best_subj["effect"],
                "podmiot: token": f"{enc.tokens[int(best_subj['pos'])]} [{int(best_subj['pos'])}]",
                "podmiot: warstwa": int(best_subj["layer"]),
                "ostatni token: max IE/TE": best_end["effect"],
                "ostatni token: warstwa max": int(best_end["layer"]),
                "ostatni token: 1. warstwa z IE/TE>=0.5":
                    int(half["layer"].iloc[0]) if len(half) else None,
            })
    return pd.DataFrame(rows)


def aggregate_by_role(results):
    """Średni IE/TE według roli tokenu, najpierw w obrębie przykładu, potem po przykładach."""
    frames = []
    for r in results:
        enc = r["enc"]
        roles = dict(enumerate(token_roles(len(enc.tokens), enc.subj_pos)))
        for stream, df in r["traces"].items():
            d = add_effect(df, r["p_clean"], r["p_corr"])
            d = d.assign(role=d["pos"].map(roles)).dropna(subset=["role"])
            d = d.groupby(["role", "layer"], as_index=False)["effect"].mean()
            frames.append(d.assign(stream=stream, example=enc.example.key))
    return (pd.concat(frames)
            .groupby(["stream", "role", "layer"], as_index=False)
            .agg(effect=("effect", "mean"), n_examples=("example", "nunique")))


def single_token_effects(model, result, n_samples=10, seed=1):
    """Dla każdego tokenu podmiotu: (a) szum tylko na nim, (b) przywrócenie tylko jego."""
    enc, p_clean, p_corr = result["enc"], result["p_clean"], result["p_corr"]
    total = p_clean - p_corr
    answer_id = enc.answer_ids[0]
    rows = []
    for pos in enc.subj_pos:
        p_single = corrupted_probs(model, enc, positions=[pos], n_samples=n_samples,
                                   seed=seed)[:, answer_id].mean().item()
        row = {
            "przykład": enc.example.key,
            "pos": pos,
            "token": enc.tokens[pos],
            "p przy szumie tylko na tym tokenie": p_single,
            "spadek/TE": (p_clean - p_single) / total,
        }
        for stream in ("block_output", "mlp_activation"):
            d = add_effect(result["traces"][stream], p_clean, p_corr)
            d = d[d["pos"] == pos]
            best = d.loc[d["effect"].idxmax()]
            row[f"max IE/TE {stream}"] = best["effect"]
            row[f"warstwa {stream}"] = int(best["layer"])
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------- wykresy

def plot_trace(df, enc, stream, vmax, path=None):
    """Mapa (warstwa x token); tokeny podmiotu oznaczone gwiazdką."""
    labels = [t + ("*" if i in enc.subj_pos else "") for i, t in enumerate(enc.tokens)]
    n = len(labels)
    data = df[df["answer_id"] == enc.answer_ids[0]]
    plot = (
        ggplot(data, aes(x="layer", y="pos"))
        + geom_tile(aes(fill="prob"))
        + scale_fill_cmap(COLORS[stream], limits=(0, vmax),
                          name=f"p({enc.example.answer.strip()})")
        + scale_x_continuous(breaks=list(range(0, 48, 5)))
        + scale_y_reverse(limits=(-0.5, n - 0.5), breaks=list(range(n)), labels=labels)
        + labs(x=TITLES[stream], y="", title=enc.example.prompt)
        + theme_minimal()
        + theme(figure_size=(6, max(3.0, 0.32 * n + 1.3)),
                plot_title=element_text(size=10), panel_grid=element_blank())
    )
    if path is not None:
        plot.save(path, dpi=150, verbose=False)
    return plot


def plot_aggregate(agg, path=None):
    """Trzy mapy rola x warstwa ze wspólną skalą kolorów."""
    data = agg.assign(
        role=pd.Categorical(agg["role"], categories=list(reversed(ROLES)), ordered=True),
        stream=pd.Categorical(agg["stream"], categories=list(STREAMS), ordered=True),
    )
    plot = (
        ggplot(data, aes(x="layer", y="role"))
        + geom_tile(aes(fill="effect"))
        + facet_wrap("stream", ncol=1)
        # skala rozbieżna: neutralne zero, bo przywrócenie bywa też szkodliwe (IE < 0)
        + scale_fill_gradient2(low="#f47230", mid="#f2f2f2", high="#3f007d",
                               midpoint=0, name="IE / TE")
        + scale_x_continuous(breaks=list(range(0, 48, 5)))
        + labs(x="warstwa (środek okna)", y="", title="Średni efekt pośredni według roli tokenu")
        + theme_minimal()
        + theme(figure_size=(8, 8), plot_title=element_text(size=11),
                panel_grid=element_blank())
    )
    if path is not None:
        plot.save(path, dpi=150, verbose=False)
    return plot


def plot_single_tokens(table, path=None):
    """Dwie miary ważności tokenów podmiotu obok siebie (obie jako ułamek TE)."""
    names = {"spadek/TE": "spadek po zaszumieniu tylko tego tokenu",
             "max IE/TE block_output": "max zysk po przywróceniu tylko tego tokenu"}
    data = table.assign(label=table["token"] + " [" + table["pos"].astype(str) + "]")
    order = list(dict.fromkeys(data.sort_values(["przykład", "pos"])["label"]))
    data = data.melt(id_vars=["przykład", "label"], value_vars=list(names),
                     var_name="miara", value_name="udział")
    data["label"] = pd.Categorical(data["label"], categories=order, ordered=True)
    data["miara"] = pd.Categorical(data["miara"].map(names),
                                   categories=list(names.values()), ordered=True)
    plot = (
        ggplot(data, aes(x="label", y="udział", fill="miara"))
        + geom_col(position=position_dodge(width=0.8), width=0.74)
        + facet_wrap("przykład", scales="free_x")
        + scale_fill_manual(values=["#257de0", "#f47230"], name="")
        + labs(x="token [pozycja]", y="ułamek efektu całkowitego",
               title="Wpływ pojedynczych tokenów podmiotu")
        + theme_minimal()
        + theme(figure_size=(10, 5.5), legend_position="top", plot_title=element_text(size=11),
                axis_text_x=element_text(size=8), panel_spacing_y=0.08)
    )
    if path is not None:
        plot.save(path, dpi=150, verbose=False)
    return plot
