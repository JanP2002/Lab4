"""Obliczenia do punktu 3. Każdy etap zapisuje wyniki w results_pkt3/ i można go wznowić.

    python run_boolq.py gate     # format wejścia klasyfikatora i prompt gpt2-xl
    python run_boolq.py screen   # przesiew kandydatów (oba modele)
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import load_dataset

import boolq_tracing as bt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_pkt3"
GATE_SIZE, GATE_SEED, GATE_THRESHOLD = 500, 0, 0.75


def boolq():
    return load_dataset("google/boolq")


def sample_validation(ds, size=GATE_SIZE, seed=GATE_SEED):
    index = np.random.RandomState(seed).permutation(len(ds["validation"]))[:size]
    return [ds["validation"][int(i)] for i in index]


def few_shot_demos(ds, seed=0, max_passage=220):
    """Jeden krótki przykład na "tak" i jeden na "nie" ze zbioru treningowego."""
    train = ds["train"]
    demos = {}
    for i in np.random.RandomState(seed).permutation(len(train)):
        item = train[int(i)]
        if len(item["passage"]) <= max_passage:
            demos.setdefault(bool(item["answer"]), item)
        if len(demos) == 2:
            break
    return [demos[True], demos[False]]


def formats_for(key, ds):
    return bt.CLF_FORMATS if key == "boolq" else bt.base_formats(few_shot_demos(ds))


def release():
    """Zwalnia pamięć GPU po modelu, do którego nie ma już odwołań."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gate():
    OUT.mkdir(exist_ok=True)
    ds = boolq()
    items = sample_validation(ds)
    answers = [item["answer"] for item in items]
    majority = max(np.mean(answers), 1 - np.mean(answers))
    print(f"{len(items)} przykładów walidacyjnych; klasa większościowa: {majority:.3f}", flush=True)
    rows, loading = [], {}
    for key in bt.MODEL_KEYS:
        backend = bt.load_backend(key)
        loading[key] = backend.loading_info
        print(key, "loading_info:", {k: v for k, v in backend.loading_info.items() if v}, flush=True)
        for name, fmt in formats_for(key, ds).items():
            start = time.time()
            probs = bt.predict(backend, items, fmt, max_len=512 if key == "boolq" else 1024)
            stats = bt.accuracy(probs, answers)
            rows.append({"model": key, "format": name, **stats, "seconds": time.time() - start})
            print(rows[-1], flush=True)
        del backend
        release()
    pd.DataFrame(rows).assign(majority=majority).to_csv(OUT / "gate.csv", index=False)
    (OUT / "loading_info.json").write_text(json.dumps(loading, indent=1), encoding="utf-8")


# Wybór po bramce (results_pkt3/gate.csv):
#  * klasyfikator: pair_qp i labelled mają po 79,0%; pair_qp ma bardziej wyrównany recall,
#  * gpt2-xl: qa (61,8%); "yesno" i "question_first" prawie zawsze mówią "tak".
FORMAT_NAMES = {"boolq": "pair_qp", "base": "qa"}
MAX_TOKENS = 90  # długość wejścia klasyfikatora dla kandydatów


def chosen_format(key, ds):
    return formats_for(key, ds)[FORMAT_NAMES[key]]


def candidate_pool(ds, tokenizer, max_tokens=MAX_TOKENS):
    """Krótkie przykłady walidacyjne, w których fragment pytania jest nazwą własną w pasażu."""
    pool = []
    for index, item in enumerate(ds["validation"]):
        segments = bt.CLF_FORMATS["pair_qp"](item["question"], item["passage"])
        if len(bt.build_input(tokenizer, segments).tokens) > max_tokens:
            continue
        entities = bt.guess_entities(item["question"], item["passage"])
        if entities:
            pool.append((index, item, entities))
    return pool


def with_retry(function, attempts=40, wait=30):
    """GPU bywa współdzielone z innymi procesami: po braku pamięci czekamy i ponawiamy."""
    for attempt in range(1, attempts + 1):
        try:
            return function()
        except RuntimeError as error:
            if "out of memory" not in str(error).lower() or attempt == attempts:
                raise
        print(f"brak pamięci GPU (próba {attempt}/{attempts}), czekam {wait} s", flush=True)
        time.sleep(wait)
        torch.cuda.empty_cache()


def screen_one(backend, fmt, item, entity):
    run = bt.prepare(backend, item["question"], item["passage"], fmt, [entity])
    probs = bt.probabilities(backend, run)
    gold = bool(item["answer"])
    return {**probs,
            "tokens": len(run.built.tokens),
            "noised": len(run.enc.subj_pos),
            "noised_ids": " ".join(str(run.built.input_ids[0, p].item()) for p in run.enc.subj_pos),
            "correct": (probs["p_yes_clean"] > probs["p_no_clean"]) == gold,
            "te": bt.total_effect(probs, gold)}


def screen():
    OUT.mkdir(exist_ok=True)
    ds = boolq()
    pool, sigma = None, {}
    for key in bt.MODEL_KEYS:
        backend = with_retry(lambda: bt.load_backend(key))
        if pool is None:
            pool = candidate_pool(ds, backend.tokenizer)
            print(f"kandydatów: {len(pool)}", flush=True)
        fmt = chosen_format(key, ds)
        path = OUT / f"screen_{key}.csv"
        done = pd.read_csv(path).to_dict("records") if path.exists() else []
        known = {row["index"] for row in done}
        for index, item, entities in pool:
            if index in known:
                continue
            done.append({"index": index,
                         **with_retry(lambda: screen_one(backend, fmt, item, entities[0]))})
            if len(done) % 50 == 0 or len(done) == len(pool):
                pd.DataFrame(done).to_csv(path, index=False)
                print(key, len(done), flush=True)
        pd.DataFrame(done).to_csv(path, index=False)
        # reguła ROME: szum = 3 odchylenia standardowe osadzeń tokenów podmiotu
        ids = sorted({int(i) for row in done for i in str(row["noised_ids"]).split()})
        sigma[key] = 3 * backend.model.wte.weight.detach()[ids].float().std().item()
        del backend
        release()
    table = pd.DataFrame([
        {"index": index, "question": item["question"], "answer": bool(item["answer"]),
         "entity": entities[0], "all_entities": "; ".join(entities), "passage": item["passage"]}
        for index, item, entities in pool])
    for key in bt.MODEL_KEYS:
        part = pd.read_csv(OUT / f"screen_{key}.csv").drop(columns="noised_ids")
        table = table.merge(part.rename(columns=lambda c: c if c == "index" else f"{key}_{c}"),
                            on="index")
    table.to_csv(OUT / "candidates.csv", index=False)
    (OUT / "noise_sigma.json").write_text(json.dumps(sigma), encoding="utf-8")
    print("3 sigma osadzeń podmiotów:", sigma, "| używany poziom szumu:", bt.ct.NOISE_LEVEL)


# Wybrane przykłady: (nazwa, indeks w validation, frazy do zaszumienia).
# Wybór z results_pkt3/candidates.csv na podstawie samych przebiegów czystego i zaszumionego
# (przed policzeniem map): klasyfikator poprawny, TE >= 0.1, nazwa własna jako podmiot,
# 5 x "tak" i 5 x "nie", różne dziedziny; "bell" i "st_kitts" to przypadki, w których
# gpt2-xl się myli.
SELECTED = [
    ("north_korea", 3149, ["north korea"]),
    ("devil_may_cry", 366, ["devil may cry 5"]),
    ("house_of_cards", 1200, ["house of cards"]),
    ("milan", 2559, ["milan"]),
    ("bell", 1084, ["alexander graham bell"]),
    ("new_zealand", 112, ["new zealand"]),
    ("reeses", 3121, ["reese's pieces"]),
    ("life_unexpected", 1809, ["life unexpected"]),
    ("super_bowl", 2797, ["super bowl"]),
    # pasaż zapisuje nazwę inaczej niż pytanie ("Saint Kitts ... Nevis")
    ("st_kitts", 312, ["st kitts and nevis", "saint kitts", "nevis"]),
]
# Wariant dodatkowy "szum tylko w pytaniu" (te same przykłady, inny zakres szumu).
QUESTION_ONLY = ["north_korea", "new_zealand", "bell"]
REGRESSION_LAYERS = (0, 8, 16, 24, 32, 40, 47)


def prepared_runs(ds, key, backend):
    """(nazwa, przykład z BoolQ, frazy, Run) dla wszystkich map jednego modelu."""
    fmt = chosen_format(key, ds)
    for name, index, noise in SELECTED:
        item = ds["validation"][index]
        yield name, item, noise, bt.prepare(
            backend, item["question"], item["passage"], fmt, noise, key=name)
        if name in QUESTION_ONLY:
            yield f"{name}_qonly", item, noise, bt.prepare(
                backend, item["question"], item["passage"], fmt, noise,
                scope=("question",), key=f"{name}_qonly")


def probe():
    """Tylko przebiegi czysty i zaszumiony dla wybranych przykładów (kontrola kryteriów)."""
    ds = boolq()
    rows = []
    for key in bt.MODEL_KEYS:
        backend = with_retry(lambda: bt.load_backend(key))
        for name, item, noise, run in prepared_runs(ds, key, backend):
            probs = with_retry(lambda: bt.probabilities(backend, run))
            gold = bool(item["answer"])
            rows.append({
                "przykład": name, "model": key, "gold": gold, **probs,
                "poprawny": (probs["p_yes_clean"] > probs["p_no_clean"]) == gold,
                "TE": bt.total_effect(probs, gold), "tokenów": len(run.built.tokens),
                "szumionych": len(run.enc.subj_pos), "wierszy": len(run.rows)})
        del backend, run
        release()
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "probe.csv", index=False)
    print(table.round(3).to_string(index=False))


def trace():
    ds = boolq()
    for folder in ("csv", "runs"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    # najpierw główne przykłady obu modeli, potem warianty "tylko pytanie"
    for variant, key in [(v, k) for v in (False, True) for k in bt.MODEL_KEYS]:
        backend = with_retry(lambda: bt.load_backend(key))
        for name, item, noise, run in prepared_runs(ds, key, backend):
            if name.endswith("_qonly") != variant:
                continue
            tag = f"{name}_{key}"
            info = {
                "key": name, "model": key, "gold": bool(item["answer"]),
                "question": item["question"], "passage": item["passage"], "noise": noise,
                "tokens": run.built.tokens, "noised": run.enc.subj_pos, "rows": run.rows,
                "probs": with_retry(lambda: bt.probabilities(backend, run)),
            }
            (OUT / "runs" / f"{tag}.json").write_text(
                json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
            for stream in bt.ct.STREAMS:
                start = time.time()
                with_retry(lambda: bt.cached_trace(backend, run, stream, OUT / "csv", tag))
                print(f"{tag} {stream}: {time.time() - start:.0f} s "
                      f"({len(run.built.tokens)} tokenów, {len(run.rows)} wierszy)", flush=True)
        del backend, run
        release()


def subset_cells(backend, run):
    """Kilka komórek każdego strumienia; służy do porównania fp16 z fp32."""
    cache = {s: bt.ct.collect_clean(backend.model, run.enc, s, bt.N_SAMPLES) for s in bt.ct.STREAMS}
    positions = [run.enc.subj_pos[0], run.enc.subj_pos[-1], len(run.built.tokens) - 1]
    out = {}
    for stream in bt.ct.STREAMS:
        for layer in (0, 16, 32, 47):
            for pos in positions:
                out[(stream, layer, pos)] = bt.ct.restored_probs(
                    backend.model, run.enc, stream, layer, [pos], n_samples=bt.N_SAMPLES,
                    readout=backend.readout, clean_cache=cache[stream]).mean(0).cpu()
    return out


def point2_regression(backend):
    """Obecny kod (fp16, zapamiętane aktywacje) kontra mapy z punktu 2 (fp32, przebieg źródłowy)."""
    ct = bt.ct
    rows = []
    example = next(e for e in ct.CANDIDATES if e.key == "colosseum")
    enc = ct.encode(backend.tokenizer, example, backend.device)
    for stream in ct.STREAMS:
        reference = pd.read_csv(ROOT / "results" / "csv" / f"colosseum_{stream}.csv")
        reference = reference.set_index(["layer", "pos"])["prob"]
        cache = ct.collect_clean(backend.model, enc, stream, bt.N_SAMPLES)
        diff = 0.0
        for layer in REGRESSION_LAYERS:
            for pos in range(len(enc.tokens)):
                got = ct.restored_probs(backend.model, enc, stream, layer, [pos],
                                        n_samples=bt.N_SAMPLES, clean_cache=cache)
                got = got[:, enc.answer_ids[0]].mean().item()
                diff = max(diff, abs(got - reference.loc[(layer, pos)]))
        rows.append({"test": f"regresja z punktem 2 (colosseum, {stream})",
                     "max |różnica|": diff, "zaliczony": diff < 2e-3})
    return pd.DataFrame(rows)


def check():
    import test_boolq_tracing as tests

    OUT.mkdir(exist_ok=True)
    ds = boolq()
    name, index, noise = SELECTED[0]
    item = ds["validation"][index]
    tables, half = [], None
    for key in bt.MODEL_KEYS:
        backend = with_retry(lambda: bt.load_backend(key))
        run = bt.prepare(backend, item["question"], item["passage"], chosen_format(key, ds),
                         noise, key=name)
        table = with_retry(lambda: tests.run_model_checks(backend, run))
        if key == "boolq":
            half = with_retry(lambda: subset_cells(backend, run))
        else:
            table = pd.concat([table, with_retry(lambda: point2_regression(backend))])
        tables.append(table.assign(model=key))
        print(tables[-1].to_string(index=False), flush=True)
        del backend, run
        release()
    # pełna precyzja na CPU (nie mieści się obok innych procesów na GPU)
    backend = bt.load_backend("boolq", device="cpu")
    run = bt.prepare(backend, item["question"], item["passage"], chosen_format("boolq", ds),
                     noise, key=name)
    full = subset_cells(backend, run)
    diff = max((full[cell] - half[cell]).abs().max().item() for cell in full)
    tables.append(pd.DataFrame([{
        "test": f"fp16 (GPU) = fp32 (CPU), {len(full)} komórek", "max |różnica|": diff,
        "zaliczony": diff < 2e-3, "model": "boolq"}]))
    print(tables[-1].to_string(index=False), flush=True)
    pd.concat(tables).to_csv(OUT / "checks.csv", index=False)


def precision():
    """Pełne mapy jednego przykładu w fp16 i fp32 (fp32 wymaga ok. 7 GB wolnej pamięci GPU)."""
    ds = boolq()
    name, index, noise = SELECTED[0]
    item = ds["validation"][index]
    maps, seconds, effect = {}, {}, None
    for label, dtype in (("fp16", torch.float16), ("fp32", torch.float32)):
        backend = bt.load_backend("boolq", dtype=dtype)
        run = bt.prepare(backend, item["question"], item["passage"], chosen_format("boolq", ds),
                         noise, key=name)
        effect = bt.total_effect(bt.probabilities(backend, run), bool(item["answer"]))
        for stream in bt.ct.STREAMS:
            start = time.time()
            maps[label, stream] = bt.trace_rows(backend, run, stream)
            seconds[label, stream] = time.time() - start
            print(label, stream, f"{seconds[label, stream]:.0f} s", flush=True)
        del backend, run
        release()
    rows = []
    for stream in bt.ct.STREAMS:
        diff = (maps["fp16", stream] - maps["fp32", stream])[["p_no", "p_yes"]].abs()
        rows.append({"przykład": name, "strumień": stream, "komórek": len(diff),
                     "max |fp16 - fp32|": diff.to_numpy().max(),
                     "średnie |fp16 - fp32|": diff.to_numpy().mean(), "TE": effect,
                     "s (fp16)": seconds["fp16", stream], "s (fp32)": seconds["fp32", stream]})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "precision.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    stages = {"gate": gate, "screen": screen, "probe": probe, "check": check,
              "precision": precision, "trace": trace}
    parser.add_argument("stage", choices=list(stages))
    stages[parser.parse_args().stage]()
