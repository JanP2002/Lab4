"""Testy modułu boolq_tracing (U1-U9 na CPU, małe losowe modele) i testy modeli.

    python test_boolq_tracing.py
Testy na prawdziwych modelach (R3, R5) wywołują run_boolq.py i notebook.
"""
import sys
import tempfile
import traceback
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2ForSequenceClassification, GPT2Model

import boolq_tracing as bt
import causal_tracing as ct
import test_causal_tracing as t2

Q = "is the persian gulf a sea"
P = "The Persian Gulf is a sea. Gulfstream is not."


def tokenizer():
    return AutoTokenizer.from_pretrained("gpt2-xl", local_files_only=True)


def tiny_classifier():
    torch.manual_seed(0)
    config = GPT2Config(n_layer=t2.N_LAYER, n_embd=t2.DIM, n_head=4, num_labels=2,
                        pad_token_id=50256, attn_implementation="eager")
    return GPT2ForSequenceClassification(config).eval()


def tiny_backend(fmt_name="pair_pq", noise=("persian gulf",)):
    full = tiny_classifier()
    backend = bt.Backend("boolq", "tiny", full.transformer, tokenizer(),
                         bt.classifier_readout(full.score), "cpu", {})
    run = bt.prepare(backend, Q, P, bt.CLF_FORMATS[fmt_name], list(noise), key="tiny", n_blocks=2)
    return full, backend, run


def decode(tok, built, positions):
    return [tok.decode([built.input_ids[0, p].item()]) for p in positions]


# ----------------------------------------------------------------------- testy CPU

def test_u1_noise_positions():
    tok = tokenizer()
    built = bt.build_input(tok, bt.CLF_FORMATS["pair_pq"](Q, P))
    both = bt.find_noise_positions(built, ["persian gulf"])
    assert decode(tok, built, both) == [" Persian", " Gulf", " pers", "ian", " gulf"], decode(tok, built, both)
    only_q = bt.find_noise_positions(built, ["persian gulf"], scope=("question",))
    assert decode(tok, built, only_q) == [" pers", "ian", " gulf"]
    assert decode(tok, built, bt.find_noise_positions(built, ["gulf"])) == [" Gulf", " gulf"]  # nie "Gulfstream"
    assert bt.find_noise_positions(built, [0, 3]) == [0, 3]
    for bad in (["atlantic"], [999]):
        try:
            bt.find_noise_positions(built, bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} powinno dać ValueError")


def test_u2_build_input():
    tok = tokenizer()
    formats = dict(bt.CLF_FORMATS)
    formats.update(bt.base_formats([{"question": "is a a", "passage": "A.", "answer": True}]))
    for name, fmt in formats.items():
        built = bt.build_input(tok, fmt(Q, P))
        length = built.input_ids.shape[1]
        assert length == len(built.tokens) == len(built.roles) == len(built.offsets), name
        question = tok.decode(built.input_ids[0, [i for i, r in enumerate(built.roles) if r == "question"]])
        assert question.strip().rstrip("?") == Q, (name, question)
        if name != "no_passage":
            passage = tok.decode(built.input_ids[0, [i for i, r in enumerate(built.roles) if r == "passage"]])
            assert passage.strip() == P, (name, passage)
    pair = bt.build_input(tok, bt.CLF_FORMATS["pair_qp"](Q, P))
    assert pair.input_ids[0].tolist() == tok(Q)["input_ids"] + tok(P)["input_ids"]
    short = bt.build_input(tok, bt.CLF_FORMATS["pair_pq"](Q, P), max_len=12)
    assert short.input_ids.shape[1] == 12 and short.roles[-1] == "question"


def test_u3_classifier_readout_equals_model():
    full, backend, run = tiny_backend()
    with torch.no_grad():
        expected = torch.softmax(full(**run.enc.inputs).logits, dim=-1)[0]
    got = ct.clean_probs(backend.model, run.enc, readout=backend.readout)
    assert torch.equal(expected, got)


def test_u4_u6_pyvene_on_backbone_equals_manual_hooks():
    _, backend, run = tiny_backend()
    model, enc, readout = backend.model, run.enc, backend.readout
    original, ct.next_token_probs = ct.next_token_probs, lambda m, hidden: readout(hidden)
    try:
        biggest = 0.0
        corrupted = t2.manual_probs(model, enc, noise_level=1.0, n_samples=3)
        block = max(run.rows, key=lambda row: len(row["positions"]))["positions"]
        assert len(block) > 1, "brak wiersza blokowego"
        for stream in ct.STREAMS:
            window = 1 if stream == "block_output" else 4
            for layer in (0, 2, 5):
                for positions in ([enc.subj_pos[0]], [len(enc.tokens) - 1], block):
                    kwargs = dict(window=window, noise_level=1.0, n_samples=3)
                    a = ct.restored_probs(model, enc, stream, layer, positions, readout=readout, **kwargs)
                    b = t2.manual_probs(model, enc, stream, layer, positions, **kwargs)
                    t2.assert_close(a, b, f"{stream} L{layer} {positions}")
                    biggest = max(biggest, (a - corrupted).abs().max().item())
        assert biggest > 1e-5, "przywracanie nigdy niczego nie zmieniło"
    finally:
        ct.next_token_probs = original


def test_u5_lm_readout():
    torch.manual_seed(0)
    tok = tokenizer()
    model = GPT2Model(GPT2Config(n_layer=2, n_embd=16, n_head=2)).eval()
    hidden = torch.randn(3, 4, 16)
    got = bt.lm_readout(model, tok)(hidden)
    probs = torch.softmax(hidden[:, -1] @ model.wte.weight.T, dim=-1)
    for column, words in ((bt.NO, (" No", " no")), (bt.YES, (" Yes", " yes"))):
        assert all(len(tok.encode(w)) == 1 for w in words)
        expected = sum(probs[:, tok.encode(w)[0]] for w in words)
        assert torch.allclose(got[:, column], expected)


def test_u7_precomputed_clean_equals_source_run():
    _, backend, run = tiny_backend()
    for stream in ct.STREAMS:
        with_source = bt.trace_rows(backend, run, stream, n_samples=3, noise_level=1.0, reuse_clean=False)
        with_cache = bt.trace_rows(backend, run, stream, n_samples=3, noise_level=1.0, reuse_clean=True)
        pd.testing.assert_frame_equal(with_source, with_cache, check_exact=False, atol=1e-6, rtol=0)
        assert with_cache[["p_no", "p_yes"]].std().max() > 0
    # to samo dla strumienia domyślnego (punkt 2): GPT2Model + rozkład następnego tokenu
    model, enc = t2.tiny_model(), t2.tiny_encoded()
    for stream in ct.STREAMS:
        cache = ct.collect_clean(model, enc, stream, 3)
        for layer in (0, 3, 5):
            for positions in ([4], [2, 3, 6]):
                a = ct.restored_probs(model, enc, stream, layer, positions, n_samples=3, noise_level=0.5)
                b = ct.restored_probs(model, enc, stream, layer, positions, n_samples=3, noise_level=0.5,
                                      clean_cache=cache)
                t2.assert_close(a, b, f"cache {stream} L{layer} {positions}")


def test_u8_rows():
    tok = tokenizer()
    for name, fmt in bt.CLF_FORMATS.items():
        built = bt.build_input(tok, fmt(Q, P))
        noised = bt.find_noise_positions(built, ["persian gulf"])
        rows = bt.make_rows(built, noised, n_blocks=3)
        covered = [p for row in rows for p in row["positions"]]
        assert sorted(covered) == list(range(len(built.tokens))), (name, "pokrycie bez powtórzeń")
        single = {row["positions"][0] for row in rows if len(row["positions"]) == 1}
        assert set(noised) <= single and len(built.tokens) - 1 in single, name
        assert all(row["role"] in bt.ROLES for row in rows), name
        assert sum(row["role"] == bt.SUBJECT_ROLES[1] for row in rows) == 1, name


def test_u9_cache_and_plots():
    _, backend, run = tiny_backend()
    with tempfile.TemporaryDirectory() as tmp:
        first = bt.cached_trace(backend, run, "block_output", tmp, "t", n_samples=2)
        path = Path(tmp) / "t_block_output.csv"
        stamp = path.stat().st_mtime_ns
        bt.cached_trace(backend, run, "block_output", tmp, "t", n_samples=2)
        assert path.stat().st_mtime_ns == stamp
        _, backend2, run2 = tiny_backend(noise=("sea",))
        other = bt.cached_trace(backend2, run2, "block_output", tmp, "t", n_samples=2)
        assert path.stat().st_mtime_ns != stamp, "inne tokeny szumu muszą przeliczyć plik"
        assert len(other) == t2.N_LAYER * len(run2.rows)

        probs = bt.probabilities(backend, run, n_samples=2)
        assert abs(probs["p_no_clean"] + probs["p_yes_clean"] - 1) < 1e-6
        traces = {s: bt.cached_trace(backend, run, s, tmp, "t", n_samples=2) for s in ct.STREAMS}
        result = {"key": "t", "model": "m", "gold": True, "probs": probs, "rows": run.rows,
                  "traces": traces}
        aggregate = bt.aggregate_by_role([result], min_te=0.0)
        bt.plot_maps(traces, probs, True, run.rows, "t", 0.5, Path(tmp) / "m.png")
        bt.plot_aggregate(aggregate, Path(tmp) / "a.png")
        table = pd.DataFrame([{"przykład": "t", "model": "m", "warunek": w, "token": k, "p": 0.5}
                              for w in ("czysty", "szum") for k in ("Yes", "No")])
        bt.plot_probs(table, Path(tmp) / "p.png")
        assert all((Path(tmp) / f).stat().st_size > 0 for f in ("m.png", "a.png", "p.png"))
        assert len(first) == t2.N_LAYER * len(run.rows)
        summary = bt.summarize([{**result, "model": "boolq"}], min_te=0.0)
        assert len(summary) == len(ct.STREAMS) and "ostatni token: max IE/TE" in summary.columns


def test_trace_example_any_prompt():
    """Punkt 3a: dowolny przykład, wybrane tokeny szumu (fraza albo indeksy)."""
    _, backend, _ = tiny_backend()
    with tempfile.TemporaryDirectory() as tmp:
        run, probs, traces = bt.trace_example(
            backend, "is water wet", "Water is wet.", [1], bt.CLF_FORMATS["pair_qp"], tmp,
            "any", streams=("block_output",), n_samples=2)
        assert run.enc.subj_pos == [1] and set(traces) == {"block_output"}
        assert len(traces["block_output"]) == t2.N_LAYER * len(run.rows)
        assert {"p_no_clean", "p_yes_clean", "p_no_corr", "p_yes_corr"} == set(probs)


def test_guess_entities():
    assert bt.guess_entities(Q, P) == ["persian gulf"]
    assert bt.guess_entities("is it a sea", "It is a sea.") == []


# -------------------------------------------------------- testy na prawdziwym modelu

def run_model_checks(backend, run, tol=1e-5):
    """R3: niezmienniki na prawdziwym modelu.

    Przebieg czysty liczony jest w tym samym batchu co interwencje, więc zgodność ma być
    praktycznie dokładna. Osobny wiersz mierzy wpływ rozmiaru batcha na wynik w fp16.
    """
    model, enc, readout = backend.model, run.enc, backend.readout
    kwargs = dict(readout=readout, n_samples=bt.N_SAMPLES)
    last, n_layer = len(enc.tokens) - 1, model.config.n_layer
    with torch.no_grad():
        repeated = enc.inputs["input_ids"].repeat(bt.N_SAMPLES, 1)
        clean = readout(model(input_ids=repeated).last_hidden_state)
    corrupted = ct.corrupted_probs(model, enc, **kwargs)
    rows = []

    def add(name, a, b, limit=tol):
        diff = (a - b).abs().max().item()
        rows.append({"test": name, "max |różnica|": diff, "próg": limit, "zaliczony": diff < limit})

    add("precyzja fp16: czysty w batchu 1 i 10",
        ct.clean_probs(model, enc, readout=readout)[None], clean, limit=2e-3)
    add("szum zerowy = czysty",
        ct.corrupted_probs(model, enc, noise_level=0.0, **kwargs), clean)
    add("warstwa 0, wszystkie tokeny = czysty",
        ct.restored_probs(model, enc, "block_output", 0, list(range(last + 1)), **kwargs), clean)
    add("ostatnia warstwa, ostatni token = czysty",
        ct.restored_probs(model, enc, "block_output", n_layer - 1, [last], **kwargs), clean)
    if min(enc.subj_pos) > 0:
        add("pozycja przed szumem = zaszumiony",
            ct.restored_probs(model, enc, "mlp_activation", 20, [0], **kwargs), corrupted)
    add("to samo ziarno = ten sam wynik", ct.corrupted_probs(model, enc, **kwargs), corrupted)
    for stream in ct.STREAMS:  # zapamiętane aktywacje czyste kontra osobny przebieg źródłowy
        cache = ct.collect_clean(model, enc, stream, bt.N_SAMPLES)
        for layer in (5, 20, 40):
            positions = [enc.subj_pos[-1]]
            add(f"cache = przebieg źródłowy ({stream}, warstwa {layer})",
                ct.restored_probs(model, enc, stream, layer, positions, clean_cache=cache, **kwargs),
                ct.restored_probs(model, enc, stream, layer, positions, **kwargs))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    failed = 0
    for name, test in [(n, f) for n, f in globals().items() if n.startswith("test_")]:
        try:
            test()
            print(f"OK    {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\nNiezaliczone: {failed}")
    sys.exit(1 if failed else 0)
