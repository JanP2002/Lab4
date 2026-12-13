"""Testy modułu causal_tracing.

Testy na CPU (mały losowy GPT-2, bez pobierania), T1-T3 i niezmienniki:
    python test_causal_tracing.py
Testy na prawdziwym modelu (T4-T10) uruchamia notebook przez run_model_checks().
"""
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2Model

import causal_tracing as ct

N_LAYER, DIM = 6, 32


def tiny_model():
    torch.manual_seed(0)
    config = GPT2Config(n_layer=N_LAYER, n_embd=DIM, n_head=4, vocab_size=200,
                        bos_token_id=0, eos_token_id=0, attn_implementation="eager")
    return GPT2Model(config).eval()


def tiny_encoded():
    """7 tokenów, podmiot w środku zdania (pozycje 2-4)."""
    ids = torch.tensor([[5, 17, 42, 99, 7, 11, 3]])
    example = ct.Example("tiny", "test", "", "", "")
    return ct.Encoded(example=example, inputs={"input_ids": ids}, tokens=list("abcdefg"),
                      subj_pos=[2, 3, 4], answer_ids=[13])


# ------------------------------------------------- wzorzec: zwykłe haki PyTorch

def module_of(model, stream, layer):
    block = model.h[layer]
    return {"block_output": block, "mlp_activation": block.mlp.act,
            "attention_output": block.attn.resid_dropout}[stream]


@torch.no_grad()
def manual_probs(model, enc, stream=None, layer=0, positions=(), window=1,
                 n_samples=1, seed=1, noise_level=ct.NOISE_LEVEL):
    """To samo co restored_probs / corrupted_probs, ale bez pyvene."""
    inputs = {k: v.repeat(n_samples, 1) for k, v in enc.inputs.items()}
    layers = [] if stream is None else range(max(0, layer - window // 2),
                                             min(N_LAYER, layer - (-window // 2)))
    cache = {}
    handles = [module_of(model, stream, i).register_forward_hook(
        lambda m, args, out, i=i: cache.__setitem__(i, out.clone())) for i in layers]
    model(**inputs)
    for h in handles:
        h.remove()

    def add_noise(m, args, out):
        out = out.clone()
        noise = np.random.RandomState(seed).randn(n_samples, len(enc.subj_pos), DIM)
        out[:, enc.subj_pos] += (torch.from_numpy(noise) * noise_level).to(out)
        return out

    handles = [model.drop.register_forward_hook(add_noise)]  # wyjście = wejście warstwy 0
    for i in layers:
        def patch(m, args, out, i=i):
            out = out.clone()
            out[:, list(positions)] = cache[i][:, list(positions)]
            return out
        handles.append(module_of(model, stream, i).register_forward_hook(patch))
    probs = ct.next_token_probs(model, model(**inputs).last_hidden_state)
    for h in handles:
        h.remove()
    return probs


def assert_close(a, b, what, tol=1e-6):
    diff = (a - b).abs().max().item()
    assert diff < tol, f"{what}: max |różnica| = {diff:.2e}"


# ----------------------------------------------------------------------- testy CPU

def test_t1_subject_positions():
    tokenizer = AutoTokenizer.from_pretrained("gpt2-xl", local_files_only=True)
    for example in [ct.SPACE_NEEDLE] + ct.CANDIDATES + ct.BACKUPS:
        enc = ct.encode(tokenizer, example)
        ids = enc.inputs["input_ids"][0].tolist()
        decoded = tokenizer.decode([ids[p] for p in enc.subj_pos]).strip()
        assert decoded == example.subject, (example.key, decoded)
    assert ct.encode(tokenizer, ct.SPACE_NEEDLE).subj_pos == [0, 1, 2, 3]
    assert ct.find_subject_positions(tokenizer, "The capital of Japan is", "Japan") == [3]
    try:
        ct.find_subject_positions(tokenizer, "The capital of Japan is", "France")
    except ValueError:
        pass
    else:
        raise AssertionError("brak podmiotu w prompcie powinien dać ValueError")


def test_t2_noise_shape_and_original_values():
    noise_cls = ct.make_noise_cls(seed=1)
    out = noise_cls(embed_dim=1600).forward(torch.zeros(1, 4, 1600))
    # dokładnie tak liczył szum tutorial: float64 * stała, dodane do float32
    expected = torch.zeros(1, 4, 1600)
    expected += torch.from_numpy(np.random.RandomState(1).randn(1, 4, 1600)) * ct.NOISE_LEVEL
    assert torch.equal(out, expected)
    assert noise_cls(embed_dim=8).forward(torch.zeros(3, 2, 8)).shape == (3, 2, 8)
    # pierwsza próbka z batcha = jedyna próbka bez batcha
    many = noise_cls(embed_dim=8).forward(torch.zeros(5, 2, 8))
    one = noise_cls(embed_dim=8).forward(torch.zeros(1, 2, 8))
    assert torch.equal(many[0], one[0])


def test_t3_corrupted_matches_manual_hooks():
    model, enc = tiny_model(), tiny_encoded()
    for n_samples in (1, 3):
        a = ct.corrupted_probs(model, enc, n_samples=n_samples, noise_level=0.5)
        b = manual_probs(model, enc, n_samples=n_samples, noise_level=0.5)
        assert a.shape == (n_samples, 200)
        assert_close(a, b, f"corrupted, próbek {n_samples}")
    clean = ct.clean_probs(model, enc)
    assert (a[0] - clean).abs().max() > 1e-4, "szum nic nie zmienił"


def test_t3_restored_matches_manual_hooks():
    model, enc = tiny_model(), tiny_encoded()
    windows = {"block_output": 1, "mlp_activation": 4, "attention_output": 4}
    biggest_effect = 0.0
    for n_samples in (1, 3):
        corrupted = manual_probs(model, enc, n_samples=n_samples, noise_level=0.5)
        for stream, window in windows.items():
            for layer in range(N_LAYER):
                for pos in range(len(enc.tokens)):
                    kwargs = dict(window=window, n_samples=n_samples, noise_level=0.5)
                    a = ct.restored_probs(model, enc, stream, layer, [pos], **kwargs)
                    b = manual_probs(model, enc, stream, layer, [pos], **kwargs)
                    assert_close(a, b, f"{stream} L{layer} P{pos} n={n_samples}")
                    biggest_effect = max(biggest_effect, (a - corrupted).abs().max().item())
    assert biggest_effect > 1e-4, "przywracanie nigdy niczego nie zmieniło"


def test_invariants_on_tiny_model():
    model, enc = tiny_model(), tiny_encoded()
    clean = ct.clean_probs(model, enc)[None]
    corrupted = ct.corrupted_probs(model, enc, noise_level=0.5)
    assert_close(ct.corrupted_probs(model, enc, noise_level=0.0), clean, "szum zerowy")
    for stream in ct.STREAMS:
        for pos in range(enc.subj_pos[0]):
            out = ct.restored_probs(model, enc, stream, 2, [pos], noise_level=0.5)
            assert_close(out, corrupted, f"przed podmiotem, {stream}, pozycja {pos}")
    everything = list(range(len(enc.tokens)))
    out = ct.restored_probs(model, enc, "block_output", 0, everything, noise_level=0.5)
    assert_close(out, clean, "warstwa 0, wszystkie pozycje")


def test_token_roles():
    roles = ct.token_roles(7, [2, 3, 4])
    assert roles == [None, None, "pierwszy token podmiotu", "środkowe tokeny podmiotu",
                     "ostatni token podmiotu", "pierwszy po podmiocie", "ostatni token zdania"]
    assert ct.token_roles(5, [3]) == [None, None, None, "ostatni token podmiotu",
                                      "ostatni token zdania"]


def test_cache_and_plots():
    model, enc = tiny_model(), tiny_encoded()
    with tempfile.TemporaryDirectory() as tmp:
        first = ct.cached_trace(model, enc, "block_output", tmp, n_samples=2, progress=False)
        stamp = (Path(tmp) / "tiny_block_output.csv").stat().st_mtime_ns
        again = ct.cached_trace(model, enc, "block_output", tmp, n_samples=2, progress=False)
        assert (Path(tmp) / "tiny_block_output.csv").stat().st_mtime_ns == stamp
        assert len(first) == N_LAYER * len(enc.tokens)
        pd.testing.assert_frame_equal(first, again, check_exact=False, atol=1e-9)
        changed = ct.cached_trace(model, enc, "block_output", tmp, n_samples=3, progress=False)
        assert (changed["prob"] - first["prob"]).abs().max() > 0, "stary plik użyty ponownie"

        traces = {s: ct.trace(model, enc, s, n_samples=1, progress=False) for s in ct.STREAMS}
        p_clean = ct.clean_probs(model, enc)[13].item()
        p_corr = ct.corrupted_probs(model, enc)[0, 13].item()
        result = {"enc": enc, "p_clean": p_clean, "p_corr": p_corr, "traces": traces}
        assert len(ct.summarize([result])) == 3
        ct.plot_trace(first, enc, "block_output", 1.0, Path(tmp) / "t.png")
        ct.plot_aggregate(ct.aggregate_by_role([result]), Path(tmp) / "a.png")
        table = ct.single_token_effects(model, result, n_samples=1)
        assert len(table) == len(enc.subj_pos)
        ct.plot_single_tokens(table, Path(tmp) / "s.png")
        assert all((Path(tmp) / f).stat().st_size > 0 for f in ("t.png", "a.png", "s.png"))


# ------------------------------------------------------- testy na prawdziwym modelu

def run_model_checks(model, tokenizer, device, examples, reference_dir=None,
                     n_samples=10, tol=1e-4):
    """T4-T10. Zwraca tabelę: test, opis, max |różnica|, zaliczony."""
    last_layer = model.config.n_layer - 1
    diffs = {k: [] for k in ("T4", "T5", "T6", "T7", "T8", "T9")}

    def gap(a, b):
        return (a - b).abs().max().item()

    for example in examples:
        enc = ct.encode(tokenizer, example, device)
        ids = enc.answer_ids
        last = len(enc.tokens) - 1
        clean = ct.clean_probs(model, enc)[ids]
        corrupted = ct.corrupted_probs(model, enc, n_samples=n_samples)[:, ids]
        zero = ct.corrupted_probs(model, enc, noise_level=0.0)[:, ids]
        diffs["T4"].append(gap(zero, clean))
        for pos in range(enc.subj_pos[0]):
            for stream in ct.STREAMS:
                for layer in (0, 24, last_layer):
                    out = ct.restored_probs(model, enc, stream, layer, [pos],
                                            n_samples=n_samples)[:, ids]
                    diffs["T5"].append(gap(out, corrupted))
        out = ct.restored_probs(model, enc, "block_output", last_layer, [last],
                                n_samples=n_samples)[:, ids]
        diffs["T6"].append(gap(out, clean))
        out = ct.restored_probs(model, enc, "block_output", last_layer, [last - 1],
                                n_samples=n_samples)[:, ids]
        diffs["T7"].append(gap(out, corrupted))
        out = ct.restored_probs(model, enc, "block_output", 0, list(range(last + 1)),
                                n_samples=n_samples)[:, ids]
        diffs["T8"].append(gap(out, clean))
        diffs["T9"].append(gap(
            ct.corrupted_probs(model, enc, n_samples=n_samples)[:, ids], corrupted))

    names = {
        "T4": "szum zerowy: P_corrupted = P_clean",
        "T5": "przywrócenie pozycji przed podmiotem nic nie zmienia",
        "T6": "ostatnia warstwa, ostatni token: P = P_clean",
        "T7": "ostatnia warstwa, inny token: P = P_corrupted",
        "T8": "warstwa 0, wszystkie tokeny: P = P_clean",
        "T9": "to samo ziarno daje ten sam wynik",
    }
    rows = [{"test": k, "opis": names[k], "porównań": len(v), "max |różnica|": max(v),
             "zaliczony": max(v) < tol} for k, v in diffs.items()]

    # T10: regresja względem CSV zapisanych przez oryginalny kod tutorialu (punkt 1)
    if reference_dir is not None:
        enc = ct.encode(tokenizer, ct.SPACE_NEEDLE, device)
        worst, count = 0.0, 0
        for stream in ct.STREAMS:
            reference = pd.read_csv(Path(reference_dir) / f"pyvene_rome_{stream}.csv")
            new = ct.trace(model, enc, stream, n_samples=1, seed=1, progress=False)
            merged = reference.merge(new, on=["layer", "pos"], suffixes=("_ref", "_new"))
            assert len(merged) == len(reference) == len(new)
            worst = max(worst, (merged["prob_ref"] - merged["prob_new"]).abs().max())
            count += len(merged)
        rows.append({"test": "T10", "opis": "Space Needle: zgodność z kodem tutorialu",
                     "porównań": count, "max |różnica|": worst, "zaliczony": worst < tol})
    return pd.DataFrame(rows)


def check_trace_complete(results, n_layer=48):
    """T11: komplet wierszy, brak NaN, prawdopodobieństwa w [0, 1]."""
    for r in results:
        for stream, df in r["traces"].items():
            expected = n_layer * len(r["enc"].tokens)
            assert len(df) == expected, (r["enc"].example.key, stream, len(df), expected)
            assert df["prob"].notna().all()
            assert df["prob"].between(0, 1).all()
    return True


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
