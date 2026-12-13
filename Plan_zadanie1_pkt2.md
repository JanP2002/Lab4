# Plan: Część I, punkt 2 — Causal Tracing na własnych przykładach (`gpt2-xl`)

## 0. Co ma powstać

- 5 różnych przykładów faktograficznych, szum **tylko na tokenach podmiotu**.
- Dla każdego 3 mapy aktywacji (`block_output`, `mlp_activation`, `attention_output`), razem 15 wykresów.
- Tabela: przykład, tokeny, P_clean, P_corrupted, najsilniejsze (warstwa, token) w każdym strumieniu.
- Odpowiedzi na 3 pytania pomocnicze, oparte na własnych wynikach.

## 1. Stan wyjściowy

| Element | Stan |
|---|---|
| Środowisko | conda `gsn-gpu`: Python 3.10.19, torch 2.10.0+cu128, transformers 5.20.2, pyvene 0.1.8, plotnine 0.15.9 |
| Model | `gpt2-xl` jest w cache Hugging Face |
| GPU | RTX 5060 Laptop, 8 GB. Podczas sprawdzania 6,3 GB zajmował proces Pythona z `gsn-gpu` (zapewne kernel notebooka). Drugi egzemplarz modelu się nie zmieści |
| Zgodność | Na małym losowym GPT-2 (CPU) `pyvene` dał wyniki identyczne z ręcznymi hakami PyTorch dla 3 strumieni. Na `gpt2-xl` tego nie sprawdzono |
| Punkt 1 | W zapisanej wersji notebooka komórki od `NoiseIntervention` w dół nie mają numerów wykonania; widoczne wyniki pochodzą od autorów |
| Pułapka | Brak folderu `tutorial_data/`, więc `df.to_csv` wywali się dopiero po policzeniu pierwszego strumienia |

**Najpierw domknij punkt 1:** dodaj `os.makedirs("tutorial_data", exist_ok=True)`, uruchom cały notebook i zachowaj trzy pliki CSV dla Space Needle. Będą wzorcem do testu regresji.

## 2. Co w notebooku jest wpisane na sztywno

| W notebooku | Problem | Zmiana |
|---|---|---|
| `prng(1, 4, embed_dim)` | szum tylko dla 4 tokenów podmiotu | kształt szumu z `base.shape` |
| `[[[0, 1, 2, 3]]]` | podmiot musi stać na początku | pozycje wyznaczane z tekstu |
| `range(7)` | stała długość zdania | `range(len(tokens))` |
| `token = " Seattle"` | jedna odpowiedź | parametr przykładu |
| `custom_labels`, `breaks`, `limits`, `p(Seattle)` | opisy jednego zdania | generowane z tokenów |
| `pyvene_rome_{stream}.csv/pdf` | kolejne przykłady nadpiszą pliki | identyfikator przykładu w nazwie |
| automatyczna skala kolorów | strumieni nie da się porównać wzrokowo | wspólne `limits` w obrębie przykładu |

## 3. Struktura plików

```
Lab4/
  causal_tracing.py        # funkcje
  test_causal_tracing.py   # testy na małym modelu, CPU, zwykłe asserty (pytest nie jest zainstalowany)
  Zadanie4_pkt2.ipynb      # uruchomienia, testy na gpt2-xl, wykresy, analiza
  results/                 # CSV i wykresy
```

`Causal_Tracing.ipynb` zostaje jako dowód wykonania punktu 1.

## 4. Przykłady

Tokenizację i pozycje sprawdziłem tokenizerem `gpt2-xl`; każda odpowiedź to jeden token. **Nie sprawdziłem, czy model zna te fakty** — to robi krok 5.3.

| # | Relacja | Prompt | Podmiot (pozycje) | Odpowiedź |
|---|---|---|---|---|
| 1 | muzyk → instrument | `Miles Davis plays the` | `M·iles· Davis` (0–2) | ` trumpet` |
| 2 | zabytek → miasto | `The Colosseum is located in the city of` | `The· Col·os·se·um` (0–4) | ` Rome` |
| 3 | osoba → język | `The mother tongue of Angela Merkel is` | ` Angela· Merkel` (4–5) | ` German` |
| 4 | kraj → stolica | `The capital of Japan is` | ` Japan` (3) | ` Tokyo` |
| 5 | produkt → firma | `The iPhone was developed by` | ` iPhone` (1) | ` Apple` |

Zapas: `LeBron James professionally plays the sport of` → ` basketball`; `The official language of Brazil is` → ` Portuguese`; `Microsoft was founded by Bill` → ` Gates`; `The Eiffel Tower is located in the city of` → ` Paris`.

Zestaw celowo ma podmioty jedno- i wielotokenowe, na początku i w środku zdania. „The” przy Colosseum wliczam do podmiotu tak jak w tutorialu („The Space Needle”). W przykładzie 3 model może zgadywać z samego brzmienia nazwiska — warto to odnotować w analizie.

## 5. Implementacja krok po kroku

### 5.1. Funkcje kluczowe

Pozycje podmiotu:

```python
def find_subject_positions(tokenizer, prompt, subject):
    enc = tokenizer(prompt, return_offsets_mapping=True)
    start = prompt.index(subject)
    end = start + len(subject)
    positions = []
    for i, (a, b) in enumerate(enc["offset_mapping"]):
        while a < b and prompt[a].isspace():   # token GPT-2 zawiera spację przed słowem
            a += 1
        if a < end and b > start:
            positions.append(i)
    return positions
```

Szum o dowolnej długości, z ziarnem (dla `seed=1` i 4 tokenów daje ten sam szum co oryginał):

```python
def make_noise_cls(seed, noise_level=0.13462981581687927):
    class SubjectNoise(ConstantSourceIntervention, LocalistRepresentationIntervention):
        def __init__(self, embed_dim, **kwargs):
            super().__init__()
            self.interchange_dim = embed_dim

        def forward(self, base, source=None, subspaces=None):
            noise = np.random.RandomState(seed).randn(*base.shape)
            base[..., : self.interchange_dim] += torch.from_numpy(noise).to(base) * noise_level
            return base

    return SubjectNoise
```

Przebieg z przywróceniem (w `restore_corrupted_with_interval_config` zamień `NoiseIntervention` na klasę z fabryki):

```python
n = len(config.representations) - 1
with torch.no_grad():
    _, out = IntervenableModel(config, gpt)(
        inputs,
        [None] + [inputs] * n,
        {"sources->base": ([None] + [[[pos]]] * n,
                           [[subj_pos]] + [[[pos]]] * n)},
    )
prob = embed_to_distrib(gpt, out.last_hidden_state, logits=False)[0, -1, answer_id].item()
```

Pozostałe funkcje:

- `run_clean(example)` → P_clean i top-10.
- `run_corrupted(example, positions, seed)` → P_corrupted.
- `trace(example, stream, seeds)` → tabela `layer, pos, prob` (średnia po ziarnach); okno 1 dla `block_output`, 10 dla pozostałych.
- `plot_trace(df, tokens, subj_pos, answer, stream, vmax)` → PNG i PDF; tokeny podmiotu z `*`.

### 5.2. Testy na małym modelu (przed `gpt2-xl`)

Mały losowy `GPT2Model` (np. 6 warstw, wymiar 32), CPU, bez pobierania. Zakres w tabeli w sekcji 6.

### 5.3. Przesiew przykładów na `gpt2-xl`

Dla każdego kandydata policz top-10, P_clean i P_corrupted. Proponowane kryteria przyjęcia (moje progi, nie z listy zadań):

- poprawna odpowiedź jest na 1. miejscu,
- P_clean ≥ 0,3,
- szum zabiera co najmniej połowę P_clean (inaczej mapa będzie blada).

Odrzucony przykład zastąp zapasowym i opisz to jednym zdaniem w sprawozdaniu.

### 5.4. Pełny przebieg

- Najpierw jeden przykład, jedno ziarno, ze zmierzonym czasem.
- Zapis CSV po każdej parze (przykład, strumień); istniejący plik pomijaj, żeby dało się wznowić.
- Szacunek: `pyvene` robi osobny przebieg dla każdego źródła, co daje ok. 1100 przebiegów na pozycję tokenu, ok. 36 tys. dla 5 przykładów. Przy 20–30 ms na przebieg to 12–18 min na jedno ziarno. **Czasu nie zmierzyłem.**
- Notebook używa jednego ziarna. Artykuł ROME uśrednia 10 próbek szumu; sensowny kompromis to 3, a 10, jeśli czas pozwoli.

### 5.5. Wpływ pojedynczych tokenów podmiotu

Dwa uzupełniające się pomiary (dla przykładów 1–3):

1. **Zaszumienie jednego tokenu naraz** (`positions=[p]`): spadek P względem P_clean. Tanie, kilka przebiegów.
2. **Przywracanie** (z map): maksymalny efekt pośredni IE = P_restored − P_corrupted po warstwach, osobno dla każdej pozycji podmiotu.

### 5.6. Wykres zbiorczy

Znormalizowany efekt IE / (P_clean − P_corrupted), uśredniony po 5 przykładach, według roli tokenu: pierwszy / środkowe / ostatni token podmiotu, pierwszy po podmiocie, pozostałe, ostatni token zdania. Podmiot jednotokenowy licz jako „ostatni”. Przy 5 przykładach to ilustracja, nie statystyka.

## 6. Plan testów

| ID | Test | Oczekiwany wynik | Gdzie |
|---|---|---|---|
| T1 | tokeny z `find_subject_positions` po zdekodowaniu | równe łańcuchowi podmiotu | tokenizer, CPU |
| T2 | kształt wejścia interwencji szumu | `(1, liczba_tokenów_podmiotu, d)` | mały model |
| T3 | `pyvene` kontra ręczne haki, 3 strumienie, wszystkie pozycje | różnica < 1e-6 | mały model |
| T4 | `noise_level=0` | P_corrupted = P_clean | gpt2-xl |
| T5 | przywrócenie pozycji **przed** podmiotem (przykłady 3, 4, 5) | P = P_corrupted | gpt2-xl |
| T6 | `block_output`, warstwa 47, ostatnia pozycja | P = P_clean | gpt2-xl |
| T7 | `block_output`, warstwa 47, inna pozycja | P = P_corrupted | gpt2-xl |
| T8 | `block_output`, warstwa 0, wszystkie pozycje naraz | P = P_clean | gpt2-xl |
| T9 | to samo ziarno dwa razy | identyczny wynik | gpt2-xl |
| T10 | regresja: Space Needle nowym kodem, `seed=1` | CSV zgodne z przebiegiem z punktu 1; P_clean ≈ 0,976 (z Twojej komórki) | gpt2-xl |
| T11 | kompletność CSV | 48 × liczba tokenów wierszy, brak NaN, P w [0, 1] | po przebiegu |
| T12 | oględziny wykresów | wszystkie wiersze widoczne, `*` przy właściwych tokenach, wspólna skala | po przebiegu |

Dla porównań na `gpt2-xl` przyjmij tolerancję ok. 1e-4. Testy T4–T10 uruchamiaj w tym samym kernelu co eksperymenty, żeby nie ładować modelu drugi raz. T5–T7 wynikają z budowy modelu autoregresywnego, więc ich niezaliczenie oznacza błąd w kodzie, a nie ciekawe zjawisko.

## 7. Szkic odpowiedzi na pytania pomocnicze

### Na czym polega Causal Tracing?

Analiza mediacji na stanach ukrytych, w trzech przebiegach:

1. **czysty** — zapamiętujemy aktywacje i P(odpowiedź),
2. **zaszumiony** — do embeddingów podmiotu dodajemy szum gaussowski, P spada,
3. **z przywróceniem** — jak 2, ale w wybranym (warstwa, token) wstawiamy aktywację z przebiegu czystego.

Efekt całkowity TE = P_clean − P_corrupted, efekt pośredni IE = P_restored − P_corrupted. Duże IE oznacza, że dany stan przenosi informację potrzebną do odpowiedzi.

### Które tokeny podmiotu mają największy wpływ?

Hipoteza z artykułu ROME: **ostatni token podmiotu**, w środkowych warstwach. Potwierdź lub obal pomiarami z 5.5; odpowiedź może się różnić między przykładami.

### Dlaczego wzorce trzech strumieni się różnią?

- `block_output` to strumień rezydualny po całym bloku, czyli wszystko zebrane do tej warstwy. Przywrócenie go daje najsilniejszy efekt. Typowo widać dwa obszary: ostatni token podmiotu (wczesne i środkowe warstwy) oraz ostatni token zdania (późne warstwy).
- `mlp_activation` to tylko wkład MLP (po GELU, przed `c_proj`, wymiar 6400). Przywrócenie go jest równoważne przywróceniu wyjścia MLP. Oczekiwane skupienie: środkowe warstwy przy ostatnim tokenie podmiotu — przywoływanie faktu.
- `attention_output` to wkład uwagi. Oczekiwane skupienie: ostatni token zdania w dalszych warstwach — przeniesienie odnalezionej informacji na miejsce predykcji.
- Różnica metodyczna: `block_output` przywraca 1 warstwę, pozostałe okno do 10 warstw (przy brzegach mniej). Natężeń nie należy porównywać wprost.

To oczekiwania z literatury. W sprawozdaniu opisz to, co faktycznie wyjdzie, także odstępstwa.

## 8. Kolejność i definicja „gotowe”

1. Punkt 1 domknięty, CSV wzorcowe zapisane.
2. `causal_tracing.py` i testy T1–T3 zaliczone.
3. Przesiew; ustalona ostateczna piątka.
4. T4–T10 zaliczone.
5. Pilotaż z pomiarem czasu, potem pełny przebieg; T11.
6. Pomiary pojedynczych tokenów i wykres zbiorczy; T12.
7. Opis wyników i odpowiedzi w notebooku; „Restart & Run All” przechodzi bez błędów (z wczytywaniem gotowych CSV).

Funkcje z `causal_tracing.py` warto od razu pisać z parametrami `model`, `answer_ids` (lista) i `positions` — punkt 3 (BoolQ, „Yes”/„No”, dwa modele) będzie ich wymagał.
