# Plan: Część I, punkt 3 — Causal Tracing na BoolQ (`gpt2-xl` i `utahnlp/boolq_gpt2-xl_seed-1`)

## 0. Co ma powstać

- Kod, któremu można podać dowolne pytanie (z pasażem) i wskazać tokeny do zaszumienia (3a, 3c).
- Dla każdego przebiegu `P(Yes)` i `P(No)` (3b).
- 10 przykładów z BoolQ × 2 modele × 3 strumienie, tabela prawdopodobieństw, wykres zbiorczy (3d).
- Porównanie z punktem 2 i między modelami oraz odpowiedzi na 2 pytania pomocnicze.

## 1. Ustalenia (sprawdzone przed planem)

| Co | Ustalenie |
|---|---|
| Model BoolQ | `GPT2ForSequenceClassification`, `id2label {0: False, 1: True}`, `pad_token_id` 50256, float32. **Nie ma głowy językowej**, więc nie ma tokenów „Yes”/„No” |
| Format wejścia modelu BoolQ | **Nieznany** — karta modelu to pusty szablon |
| Pliki modelu | 4,96 GB + 1,27 GB + tokenizer. Nie ma go na dysku (wolne 246 GB) |
| BoolQ | `question`, `answer` (bool), `passage`; train 9427, validation 3270 (True 2033, False 1237, więc baza „zawsze True” to 62,2%); CC BY-SA 3.0 |
| Długości (validation, znaki) | pytanie: mediana 42; pasaż: mediana 496, maksimum 4781 |
| Odczyt klasyfikatora | `score` nałożony na `clf.transformer` daje wynik identyczny z całym modelem; dotychczasowe funkcje `pyvene` działają na `clf.transformer` (sprawdzone na małym losowym modelu) |
| `gpt2-xl` na tak/nie | 8 moich pytań **bez pasażu** (nie z BoolQ): trafione 5, różnica logitów Yes−No od −0,9 do +1,4; szum na podmiocie zmienia ją o 0,04–0,48 |
| Koszt, fp16, 10 próbek | na komórkę (token × warstwa × strumień): ok. 0,15 s przy 30 tokenach, 0,38 s przy 100, 0,85 s przy 200 |
| fp32 | przy 100 tokenach ok. 1,2 s na komórkę; większy batch gwałtownie zwalnia (zapewne przepełnienie 8 GB) |
| fp16 kontra fp32 | kilka komórek: różnica prawdopodobieństw do 0,00045 |
| Łączenie pozycji w batch | nie przyspiesza: ok. 5000 tokenów/s niezależnie od rozmiaru |

**Wniosek z wiersza o `gpt2-xl`:** efekty dla modelu bazowego będą prawdopodobnie dużo słabsze i bardziej zaszumione niż w punkcie 2. To trzeba zaplanować, a nie odkryć po nocy obliczeń.

## 2. Decyzje projektowe

1. **„Yes”/„No” dla klasyfikatora:** `P(True)` traktuję jako „Yes”, `P(False)` jako „No”. Odczyt przez embeddingi (logit lens) pominąć albo dać tylko jako ciekawostkę: dostrajanie uczyło głowę `score`, nie wyjście językowe. **Warto potwierdzić tę interpretację u prowadzącego.**
2. **`gpt2-xl`:** `P(Yes) = P(" Yes") + P(" yes")`, `P(No)` analogicznie. Zapisujemy obie wartości surowe; wykres pokazuje `P(Yes) / (P(Yes) + P(No))`.
3. **Co szumić:** domyślnie wszystkie wystąpienia podmiotu (pytanie i pasaż). Inaczej model odczyta nazwę z czystej wzmianki w pasażu. Wariant „tylko w pytaniu” dla 2–3 przykładów jako porównanie.
4. **Precyzja:** fp16, `use_cache=False`, jeden model w pamięci naraz.

## 3. Struktura kodu

```
causal_tracing.py        # mała zmiana: parametr readout (domyślnie jak dziś), śledzenie listy "wierszy"
boolq_tracing.py         # dane, formaty wejścia, odczyty, pozycje, przesiew, wykresy
test_boolq_tracing.py    # testy na małych modelach (CPU) i testy modeli
run_boolq.py             # długie obliczenia, wznawialne
Zadanie4_pkt3.ipynb      # przesiew, testy, wczytanie wyników, wykresy, analiza
results_pkt3/
```

Oba modele sprowadzają się do `GPT2Model` + funkcji odczytu o kolumnach `[No, Yes]`:

```python
def lm_readout(model, tokenizer):
    yes = [tokenizer.encode(t)[0] for t in (" Yes", " yes")]
    no = [tokenizer.encode(t)[0] for t in (" No", " no")]
    def readout(hidden):
        p = ct.next_token_probs(model, hidden)
        return torch.stack([p[:, no].sum(-1), p[:, yes].sum(-1)], dim=-1)
    return readout

def classifier_readout(clf):          # interwencje na clf.transformer
    def readout(hidden):              # ostatni token = ten, który czyta klasyfikator (bez paddingu)
        return torch.softmax(clf.score(hidden[:, -1, :]), dim=-1)
    return readout
```

Wszystkie wystąpienia podmiotu (sprawdzone):

```python
def find_all_positions(tokenizer, text, phrase):
    offsets = tokenizer(text, return_offsets_mapping=True)["offset_mapping"]
    pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"      # całe słowa
    spans = [m.span() for m in re.finditer(pattern, text, re.IGNORECASE)]
    positions = []
    for i, (a, b) in enumerate(offsets):
        while a < b and text[a].isspace():
            a += 1
        if any(a < end and b > start for start, end in spans):
            positions.append(i)
    return positions
```

Interfejs dla dowolnego przykładu:

```python
trace_boolq(model_key, question, passage, noise=["persian gulf"])   # frazy
trace_boolq(model_key, question, passage, noise=[3, 4, 17])         # albo indeksy tokenów
```

Brak frazy w tekście ma kończyć się błędem, nie cichym brakiem szumu. Pytania BoolQ są pisane małymi literami, więc ta sama nazwa dzieli się w pytaniu i w pasażu na inne tokeny.

## 4. Bramka: format wejścia i dobór przykładów

### 4.1. Format modelu BoolQ (przed czymkolwiek innym)

Policz dokładność na 200–500 przykładach z validation dla kandydatów:

- `tokenizer(question, passage)` (sklejenie pary),
- `tokenizer(passage, question)`,
- `"question: {q} passage: {p}"`,
- `"{p} {q}?"`.

Przyjmij najlepszy tylko, jeśli ma co najmniej 75% (mój próg; baza to 62,2%). **Jeśli żaden nie przekracza progu, stop i pytanie do prowadzącego** — mapy z modelu karmionego złym formatem nic nie znaczą.

### 4.2. Prompt dla `gpt2-xl`

Porównaj na tym samym podzbiorze: `"{p}\nQuestion: {q}?\nAnswer:"`, wersję z „Answer yes or no” i ewentualnie 2 przykłady demonstracyjne (wydłużają wejście, więc i obliczenia).

### 4.3. Dziesięć przykładów (kryteria ustalone przed oglądaniem map)

1. Całe wejście do ok. 90 tokenów.
2. Pytanie o nazwaną encję, która występuje też w pasażu.
3. Model BoolQ odpowiada poprawnie; 5 odpowiedzi „tak” i 5 „nie”.
4. Dla `gpt2-xl` notuj, czy trafia. Docelowo co najmniej 6 z 10 trafionych przez oba modele, 1–2 z rozbieżnością jako przypadki ciekawe.
5. Automat wybiera ok. 30 kandydatów, podmiot oznaczasz ręcznie.
6. Szum ma zmieniać `P(poprawnej)` o co najmniej 0,1 w modelu BoolQ. Słaby efekt w `gpt2-xl` **nie** jest powodem odrzucenia, tylko wynikiem do opisania.

Tabela przesiewu pokazuje wszystkich kandydatów, także odrzuconych.

## 5. Obliczenia

### Które pozycje śledzić (ok. 20 wierszy zamiast ok. 90)

- każdy token podmiotu w pytaniu i w pasażu,
- pozostałe tokeny pytania,
- ostatni token,
- reszta pasażu w 4–5 ciągłych blokach przywracanych razem (opisanych jako bloki; ich natężeń nie porównywać z pojedynczymi tokenami).

Pozycji przed pierwszym zaszumionym tokenem nie liczyć: efekt jest zerowy z budowy modelu (potwierdzone testem T5 w punkcie 2).

### Szacowany czas

| Wariant (wejście ok. 90 tokenów, 10 przykładów × 2 modele) | Czas |
|---|---|
| wszystkie pozycje, 10 próbek | ok. 24 h |
| **ok. 20 wierszy, 10 próbek (zalecane)** | **ok. 5–6 h**, na noc |
| ok. 20 wierszy, 5 próbek | ok. 3 h (nie mierzone) |

To szacunki z pomiaru pojedynczych komórek. Najpierw jeden pełny przykład z pomiarem czasu. Na noc: zasilacz i wyłączone usypianie.

### Miary

- Zapis na komórkę: `P(No)`, `P(Yes)`.
- `TE = P_clean − P_corr`, `IE = P_rest − P_corr` dla poprawnej odpowiedzi; zapisywać też różnicę logitów, bo klasyfikator może się nasycać.
- `IE/TE` tylko gdy `|TE| >= 0,1`; inaczej surowe `IE`.
- Poziom szumu: porównać `3σ` embeddingów w obu modelach ze stałą 0,1346; jeśli różnią się o ponad 10%, liczyć osobno i to opisać.

## 6. Plan testów

| ID | Test | Oczekiwany wynik |
|---|---|---|
| U1 | `find_all_positions`: wielkość liter, wiele wystąpień, całe słowa, brak frazy | zgodne tokeny; błąd przy braku |
| U2 | budowa wejścia dla każdego formatu | poprawne zakresy tokenów pytania i pasażu |
| U3 | odczyt klasyfikatora kontra `clf(**x).logits` | identyczne |
| U4 | `pyvene` na `clf.transformer` kontra ręczne haki, 3 strumienie | różnica < 1e-6 |
| U5 | odczyt Yes/No z `gpt2-xl` kontra ręczne sumowanie | kolumny `[No, Yes]` |
| U6 | wiersz z blokiem pozycji kontra ręczne haki | różnica < 1e-6 |
| U7 | zmiana modelu, formatu, pozycji lub precyzji | cache przeliczony |
| R0 | wczytanie modelu BoolQ | brak brakujących i nadmiarowych wag |
| R1 | bramka formatu (4.1) | dokładność ≥ 75% |
| R2 | zamienione etykiety | wyraźnie gorsza dokładność |
| R3 | szum 0; warstwa 0 wszystkie pozycje; ostatnia warstwa ostatni token; pozycja przed szumem | = clean, clean, clean, corrupted |
| R4 | regresja: testy punktu 2 i jeden jego przykład nowym kodem w fp32 | zgodne z `results/csv` (≤ 1e-4) |
| R5 | jedna pełna mapa fp16 kontra fp32 | różnica ≤ 1e-3 |
| R6 | komplet wierszy, brak NaN, powtarzalność | tak |
| W | oględziny wykresów | etykiety i skale poprawne |

## 7. Wykresy i analiza

- **Na przykład jedna figura:** 2 wiersze (modele) × 3 kolumny (strumienie), wspólna skala. Efekt bywa ujemny, więc skala rozbieżna ze środkiem w `P_corr`.
- **Tabela (3b):** pytanie, poprawna odpowiedź, `P(Yes)`/`P(No)` czyste i zaszumione dla obu modeli.
- **Zbiorczo:** średni efekt według roli (podmiot w pytaniu, podmiot w pasażu, reszta pytania, reszta pasażu, ostatni token), modele obok siebie i obok wyników z punktu 2.
- **Dodatkowo:** wariant „szum tylko w pytaniu”; `gpt2-xl` na samych pytaniach bez pasażu (tanie, najbliższe punktowi 2); zmiana wag na warstwę, `‖W_boolq − W_base‖ / ‖W_base‖`, liczona tensor po tensorze przez `safetensors` — twardy argument do pytania pomocniczego 1.

## 8. Hipotezy do pytań pomocniczych (do sprawdzenia, nie do przepisania)

**Dlaczego modele różnią się?** Dostrajanie zmieniło wagi tak, by na ostatnim tokenie powstawała decyzja True/False, a głowa czyta tylko ten stan. Można się spodziewać wyraźniejszego miejsca późnego i uwagi czytającej pasaż; w modelu bazowym efekty słabe i rozmyte, bo odpowiedź tak/nie słabo zależy od encji.

**Czym różnią się od punktu 2?** Tam model przywoływał jeden fakt o podmiocie. Tu porównuje pytanie z pasażem, a informacja ma kilka źródeł. Można się spodziewać mniejszego `TE`, słabszego skupienia w MLP na ostatnim tokenie podmiotu i większej roli uwagi.

Jeśli wyniki temu przeczą, opisz wyniki.

## 9. Kolejność, „gotowe” i ryzyka

1. Zgoda na pobranie: `model-00001-of-00002.safetensors` (4,96 GB), `model-00002-of-00002.safetensors` (1,27 GB) i pliki tokenizera z `huggingface.co/utahnlp/boolq_gpt2-xl_seed-1`; BoolQ (kilka MB) z `huggingface.co/datasets/google/boolq`.
2. Kod i testy U1–U7 (CPU, bez pobierania).
3. Pobranie, R0–R2 (bramka).
4. Przesiew i ustalenie 10 przykładów.
5. R3–R5, potem jeden przykład z pomiarem czasu.
6. Pełne obliczenia, R6.
7. Wykresy, analiza, „Restart & Run All”.

| Ryzyko | Co wtedy |
|---|---|
| Nie da się odtworzyć formatu wejścia | stop, pytanie do prowadzącego |
| `TE` w `gpt2-xl` bliskie zera | opisać jako wynik; surowe `IE`, więcej próbek dla 2–3 przykładów |
| Prowadzący rozumie „Yes/No” inaczej | funkcja odczytu jest wymienna, obliczenia dla klasyfikatora trzeba powtórzyć |
| Za długo | 5 próbek albo co druga warstwa dla `mlp_activation` i `attention_output` |
| GPU zajęte przez inny kernel | zwolnić przed startem |
