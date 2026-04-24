# Szkic projektu architektury systemu AI
**Laboratorium: Sztuczna Inteligencja 2025/2026**

**Temat:** System AI do analizy sentymentu recenzji filmowych

---

## 1. Problem do rozwiązania

Celem projektu jest automatyczna klasyfikacja recenzji filmowych pod względem emocjonalnego wydźwięku (sentymentu). System ma za zadanie określić, czy dana recenzja jest pozytywna czy negatywna, bez potrzeby ręcznego przeglądania treści przez człowieka.

Analiza sentymentu znajduje szerokie zastosowanie w praktyce — serwisy streamingowe, portale filmowe czy studia produkcyjne mogą wykorzystywać tego rodzaju systemy do automatycznego monitorowania opinii widzów na dużą skalę, co pozwala zaoszczędzić czas i zasoby ludzkie.

---

## 2. Rozwiązanie przy użyciu sztucznej inteligencji

System wykorzystuje pretrenowany model językowy oparty na architekturze Transformer (DistilBERT) do klasyfikacji tekstu. Proces działania systemu obejmuje:

- Pobranie tekstu recenzji od użytkownika.
- Tokenizację tekstu — podział na podjednostki (tokeny) zrozumiałe dla modelu.
- Przesłanie stokenizowanego tekstu do modelu w celu uzyskania predykcji.
- Zwrócenie wyniku: etykiety sentymentu (POZYTYWNY / NEGATYWNY) wraz z poziomem pewności predykcji (0–1).

---

## 3. Wykorzystany model i architektura

Użyty zostanie gotowy, pretrenowany model dostępny publicznie w repozytorium Hugging Face. Wybrano gotowy model, ponieważ zadanie klasyfikacji tekstu jest dobrze zbadanym problemem, a dostępne modele osiągają wysoką dokładność bez konieczności samodzielnego trenowania.

- **Nazwa modelu:** `distilbert/distilbert-base-uncased-finetuned-sst-2-english`
- **Typ modelu:** Model oparty na architekturze Transformer (DistilBERT — skompresowana wersja BERT), dostosowany do klasyfikacji sekwencji tekstu (`DistilBertForSequenceClassification`)
- **Źródło:** https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
- **Licencja:** Apache 2.0
- **Tytuł publikacji:** *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter* (Sanh et al., 2019) — arXiv:1910.01108

---

## 4. Dane treningowe

Model był fine-tunowany przez Hugging Face na następujących zbiorach danych:

- **SST-2 (Stanford Sentiment Treebank v2)** — zbiór zdań z recenzji filmowych, ręcznie etykietowanych pod kątem sentymentu (pozytywny / negatywny). Wchodzi w skład benchmarku GLUE. Zbiór liczy około 67 000 próbek treningowych i 872 próbki walidacyjne. Dane podzielone są na zbiór treningowy i walidacyjny.
  - Link: https://huggingface.co/datasets/nyu-mll/glue

Do ewaluacji modelu w projekcie wykorzystano dodatkowo:

- **IMDB Movie Reviews** — zbiór 50 000 recenzji filmowych z serwisu IMDb, zbalansowany: 25 000 pozytywnych i 25 000 negatywnych. Podzielony na 25 000 próbek treningowych i 25 000 testowych.
  - Link: https://huggingface.co/datasets/stanfordnlp/imdb

---

## 5. Wejścia/Wyjścia modelu

**Inputy modelu:**
Wejściem jest surowy tekst recenzji w języku angielskim, który przed podaniem do modelu jest tokenizowany.

**Kształt danych wejściowych:**
- `input_ids`: tensor o kształcie `(batch_size, sequence_length)` — identyfikatory numeryczne tokenów
- `attention_mask`: tensor o kształcie `(batch_size, sequence_length)` — maska wskazująca prawdziwe tokeny (1) i padding (0)
- Maksymalna długość sekwencji: 512 tokenów
- Przykład dla pojedynczej recenzji: `(1, N)` gdzie N ≤ 512

**Outputy modelu:**
Wyjściem są logity dla każdej klasy, przekształcane następnie na prawdopodobieństwa za pomocą funkcji softmax.

**Kształt danych wyjściowych:**
- `logits`: tensor o kształcie `(batch_size, 2)` — dwie wartości odpowiadające klasom NEGATIVE i POSITIVE
- Po zastosowaniu softmax: wektor prawdopodobieństw `[P(NEGATIVE), P(POSITIVE)]`, gdzie suma = 1.0
- Wynik końcowy: etykieta klasy o wyższym prawdopodobieństwie + wartość pewności (0.0–1.0)

---

## 6. Wymagany preprocessing

Przed podaniem tekstu do modelu wymagane są następujące kroki preprocessingu realizowane przez tokenizer (`DistilBertTokenizer`):

- **Zamiana na małe litery:** Model jest typu *uncased*, więc wszystkie wielkie litery są automatycznie konwertowane na małe.
- **Tokenizacja metodą WordPiece:** Tekst jest dzielony na podjednostki (subword tokens). Przykładowo słowo `"incredible"` może zostać podzielone na `["inc", "##red", "##ible"]`.
- **Dodanie tokenów specjalnych:** Na początku sekwencji dodawany jest token `[CLS]`, a na końcu token `[SEP]`.
- **Obcinanie (truncation):** Sekwencje dłuższe niż 512 tokenów są przycinane.
- **Padding:** Krótsze sekwencje w batchu są uzupełniane tokenami `[PAD]` do jednakowej długości.
- **Generowanie maski uwagi:** Wartość 1 dla prawdziwych tokenów, 0 dla paddingu.

---

## 7. Jak będzie określana dokładność modelu?

Dokładność modelu będzie określana za pomocą kilku wskaźników obliczonych na zbiorze testowym IMDB (500 losowych próbek):

- **Accuracy (Dokładność):** Procent poprawnie sklasyfikowanych recenzji spośród wszystkich próbek.
- **Precision (Precyzja):** Spośród wszystkich recenzji przewidzianych jako pozytywne — ile faktycznie było pozytywnych. Ważna przy ocenie fałszywych alarmów.
- **Recall (Czułość):** Spośród wszystkich faktycznie pozytywnych recenzji — ile zostało poprawnie wykrytych przez model.
- **F1 Score:** Harmoniczna średnia precyzji i czułości — jeden zbiorczy wskaźnik balansujący oba powyższe.
- **Confusion Matrix (Macierz pomyłek):** Wizualizacja liczby przypadków TP, TN, FP i FN, pozwalająca zrozumieć, w jakim kierunku model się myli.

Testowanie odbywa się na zbiorze recenzji filmowych, zróżnicowanych pod względem długości i stylu wypowiedzi.

---

## 8. Język programowania i wykorzystane biblioteki

Implementacja wykonana jest w języku **Python 3.12** w środowisku **JupyterLab**.

Wykorzystane biblioteki:

- **transformers (Hugging Face):** Wczytanie pretrenowanego modelu DistilBERT oraz tokenizera; przeprowadzenie inferencji za pomocą klasy `pipeline`.
- **torch (PyTorch):** Backend do obliczeń tensorowych; obsługa wyjść modelu (logity, softmax).
- **datasets (Hugging Face):** Wczytanie i obsługa zbioru danych IMDB bezpośrednio z Hugging Face Hub.
- **scikit-learn:** Obliczanie metryk ewaluacyjnych: accuracy, precision, recall, F1, confusion matrix.
- **matplotlib / seaborn:** Wizualizacja wyników — wykres słupkowy metryk oraz macierz pomyłek.

---

## 9. Inferencja w chmurze czy lokalnie?

Inferencja odbywa się **lokalnie**, na komputerze użytkownika (CPU), w środowisku WSL2 (Ubuntu) na systemie Windows 11. Model po pierwszym pobraniu z Hugging Face Hub jest zapisywany w lokalnym cache i nie wymaga połączenia z internetem przy kolejnych uruchomieniach.

Takie podejście zapewnia pełną kontrolę nad danymi, brak opóźnień sieciowych oraz niezależność od zewnętrznych usług chmurowych. Model DistilBERT jest wystarczająco lekki, aby działać sprawnie na CPU bez potrzeby użycia GPU.

---

## 10. Możliwości dalszego rozwoju projektu / Wyzwania / Dodatkowe uwagi

**Możliwości dalszego rozwoju:**
- Rozszerzenie klasyfikacji o więcej klas sentymentu (np. skala 1–5 zamiast binarnej).
- Fine-tuning modelu na polskojęzycznych recenzjach filmowych.
- Integracja z API serwisów filmowych (np. Filmweb) w celu automatycznego pobierania i analizowania recenzji w czasie rzeczywistym.
- Budowa prostego interfejsu webowego (np. Gradio lub Streamlit) do interaktywnej demonstracji.

**Wyzwania napotkane podczas realizacji:**
- Zbiór danych IMDB zwracany przez bibliotekę `datasets` jest obiektem typu `Dataset`, a nie zwykłą listą Pythona — wymagało to jawnej konwersji przez `list()` przed podaniem do klasyfikatora.
- Inferencja na 500 próbkach na CPU zajmuje kilka minut — przy większych zbiorach konieczne byłoby użycie GPU lub chmury obliczeniowej.

**Wykorzystanie sztucznej inteligencji przy tworzeniu projektu:**
Przy tworzeniu kodu oraz dokumentacji korzystano z modelu Claude (Anthropic) jako asystenta programistycznego. Narzędzie zostało wykorzystane do generowania szkieletu kodu notebooks'a, wyjaśniania działania poszczególnych komponentów oraz pomocy w debugowaniu błędów. Wszystkie wygenerowane fragmenty zostały zweryfikowane pod kątem poprawności i przetestowane w środowisku JupyterLab.