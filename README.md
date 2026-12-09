# Bezdotykowy asystent gotowania z nakładką AR

Prototyp asystenta kulinarnego wykonany w ramach pracy inżynierskiej *„Projekt i ocena bezdotykowego, wielokanałowego asystenta gotowania z nakładką informacyjną na obrazie z kamery, sterowanego gestami i głosem”*.

System:
- przekształca przepis zapisany w dowolnej formie tekstowej (TXT) w ustrukturyzowaną listę kroków za pomocą lokalnego modelu językowego (Ollama, Gemma 4 E4B), a następnie rozkłada czynności na kroki elementarne,
- wykrywa składniki modelem segmentacji YOLO26s-seg i wyświetla na obrazie z kamery wskazówki, głównie linie cięcia,
- jest sterowany bezdotykowo gestami i komendami głosowymi,
- obsługuje minutniki przypisane do kroków przepisu.

Całość działa lokalnie, bez połączenia z internetem.

## Wymagania

**Sprzęt**
- komputer z kartą graficzną NVIDIA, zalecane min. 6 GB VRAM,
- dwie kamery: kamera AR skierowana na blat (np. na statywie ok. 35 cm nad blatem) oraz kamera użytkownika (np. wbudowana w laptopa),
- mikrofon,
- wydrukowany znacznik ArUco `DICT_5X5_50`, ID 27, bok 10 cm.

**Oprogramowanie**
- Windows 10/11,
- Python 3.13,
- [Ollama](https://ollama.com) z modelem `gemma4:e4b`.

## Instalacja


1. **Środowisko wirtualne** – w głównym folderze projektu utwórz i aktywuj środowisko z Pythonem 3.13:
   ```bash
   git clone https://github.com/Bukaj04/cooking_assistant.git
   cd cooking_assistant
   py -3.13 -m venv .venv
   .venv\Scripts\activate
   ```

2. **PyTorch z CUDA** – zainstaluj wersję odpowiednią dla swojej karty według instrukcji na [pytorch.org](https://pytorch.org/get-started/locally/), np.:
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   ```
3. **Pozostałe biblioteki**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Model językowy**:
   ```bash
   ollama pull gemma4:e4b
   ```
5. **Model rozpoznawania mowy** – pobierz [`vosk-model-small-en-us-0.15`](https://alphacephei.com/vosk/models) i rozpakuj do folderu `models/`, tak aby powstała ścieżka `models/vosk-model-small-en-us-0.15/`.

Modele segmentacji (`models/best.pt`) i rozpoznawania gestów (`models/gesture_recognizer.task`) są dołączone do projektu.

## Kalibracja kamery

**Kalibracja wewnętrzna** (jednorazowo dla danej kamery AR). Plik `camera_calibration.npz` zawiera kalibrację kamery użytej w pracy. Przy innej kamerze należy wykonać własną:
1. Wydrukuj planszę ChArUco 5 × 7 pól (pole 25 mm, znacznik 18 mm, słownik `DICT_5X5_100`).
2. Uruchom `python camera_calibrate.py`.
3. Pokazuj planszę w różnych miejscach kadru i pod różnymi kątami. Klawisz **W** zapisuje ujęcie, **C** uruchamia kalibrację (min. 10 ujęć; po 30 ujęciach kalibracja uruchamia się automatycznie), **ESC** kończy.

**Kalibracja zewnętrzna** odbywa się przy każdym rozpoczęciu gotowania (opis poniżej).

## Uruchomienie

Program należy uruchamiać z głównego folderu repozytorium:

```bash
python menu.py
```

1. Wczytaj przepis z folderu `recipes/`:
   - plik **TXT** (przepis w języku angielskim, w dowolnej formie) zostanie przetworzony przez model językowy, a wynik zapisany obok jako JSON,
   - plik **JSON** zostanie wczytany bezpośrednio.
2. Kliknij przycisk rozpoczęcia gotowania.
3. Połóż znacznik ArUco na blacie w polu widzenia kamery AR i naciśnij **ENTER**. Po zebraniu próbek znacznik można zdjąć. Kamera nie może zmieniać położenia do końca gotowania.
4. Przechodź przez kolejne kroki przepisu za pomocą gestów lub komend głosowych. **ESC** kończy pracę.

Domyślnie kamera AR ma indeks 0, a kamera użytkownika indeks 1. W razie potrzeby zmień je w `controller.py` (`ThreadedCamera(...)`).

## Sterowanie

| Komenda głosowa | Gest | Funkcja |
|---|---|---|
| „chef next” | kciuk w górę 👍 | następny krok |
| „chef back” | kciuk w dół 👎 | poprzedni krok |
| „chef play” | otwarta dłoń ✋ | uruchomienie lub wznowienie minutnika |
| „chef pause” | gest V ✌️ | wstrzymanie minutnika |

Gest należy przytrzymać ok. 1 s.

## Skrypty ewaluacyjne

Folder `eval/` zawiera skrypty użyte w testach opisanych w pracy. 

- **Test sterowania** – uruchamiany z głównego folderu projektu:
  ```bash
  python eval/controls_test.py gest   # trafność gestów
  python eval/controls_test.py glos   # trafność komend głosowych
  ```
  Program wyświetla losowo kolejne komendy i mierzy, czy i po jakim czasie zostały rozpoznane. Wyniki zapisywane są do pliku CSV.
- **Porównanie modeli językowych** – można uruchomić z dowolnego folderu:
  ```bash
  python eval/nlp_eval/nlp_benchmark.py
  ```
  Skrypt przetwarza przepisy z `eval/nlp_eval/recipes_txt/` wybranymi modelami Ollama i porównuje wyniki ze wzorcami. Wymaga pobrania porównywanych modeli (`ollama pull <model>`).

## Struktura repozytorium

| Plik | Zawartość |
|---|---|
| `menu.py` | ekran startowy, wczytywanie przepisu |
| `recipe_model.py` | przetwarzanie przepisu modelem językowym |
| `recipe_expander.py` | rozkład kroków na czynności elementarne |
| `techniques.json` | definicje podkroków technik obróbki |
| `controller.py` | centralny kontroler: pętla główna, stan przepisu, minutniki |
| `ar_overlays.py` | rysowanie nakładek AR |
| `aruco_config.py` | kalibracja zewnętrzna (znacznik ArUco) |
| `camera_calibrate.py` | kalibracja wewnętrzna (plansza ChArUco) |
| `gesture_recognition.py` | rozpoznawanie gestów |
| `voice_recognition.py` | rozpoznawanie komend głosowych |
| `models/` | modele segmentacji, gestów i mowy |
| `recipes/` | przepisy |
| `eval/` | skrypty ewaluacyjne (test sterowania, porównanie modeli językowych) |

## Ograniczenia

- rozpoznawane składniki: ogórek, ząbek czosnku, cebula, papryka, pomidor oraz ich formy po pokrojeniu,
- przepisy i komendy głosowe wyłącznie w języku angielskim,
- jakość wykrywania zależy od oświetlenia blatu,
- system obsługuje jednego użytkownika.
