"""
Test sterowania bezdotykowego.

Uruchamiac z glownego folderu projektu:
    python eval/controls_test.py gest       # trafnosc gestow
    python eval/controls_test.py glos       # trafnosc komend glosowych

Wyniki trafia do pliku CSV w biezacym folderze, podsumowanie na konsole.
"""
import csv
import queue
import random
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np

import gesture_recognition
import voice_recognition

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

POWTORZENIA = 20          # ile razy kazda komenda
CZAS_PRZYGOTOWANIA = 1.0  # s na przygotowanie przed oknem pomiaru
OKNO_POMIARU = 5.0        # s na wykonanie komendy
KAMERA = 0

KOMENDY = ["next", "back", "start", "stop"]
OPIS_GESTU = {"next": "kciuk w gore", "back": "kciuk w dol",
              "start": "otwarta dlon", "stop": "znak V"}
OPIS_GLOSU = {"next": "chef next", "back": "chef back",
              "start": "chef play", "stop": "chef pause"}
VOICE_TO_CMD = {v: k for k, v in OPIS_GLOSU.items()}


class ZrodloGestow:
    def __init__(self):
        self.cap = cv2.VideoCapture(KAMERA)
        self.recognizer = gesture_recognition.setup()
        self.status = {"candidate": "None", "hold_since": 0.0,
                       "sent": False, "last_action_time": 0.0}

    def pobierz(self):
        """Zwraca klatke, komende lub None."""
        ret, frame = self.cap.read()
        if not ret:
            return None, None
        cmd = gesture_recognition.gesture_recognition(self.recognizer, frame, self.status)
        return frame, cmd

    def zamknij(self):
        self.cap.release()


class ZrodloGlosu:
    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=voice_recognition.audio_thread, args=(self.q,), daemon=True).start()
        self.tlo = np.full((300, 700, 3), 40, dtype=np.uint8)

    def wyczysc(self):
        while not self.q.empty():
            self.q.get_nowait()

    def pobierz(self):
        cmd = None
        try:
            cmd = VOICE_TO_CMD.get(self.q.get_nowait())
        except queue.Empty:
            pass
        time.sleep(0.01)
        return self.tlo.copy(), cmd

    def zamknij(self):
        pass


def napis(frame, linie, kolor=(0, 255, 255)):
    y = 40
    for t in linie:
        cv2.putText(frame, t, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, kolor, 2)
        y += 60
    return frame


def czekaj(zrodlo, sekundy, linie):
    """Wyswietla komunikat, ignoruje komendy."""
    koniec = time.time() + sekundy
    while time.time() < koniec:
        frame, _ = zrodlo.pobierz()
        if frame is not None:
            pozostalo = koniec - time.time()
            cv2.imshow("Test", napis(frame, linie + [f"start za {pozostalo:.1f} s"]))
        if cv2.waitKey(1) & 0xFF == 27:
            raise KeyboardInterrupt


def test_trafnosci(kanal):
    zrodlo = ZrodloGestow() if kanal == "gest" else ZrodloGlosu()
    opis = OPIS_GESTU if kanal == "gest" else OPIS_GLOSU

    proby = KOMENDY * POWTORZENIA
    random.shuffle(proby)
    wyniki = []

    try:
        czekaj(zrodlo, 3, [f"Test: {kanal}", f"{len(proby)} prob, ESC = przerwij"])
        for i, cel in enumerate(proby, 1):
            czekaj(zrodlo, CZAS_PRZYGOTOWANIA, [f"Proba {i}/{len(proby)}",
                                                f"Przygotuj: {opis[cel]}"])
            if kanal == "glos":
                zrodlo.wyczysc()
            if kanal == "gest":
                zrodlo.status.update(candidate="None", sent=False, last_action_time=0.0)

            t0 = time.time()
            rozpoznano, czas = None, None
            while time.time() - t0 < OKNO_POMIARU:
                frame, cmd = zrodlo.pobierz()
                if cmd:
                    rozpoznano, czas = cmd, time.time() - t0
                    break
                if frame is not None:
                    cv2.imshow("Test", napis(frame, [f"Proba {i}/{len(proby)}",
                                                     f"TERAZ: {opis[cel]}"], (0, 255, 0)))
                if cv2.waitKey(1) & 0xFF == 27:
                    raise KeyboardInterrupt

            if rozpoznano is None:
                wynik = "brak"
            elif rozpoznano == cel:
                wynik = "poprawna"
            else:
                wynik = "bledna"
            wyniki.append([kanal, i, cel, rozpoznano or "", wynik,
                           round(czas, 3) if czas else ""])
            print(f"{i:3d}. cel={cel:6s} rozpoznano={rozpoznano or '-':6s} {wynik}")
    except KeyboardInterrupt:
        print("Przerwano.")
    finally:
        zrodlo.zamknij()
        cv2.destroyAllWindows()

    zapisz(wyniki, ["kanal", "proba", "cel", "rozpoznano", "wynik", "czas_s"], kanal)
    podsumuj(wyniki)


def zapisz(wiersze, naglowek, nazwa):
    plik = f"test_{nazwa}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    with open(plik, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(naglowek)
        w.writerows(wiersze)
    print(f"Zapisano: {plik}")


def podsumuj(wyniki):
    if not wyniki:
        return
    print("\nKomenda  poprawne  bledne  brak  trafnosc  sredni czas [s]")
    for cel in KOMENDY:
        w = [r for r in wyniki if r[2] == cel]
        if not w:
            continue
        p = sum(r[4] == "poprawna" for r in w)
        b = sum(r[4] == "bledna" for r in w)
        n = sum(r[4] == "brak" for r in w)
        czasy = [r[5] for r in w if r[4] == "poprawna"]
        sr = f"{sum(czasy) / len(czasy):.2f}" if czasy else "-"
        print(f"{cel:8s} {p:8d} {b:7d} {n:5d} {100 * p / len(w):8.1f}%  {sr:>8s}")
    p = sum(r[4] == "poprawna" for r in wyniki)
    print(f"RAZEM    trafnosc {100 * p / len(wyniki):.1f}% ({p}/{len(wyniki)})")


if __name__ == "__main__":
    tryb = sys.argv[1] if len(sys.argv) > 1 else "gest"
    if tryb in ("gest", "glos"):
        test_trafnosci(tryb)
    else:
        print(__doc__)