"""Rozpoznawanie komend głosowych"""
import queue
import sounddevice as sd
from vosk import Model, KaldiRecognizer
import json


def audio_thread(command_q):
    """
    Nasłuchuje mikrofonu i umieszcza rozpoznane komendy w kolejce.

    command_q - kolejka, do której trafia tekst rozpoznanej komendy, np. "chef next".
    """
    q = queue.Queue()

    AUDIO_DEVICE = None
    SAMPLE_RATE = 16000            #16 kHz
    MODEL_PATH = "models/vosk-model-small-en-us-0.15"

    def callback(indata, frames, times, status): # wywoływany dla każdego bloku audio
        q.put(bytes(indata))

    model = Model(MODEL_PATH)

    # zamknięta gramatyka, dekoder dopasowuje tylko te frazy
    GRAMMAR = json.dumps(["chef next", "chef back", "chef play", "chef pause", "[unk]"]) 

    recognizer = KaldiRecognizer(model, SAMPLE_RATE, GRAMMAR)

    with sd.InputStream(samplerate=SAMPLE_RATE, blocksize = 8000, device=AUDIO_DEVICE,
            dtype="int16", channels=1, callback=callback):
        try:
            while True:
                data = q.get()
                if recognizer.AcceptWaveform(data): # True po zakończeniu wypowiedzi
                    result_json = json.loads(recognizer.Result())
                    result_text = result_json.get("text","")
                    if result_text and result_text != "[unk]":
                        command_q.put(result_text)
        except KeyboardInterrupt:
            print("Zakończono")


