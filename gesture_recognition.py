import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
import time

def setup():
    """Tworzy klasyfikator gestów MediaPipe dla pojedynczych obrazów i jednej dłoni."""
    BaseOptions = mp.tasks.BaseOptions
    GestureRecognizer = vision.GestureRecognizer
    GestureRecognizerOptions = vision.GestureRecognizerOptions
    VisionRunningMode = vision.RunningMode

    options = GestureRecognizerOptions(
        base_options=BaseOptions(model_asset_path='models/gesture_recognizer.task'),
        running_mode=VisionRunningMode.IMAGE,
        num_hands = 1,
        min_hand_detection_confidence=0.5)

    return GestureRecognizer.create_from_options(options)


def gesture_recognition(recognizer, frame, gest_status, hold_time = 1.0, cooldown_time = 1.0, conf_score = 0.55):
    """Klasyfikuje gest na klatce i zwraca komendę, gdy gest jest stabilny. 
    Komenda jest wysyłana dopiero, gdy ten sam gest utrzymywany jest przez
    hold_time sekund, od ostatniej komendy minęło cooldown_time sekund, a gest
    nie wywołał jeszcze komendy

    recognizer - klasyfikator z setup().
    frame - klatka BGR z kamery użytkownika; dopisywana jest na niej nazwa gestu.
    gest_status - słownik stanu (candidate, hold_since, sent, last_action_time), współdzielony między kolejnymi wywołaniami.
    hold_time - wymagany czas utrzymania gestu [s].
    cooldown_time - minimalny odstęp między komendami [s].
    conf_score - minimalna pewność klasyfikacji gestu.
    """

    GESTURE_CMDS = {"Thumb_Up":"next", "Thumb_Down":"back", "Open_Palm":"start", "Victory":"stop"} #słownik gestów przypisanych do gestów
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = recognizer.recognize(mp_image)

    gesture_name = "None"
    if result.gestures:
        top = result.gestures[0][0]
        if top.score >= conf_score:
            gesture_name = top.category_name

        
    cv2.putText(frame, f'Gest: {gesture_name}', (50, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    now = time.time()
    
    #inny gest niż poprzednio, odliczanie zaczęte od nowa
    if gest_status["candidate"] != gesture_name:    
        gest_status.update(candidate = gesture_name, hold_since = now, sent = False)
        return None

    if (gesture_name in GESTURE_CMDS and not gest_status["sent"] 
        and now - gest_status["hold_since"] >= hold_time
        and now - gest_status["last_action_time"] >= cooldown_time):
        gest_status.update(sent = True, last_action_time = now) #blokuje ponowne odczytanie gestu, dopóki się on nie zmieni
        return GESTURE_CMDS[gesture_name]
    else:
        return None