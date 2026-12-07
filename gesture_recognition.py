import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
import time

def setup():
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
    GESTURE_CMDS = {"Thumb_Up":"next", "Thumb_Down":"back", "Open_Palm":"start", "Victory":"stop"}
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
    

    if gest_status["candidate"] != gesture_name:
        gest_status.update(candidate = gesture_name, hold_since = now, sent = False)
        return None

    if (gesture_name in GESTURE_CMDS and not gest_status["sent"] 
        and now - gest_status["hold_since"] >= hold_time
        and now - gest_status["last_action_time"] >= cooldown_time):
        gest_status.update(sent = True, last_action_time = now)
        return GESTURE_CMDS[gesture_name]
    else:
        return None