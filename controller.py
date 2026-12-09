"""Centralny kontroler: kalibracja, pętla główna, obsługa komend, minutniki i nakładki AR."""
import threading
import cv2
from ultralytics import YOLO
import voice_recognition
import queue
import gesture_recognition
import ar_overlays
import aruco_config
import winsound
import numpy as np
import time



MODEL_PATH = "models//best.pt"


def create_instructions_panel(step_data, ingredients, width=600, height=800):
    """Tworzy czarny panel i rysuje na nim instrukcje."""
    panel = np.full((height, width, 3), 40, dtype=np.uint8)
    
    cv2.putText(panel, "SKLADNIKI:", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 200, 0), 2)
    y_offset = 70
    for ing in ingredients:
        cv2.putText(panel, f"- {ing}", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        y_offset += 25

    #  OBECNY KROK 
    y_offset += 30
    step_num = step_data.get("step_number", "X")
    instruction = step_data.get("user_instruction", "")
    assist_mode = step_data.get("assistance_mode", "")
    timer = step_data.get("timer_duration_sec", "")

    
    cv2.putText(panel, f"KROK {step_num}:", (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    
    y_offset += 35
    words = instruction.split(' ')
    line = ""
    for word in words:
        if len(line + word) > 35:
            cv2.putText(panel, line, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            line = word + " "
            y_offset += 25
        else:
            line += word + " "
    cv2.putText(panel, line, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


    if assist_mode == "vision":
        action_ings = step_data.get("action_ingredients", {})
        if action_ings:
            extended_description = action_ings.get("description", "")
            if extended_description:
                y_offset += 35
                words = extended_description.split(' ')
                line = ""
                for word in words:
                    if len(line + word) > 35:
                        cv2.putText(panel, line, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 1)
                        line = word + " "
                        y_offset += 25
                    else:
                        line += word + " "
                cv2.putText(panel, line, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 1)

    if timer:
        line = f"TIMER: {timer} s"
        y_offset += 35
        cv2.putText(panel, line, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 255), 1)


    return panel

class ThreadedCamera:
    """Klasa kamery w osobnym wątku"""
    def __init__(self,src, width, height):
        self.src = src
        self.cap = cv2.VideoCapture(src)
        self.closed = False
        self.frame_id = 0
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.ret, self.frame = self.cap.read()
        
        self.thread = threading.Thread(target=self.update, daemon=True)
        self.thread.start()

    def update(self):
        while not self.closed:
            self.ret, self.frame = self.cap.read()
            if self.ret:
                self.frame_id += 1


    def read(self):
        """Zwraca najnowszą klatkę"""
        if self.frame is None:
            return None, self.frame_id
        return self.frame.copy(), self.frame_id
    
    def close(self):
        self.closed = True
        self.thread.join()
        self.cap.release()

class Timer:
    def __init__(self, time, name, step_id):
        self.name = name
        self.step_id = step_id
        self.running = False
        self.started = False
        self.start_time = 0
        self.duration = time
        self.remaining = time
        self.finished = False

    def start_timer(self):
        self.start_time = time.time()
        self.running = True
        self.started = True

    def resume(self):
        self.start_time = time.time()
        self.running = True
        self.duration = self.remaining

    def update(self):
        if not self.running:
            return 0
        
        if self.running:
            elapsed = time.time() - self.start_time
            self.remaining = max(0, self.duration - elapsed)

            if self.remaining <= 0:
                self.running = False
                self.end_time()
            return self.remaining
        
        return 0

    def pause(self):
        self.running = False


    def end_time(self):
        self.start_time = 0
        self.running = False
        self.finished = True
        winsound.PlaySound("SystemAsterisk", winsound.SND_ALIAS | winsound.SND_ASYNC)

    def draw(self, frame, x, y):
        """Rysuje HUD dla tego konkretnego timera we wskazanym miejscu."""
        if not self.started and not self.finished:
            return y
        
        mins, secs = divmod(int(self.remaining), 60)

        if self.running:
            text = f"{self.step_id}: {mins:02d}:{secs:02d}"
            color = (0, 255, 0)
        elif self.finished:
            text = f"{self.step_id}: GOTOWE!"
            color = (0, 0, 255)
        else:
            text = f"{self.step_id}: PAUZA"
            color = (0, 200, 255)
            
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        return y + 40


def launch_ar(recipe_data):
    """Uruchamia główną pętlę systemu
    Kolejno: kalibracja zewnętrzna ArUco, uruchomienie wątków kamer, gestów
    i głosu, wczytanie modelu segmentacji, a następnie pętla główna
    """
    #kalibracja Aruco
    cap = cv2.VideoCapture(0)

    FRAME_W, FRAME_H = 1280, 720 
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)

    aruco_corners, frame_size = aruco_config.aruco_detection(cap)
    mtx, rvec, tvec, dist = aruco_config.calculate_matrix(aruco_corners,frame_size)
    if mtx is None:
        print("Kalibracja nie powiodła się")
        return

    # kamera AR zwolniona po kalibracji
    cap.release()


    touchless_camera = ThreadedCamera(1, 600, 600)
    AR_camera = ThreadedCamera(0, FRAME_W, FRAME_H)

    #inicjalizacja wątku rozpoznawania komend głosowych
    voice_q = queue.Queue()
    audio_thread = voice_recognition.audio_thread
    threading.Thread(target=audio_thread, args=(voice_q,), daemon=True).start()


    #inicjalizacja kolejki gestów
    gesture_q = queue.Queue()
    #flaga sprawdzająca
    stop_event = threading.Event() 

    #przechowuje klatki
    shared = {"preview": None}  

    def gesture_worker(camera, gesture_q, stop_event, shared):
        """Klasyfikuje każdą nową klatkę kamery użytkownika"""
        recognizer_setup = gesture_recognition.setup()
        gesture_status = {"candidate":"None", "hold_since":0.0, "sent":False, "last_action_time":0.0}
        last_id = -1

        while not stop_event.is_set():
            frame, fid = camera.read()
            if frame is None or fid == last_id:
                time.sleep(0.005)
                continue
            last_id = fid
            shared["preview"] = frame
            cmd = gesture_recognition.gesture_recognition(recognizer_setup, frame, gesture_status)
            if cmd:
                gesture_q.put((cmd, time.time()))

    #uruchomienie wątku gestów
    threading.Thread(target=gesture_worker, args=(touchless_camera, gesture_q, stop_event, shared), daemon=True).start()
    gesture_block_until = 0.0


    
    model = YOLO(MODEL_PATH)
    model.to('cuda')
    NAME2ID = {name: i for i, name in model.names.items()}

    
    steps = recipe_data.get("steps", [])
    ingredients = recipe_data.get("ingredients", [])


    current_step = 0
    displayed_instructions = -1
    active_timers = {}

    cv2.namedWindow('Instrukcje', cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow('Instrukcje', 10, 10)

    gesture_block = 2.0
    VOICE_CMDS = {"chef next":"next", "chef back":"back", "chef play":"start", "chef pause":"stop"}
    last_id = -1
    def handle_command(cmd):
        nonlocal current_step
        timer = active_timers.get(step_id)

        if cmd == "next" and current_step < len(steps) - 1:
            current_step = current_step + 1
        elif cmd == "back" and current_step > 0:
            current_step = current_step - 1
        elif cmd == "start" and timer and not timer.finished:
            if not timer.started:
                timer.start_timer()
            elif not timer.running:
                timer.resume()
        elif cmd == "stop" and timer and timer.running:
            timer.pause()
        else: 
            return False

        return True

    #PĘTLA GŁÓWNA
    try:
        while True:
            frame_AR, fid = AR_camera.read()
            if frame_AR is None or fid == last_id: # ta sama klatka co poprzednio -> nie przetwarzamy ponownie
                time.sleep(0.002)
                continue
            last_id = fid


            step = steps[current_step]
            user_instruct = step["user_instruction"]
            action_ing = step["action_ingredients"]
            step_id = step["step_number"]
            timer_duration = step["timer_duration_sec"]
            

            if current_step != displayed_instructions:
                instruction_panel = create_instructions_panel(step, ingredients)
                displayed_instructions = current_step
                cv2.imshow("Instrukcje", instruction_panel)

            #dodaje wykryty minutnik do słownika
            if timer_duration and step_id not in active_timers:
                active_timers[step_id] = Timer(
                    time=timer_duration,
                    name=user_instruct,
                    step_id=step_id
                )

            # VOICE COMMANDS
            now = time.time()
            try:
                data = voice_q.get_nowait()
                cmd = VOICE_CMDS.get(data)
                if cmd and handle_command(cmd):
                    gesture_block_until = now + gesture_block
            except queue.Empty:
                pass 


            # GESTURE CONTROL
            try:
                cmd, t = gesture_q.get_nowait()
                if cmd and t >= gesture_block_until:
                    handle_command(cmd)
            except queue.Empty:
                pass

            if step['assistance_mode'] == 'vision' and action_ing: # segmentacja tylko w krokach wizji

                active_object = action_ing["yolo_class"]
                cls_id = NAME2ID.get(active_object)
                results = model.track(
                    source=frame_AR,
                    imgsz=640,
                    persist=True,        # utrzymuje pamięć o obiektach między klatkami
                    tracker="bytetrack.yaml",
                    classes=[cls_id] if cls_id is not None else None, # wykrywana tylko klasa składnika z bieżącego kroku
                    conf=0.4,
                    iou=0.45,
                    retina_masks=False,
                    verbose=False,
                    half=True
                    )
                
                s = action_ing.get("slices")
                slices = s if isinstance(s,int) else None

                if action_ing["action"] == "halve":
                    frame_AR = ar_overlays.halve(frame_AR, results[0], model, active_object)
                elif action_ing["action"] == "slice_width":
                    frame_AR = ar_overlays.slice_width(frame_AR, results[0], model, active_object,slices)
                elif action_ing["action"] == "slice_length":
                    frame_AR = ar_overlays.slice_length(frame_AR, results[0], model, active_object,slices)
                elif action_ing["action"] == "crush":
                    frame_AR = ar_overlays.crush(frame_AR,results[0], model, active_object, mtx, tvec, rvec, dist)
                elif action_ing["action"] == "dice":
                    frame_AR = ar_overlays.dice(frame_AR, results[0], model, active_object, slices=slices)
                elif action_ing["action"] == "chop":
                    frame_AR = ar_overlays.dice(frame_AR, results[0], model, active_object, True, slices = slices)
                else:
                    frame_AR = ar_overlays.highlight(frame_AR, results[0], model, active_object)

            # Rysowanie GUI
            cv2.putText(frame_AR, f'KROK: {current_step}', (50, 250), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

            draw_y = 50
            for _, t_obj in active_timers.items():
                if t_obj.started or t_obj.finished:
                    t_obj.update()
                    draw_y = t_obj.draw(frame_AR, x=50, y=draw_y)

            cv2.imshow('AR', frame_AR)

            frame_gesture = shared["preview"]
            if frame_gesture is not None:
                cv2.imshow('Touchless', frame_gesture)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    finally:     
        stop_event.set()
        AR_camera.close()
        touchless_camera.close()
        cap.release()
        cv2.destroyAllWindows()

