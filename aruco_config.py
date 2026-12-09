import cv2
import numpy as np

"""
STEROWANIE

ENTER - uruchamia proces kalibracji
ESC - w trakcie zbierania klatek przerywa i zeruje próbki, a przed rozpoczęciem zamyka okno bez wyniku

"""
def calculate_matrix(corners, frame_size):
    """Wyznacza pozę kamery względem znacznika ArUco"""
    if corners is None:
        return None, None, None, None
    marker_size = 0.1 #w metrach

    mtx, dist = read_K()
    mtx = np.array(mtx) #macierz kamery


    object_points = np.array([  #macierz kwadratu Aruco w lokalnym układzie współrzędnych
        [-marker_size / 2,  marker_size / 2, 0],
        [ marker_size / 2,  marker_size / 2, 0],
        [ marker_size / 2, -marker_size / 2, 0],
        [-marker_size / 2, -marker_size / 2, 0],
    ], dtype=np.float32)

    ret, rvec, tvec = cv2.solvePnP(object_points, corners, mtx, dist, useExtrinsicGuess=False, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if ret:
        return mtx, rvec, tvec, dist
    else:
        print("Nie udało się wyliczyć")
        return None, None, None, None

        
def aruco_detection(cap, expected_id = 27):
    """Interaktywnie zbiera położenie znacznika ArUco do kalibracji zewnętrznej."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_5X5_50)
    aruco_params = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    frames_max = 30
    frames_curr = 0
    detect_started = False
    frame_size = None

    corners_list = []
    while cap.isOpened():
        ret,frame = cap.read()
        if not ret:
           break

        frame_size = (frame.shape[1], frame.shape[0])

        corners, ids, _ = detector.detectMarkers(frame)

        target_corners = None
        
        if ids is not None:
            match_indices = np.where(ids.flatten() == expected_id)[0] #zwraca tylko indeksy spodziewanych ID
            if len(match_indices)>0:
                idx = match_indices[0]
                target_corners = corners[idx]

            cv2.aruco.drawDetectedMarkers(frame, corners, ids)
        
        
        if detect_started:
            if target_corners is not None:
                frames_curr = frames_curr + 1
                corners_list.append(target_corners)
                cv2.putText(frame, f"Zbieranie probek: {frames_curr}/{frames_max}", 
                            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            cv2.putText(frame, "Wcisnij ENTER aby rozpoczac kalibracje", 
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                
        cv2.imshow("Kalibracja ArUco", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 13 and not detect_started and target_corners is not None: #enter
            detect_started = True
        elif key == 27 and detect_started: #ESC - przerwanie
            frames_curr = 0
            detect_started = False
            corners_list.clear()
        elif key == 27:
            break


        if frames_curr >= frames_max:
            break

    cap.release()
    cv2.destroyAllWindows()

    if frames_curr == frames_max:
        corners_med = np.median(np.array(corners_list), axis = 0)
        return corners_med[0], frame_size
    else:
        return None, frame_size

def read_K():
    """Odczytuje macierz wewnętrzną i współczynniki dystorsji z pliku camera_calibration.npz"""
    data = np.load("camera_calibration.npz")
    K = data["camera_matrix"]          # macierz wewnetrzna 3x3
    dist = data["dist_coeffs"]         # wspolczynniki dystorsji
    return K, dist