from pathlib import Path
import cv2
import numpy as np


"""
STEROWANIE

w - zapisuje klatki na dysku
c - rozpoczyna proces kalibracji, jeśli zapisano minimalną oczekiwaną liczbę klatek
"""
CAMERA_ID = 0
FRAME_W, FRAME_H = 1280, 720
FRAMES_EXPECTED = 30
MIN_FRAMES = 10                     # minimum do uruchomienia kalibracji
MIN_CORNERS = 12                    # minimalna liczba wierzchołków ChArUco w ujeciu

ARUCO_DICT = cv2.aruco.DICT_5X5_100
SQUARES_VERTICALLY = 5
SQUARES_HORIZONTALLY = 7
SQUARE_LENGTH = 0.025
MARKER_LENGTH = 0.018          

OUT_FILE = Path("camera_calibration.npz")
IMG_DIR = Path("calibration_images")
dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
n_markers = (SQUARES_HORIZONTALLY * SQUARES_VERTICALLY) // 2 
board = cv2.aruco.CharucoBoard((SQUARES_HORIZONTALLY, SQUARES_VERTICALLY),
                               SQUARE_LENGTH, MARKER_LENGTH, dictionary, np.arange(27,27+n_markers))
detector = cv2.aruco.CharucoDetector(board)


def calibrate(all_corners, all_ids, image_size):
    """Oblicza macierz wewnętrzną i współczynniki dystorcji"""
    obj_points, img_points = [], []
    for corners, ids in zip(all_corners, all_ids):
        obj, img = board.matchImagePoints(corners, ids)
        if obj is not None and len(obj) >= 6:
            obj_points.append(obj)
            img_points.append(img)

    rms, K, dist, _, _, _, _, per_view = cv2.calibrateCameraExtended(
        obj_points, img_points, image_size, None, None)

    per_view = per_view.ravel()

    np.savez(OUT_FILE, camera_matrix=K, dist_coeffs=dist, rms=rms,
             image_size=np.array(image_size), per_view_errors=per_view)
    print(f"Zapisano: {OUT_FILE}")
    return K, dist


def main():
    """Uruchamia proces zbierania klatek, wykrywania planszy ChArUco i końcowo uruchamia proces"""
    cap = cv2.VideoCapture(CAMERA_ID)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    IMG_DIR.mkdir(exist_ok=True)

    all_corners, all_ids = [], []
    image_size = None
    K = dist = None

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            continue
        image_size = (frame.shape[1], frame.shape[0])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ch_corners, ch_ids, _, _ = detector.detectBoard(gray)
        view = frame.copy()
        n = 0 if ch_ids is None else len(ch_ids)
        if K is not None:
            view = cv2.undistort(view, K, dist)

        color = (0, 255, 0) if n >= MIN_CORNERS else (0, 0, 255)
        cv2.putText(view, f"wierzcholki: {n}  ujecia: {len(all_corners)}/{FRAMES_EXPECTED}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("KALIBRACJA", view)

        key = cv2.waitKey(1) & 0xFF               # jeden odczyt klawisza na klatke
        if key == 27:
            break
        elif key == ord('w'):
            if n >= MIN_CORNERS:
                all_corners.append(ch_corners)
                all_ids.append(ch_ids)
                cv2.imwrite(str(IMG_DIR / f"calib_{len(all_corners):02d}.png"), frame)
                print(f"Zapisano ujecie {len(all_corners)}")
            else:
                print("Za malo widocznych wierzchołków")
        elif key == ord('c'):
            if len(all_corners) >= MIN_FRAMES:
                K, dist = calibrate(all_corners, all_ids, image_size)
            else:
                print(f"Za malo ujeć ({len(all_corners)} < {MIN_FRAMES})")

        if len(all_corners) == FRAMES_EXPECTED and K is None:
            K, dist = calibrate(all_corners, all_ids, image_size)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()