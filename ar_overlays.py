"""
Nakładki AR rysowane na podstawie masek segmentacji wykrytego składnika.
Wspólne argumenty funkcji:
    frame: klatka BGR, na której rysowana jest nakładka.
    annotated_frame: wynik model.track() dla tej klatki.
    model: model YOLO.
    active_object: nazwa klasy składnika z bieżącego kroku.
    slices: liczba cięć wyświetlanych przez nakładkę.
Każda funkcja zwraca klatkę z naniesioną nakładką.

"""

import cv2
import numpy as np
import math
import time

def slice_length(frame, annotated_frame, model, active_object, slices):
    """Rysuje linie cięcia w poprzek dłuższej osi składnika"""
    slices = max(1, int(slices))
    orig_h, orig_w = annotated_frame.orig_shape
    ex_matrix = np.zeros((orig_h, orig_w), dtype=np.uint8)
    mask_color = cv2.cvtColor(ex_matrix, cv2.COLOR_GRAY2BGR)
    frame_fin = frame.copy()

    if annotated_frame.masks is not None:
        objects_arr = annotated_frame.masks.data.cpu().numpy()
        
        for i, maska in enumerate(objects_arr):
            class_id = int(annotated_frame.boxes.cls[i])
            class_name = model.names[class_id]

            if active_object != class_name:
                continue

            mask_resized = cv2.resize(maska, (orig_w, orig_h))
            mask_binary = (mask_resized * 255).astype(np.uint8)
            
            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                continue

            max_contour = max(contours, key=cv2.contourArea)
            min_rect = cv2.minAreaRect(max_contour)

            rect_points = cv2.boxPoints(min_rect)

            longer_begin = rect_points[1]
            bok_12 = math.dist(longer_begin, rect_points[2])
            bok_01 = math.dist(rect_points[0], longer_begin)

            # Ustalanie dłuższych i krótszych boków
            if bok_12 >= bok_01:
                longer_endpoint = rect_points[2]
                longer_endpoint2 = rect_points[3]
                longer_begin2 = rect_points[0]
            else:
                longer_endpoint = rect_points[0]
                longer_begin2 = rect_points[2]
                longer_endpoint2 = rect_points[3]

            mask_binary_color = cv2.cvtColor(mask_binary, cv2.COLOR_GRAY2BGR)

            vec_a = (longer_endpoint - longer_begin) / slices
            vec_b = (longer_endpoint2 - longer_begin2) / slices

            for j in range(1, slices):
                pt1 = (longer_begin + j * vec_a).astype(np.int32)
                pt2 = (longer_begin2 + j * vec_b).astype(np.int32)
                cv2.line(mask_color, tuple(pt1), tuple(pt2), (255, 255, 0), 2)

            mask_comb = cv2.bitwise_and(mask_binary_color, mask_color)
            frame_fin = cv2.addWeighted(frame_fin, 1.0, mask_comb, 0.5, 0.0)
        return frame_fin
    else:
        return frame
        
        


def halve(frame, annotated_frame, model, active_object):
    """Rysuje jedną linię przekrojenia na pół, w poprzek dłuższej osi dopasowanej elipsy."""

    orig_h, orig_w = annotated_frame.orig_shape
    ex_matrix = np.zeros((annotated_frame.orig_shape),frame.dtype)
    mask_color = cv2.cvtColor(ex_matrix, cv2.COLOR_GRAY2BGR)
    frame_final = frame.copy()
    if annotated_frame.masks is not None:
        objects_arr = annotated_frame.masks.data.cpu().numpy()
        for j,maska in enumerate(objects_arr):
            class_id = int(annotated_frame.boxes.cls[j])
            class_name = model.names[class_id]

            if active_object != class_name:
                continue
            mask_resized = cv2.resize(maska, (orig_w, orig_h))
            mask_binary = (mask_resized * 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask_binary,  cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                continue
            max_contours = max(contours, key=cv2.contourArea)

            if len(max_contours) < 5:
                continue

            (x, y), (MA, ma), angle = cv2.fitEllipse(max_contours)


            elipse_points = cv2.boxPoints(((x, y), (MA, ma), angle))
            longer_begin = elipse_points[1]
            bok_12 = math.dist(longer_begin,elipse_points[2])
            bok_01 = math.dist(elipse_points[0],longer_begin)
            if bok_12 >= bok_01:
                longer_endpoint = elipse_points[2]

                longer_endpoint2 = elipse_points[3]
                longer_begin2 = elipse_points[0]

            else:               #bok 01 jest dluzszy
                longer_endpoint = elipse_points[0]

                longer_begin2 = elipse_points[2]
                longer_endpoint2 = elipse_points[3]


            #środki odcinków z jego punktów
            mid_point1 = tuple(map(sum, zip(longer_begin, longer_endpoint)))
            mid_point2 = tuple(map(sum, zip(longer_begin2, longer_endpoint2)))
            mid_point1 = (int(mid_point1[0]/2), int(mid_point1[1]/2))
            mid_point2 = (int(mid_point2[0]/2), int(mid_point2[1]/2))


            mask_binary = cv2.cvtColor(mask_binary, cv2.COLOR_GRAY2BGR)
            cv2.line(mask_color, mid_point1, mid_point2, (255, 0, 255), 5)
            mask_comb = cv2.bitwise_and(mask_binary,mask_color)
            
            frame_final = cv2.addWeighted(frame_final, 1.0, mask_comb, 0.5, 0.0)

        return frame_final
    else:
        return frame



def dice(frame, annotated_frame, model, active_object, is_chop = False, slices = None):
    """Rysuje siatkę cięć w kostkę na podstawie dopasowanej elipsy.
    Gdy liczba cięć nie jest podana, przyjmowane jest 12 dla siekania i 8 dla krojenia w kostkę.
    """
    
    orig_h, orig_w = annotated_frame.orig_shape
    ex_matrix = np.zeros((annotated_frame.orig_shape),frame.dtype)
    mask_color = cv2.cvtColor(ex_matrix, cv2.COLOR_GRAY2BGR)
    frame_final = frame.copy()

    if slices is None:
        if is_chop:
            slices = 12
        else:
            slices = 8
    slices = max(1, int(slices))

    if annotated_frame.masks is not None:
        objects_arr = annotated_frame.masks.data.cpu().numpy()
        for i,maska in enumerate(objects_arr):
            class_id = int(annotated_frame.boxes.cls[i])
            class_name = model.names[class_id]

            if active_object != class_name:
                continue
            mask_resized = cv2.resize(maska, (orig_w, orig_h))
            mask_binary = (mask_resized * 255).astype(np.uint8)
            contour, _ = cv2.findContours(mask_binary,  cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contour:
                continue
            max_contours = max(contour, key=cv2.contourArea)
            if len(max_contours) < 5:
                continue
            (x, y), (MA, ma), angle = cv2.fitEllipse(max_contours)

            elipse_points = cv2.boxPoints(((x, y), (MA, ma), angle))
            longer_begin = elipse_points[1]
            bok_12 = math.dist(longer_begin,elipse_points[2])
            bok_01 = math.dist(elipse_points[0],longer_begin)

            if bok_12 >= bok_01:             # Ustalanie dłuższych i krótszych boków
                longer_endpoint = elipse_points[2]

                longer_endpoint2 = elipse_points[3]
                longer_begin2 = elipse_points[0]

                short_begin = elipse_points[1]
                short_end = elipse_points[0]

                short_begin2 = elipse_points[2]
                short_end2 = elipse_points[3]


            else:               # jesli bok 01 jest dluzszy
                longer_endpoint = elipse_points[0]

                longer_begin2 = elipse_points[2]
                longer_endpoint2 = elipse_points[3]

                short_begin = elipse_points[1]
                short_end = elipse_points[2]

                short_begin2 = elipse_points[0]
                short_end2 = elipse_points[3]

            
            vec_a = (longer_endpoint - longer_begin) / slices
            vec_b = (longer_endpoint2 - longer_begin2) / slices
            vec_c = (short_end - short_begin) / slices
            vec_d = (short_end2 - short_begin2) / slices

            for i in range(1, slices):
                pt1 = (longer_begin + i * vec_a).astype(np.int32)
                pt2 = (longer_begin2 + i * vec_b).astype(np.int32)
                cv2.line(mask_color, tuple(pt1), tuple(pt2), (255, 255, 0), 2)

                pt3 = (short_begin + i * vec_c).astype(np.int32)
                pt4 = (short_begin2 + i*vec_d).astype(np.int32)
                cv2.line(mask_color, tuple(pt3), tuple(pt4), (0, 255, 255), 2)

            mask_binary = cv2.cvtColor(mask_binary, cv2.COLOR_GRAY2BGR)
            mask_comb = cv2.bitwise_and(mask_binary,mask_color)
            frame_final = cv2.addWeighted(frame_final, 1.0, mask_comb, 0.5, 0.0)
            
        return frame_final
    else:
        return frame



def slice_width(frame,annotated_frame, model, active_object, slices):
    """Rysuje linie cięcia równoległe do dłuższej osi składnika"""

    slices = max(1, int(slices))
    orig_h, orig_w = annotated_frame.orig_shape
    
    ex_matrix = np.zeros((orig_h, orig_w), dtype=np.uint8)
    mask_color = cv2.cvtColor(ex_matrix, cv2.COLOR_GRAY2BGR)
    frame_fin = frame.copy()
    
    
    if annotated_frame.masks is not None:
        objects_arr = annotated_frame.masks.data.cpu().numpy()

        
        for i, maska in enumerate(objects_arr):
            class_id = int(annotated_frame.boxes.cls[i])
            class_name = model.names[class_id]

            if active_object != class_name:
                continue

            mask_resized = cv2.resize(maska, (orig_w, orig_h))
            mask_binary = (mask_resized * 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            if not contours:
                continue

            max_contour = max(contours, key=cv2.contourArea)
            min_rect = cv2.minAreaRect(max_contour)

            rect_points = cv2.boxPoints(min_rect)

            longer_begin = rect_points[1]
            bok_12 = math.dist(longer_begin, rect_points[2])
            bok_01 = math.dist(rect_points[0], longer_begin)

            # Ustalanie dłuższych i krótszych boków
            if bok_12 >= bok_01:
                short_begin = rect_points[1]
                short_end = rect_points[0]
            
                short_begin2 = rect_points[2]
                short_end2 = rect_points[3]

            else:               #jeśli bok 01 jest dluzszy
                short_begin = rect_points[1]
                short_end = rect_points[2]
        
                short_begin2 = rect_points[0]
                short_end2 = rect_points[3]

            mask_binary_color = cv2.cvtColor(mask_binary, cv2.COLOR_GRAY2BGR)

            vec_a = (short_end - short_begin) / slices
            vec_b = (short_end2 - short_begin2) / slices

            for j in range(1, slices):
                pt1 = (short_begin + j * vec_a).astype(np.int32)
                pt2 = (short_begin2 + j * vec_b).astype(np.int32)
                cv2.line(mask_color, tuple(pt1), tuple(pt2), (255, 255, 0), 2)

            mask_comb = cv2.bitwise_and(mask_binary_color, mask_color)
            frame_fin = cv2.addWeighted(frame_fin, 1.0, mask_comb, 0.5, 0.0)
        return frame_fin
    else:
        return frame



def crush(frame,annotated_frame, model, active_object, mtx, tvec, rvec, dist):
    """Rysuje animowaną strzałkę opadającą prostopadle do blatu na środek składnika.
    mtx - macierz wewnętrzna kamery
    tvec - wektor translacji pozy kamery
    rvec - wektor rotacji pozy kamery
    dist - współczynniki dystorcji
    """

    # homografia płaszczyzny blatu na obraz: H = K [r1 r2 t];
    # jej odwrotność przenosi punkty z obrazu na blat
    R,_ = cv2.Rodrigues(rvec)
    H_matrix = mtx @ np.column_stack((R[:, 0], R[:, 1], tvec))
    H_inv = np.linalg.inv(H_matrix)
    frame_fin = frame.copy()

    if annotated_frame.masks is not None:
        objects_arr = annotated_frame.masks.data.cpu().numpy()
        orig_h, orig_w = annotated_frame.orig_shape
        

        for i,mask in enumerate(objects_arr):
            class_id = int(annotated_frame.boxes.cls[i])
            class_name = model.names[class_id]
        
            if active_object != class_name:
                continue
        
            mask_resized = cv2.resize(mask, (orig_w, orig_h))
            mask_binary = (mask_resized * 255).astype(np.uint8)

            M = cv2.moments(mask_binary)
            if M["m00"] == 0:
                continue

            #środek maski obliczony z momentów
            cent_x = int(M["m10"]/M["m00"])
            cent_y = int(M["m01"]/M["m00"])

            # dzielenie przez trzecią współrzędną daje położenie
            # składnika w układzie znacznika
            pt_screen = np.array([cent_x, cent_y, 1.0])
            pt_board = H_inv @ pt_screen
            X_obj = pt_board[0] / pt_board[2]
            Y_obj = pt_board[1] / pt_board[2]

            #parametry rysowanej strzałki
            curr_time = time.time()
            speed = 8.0
            amp = 0.01

            Z_base = 0.02 
            Z_offset = math.sin(speed * curr_time) * amp
            Z_head = Z_base + Z_offset
            Z_tail = Z_head + 0.10

            points_3d = np.array([[X_obj, Y_obj, Z_tail],
                                 [X_obj, Y_obj, Z_head]], dtype=np.float32)

            points_2d, _ = cv2.projectPoints(points_3d, rvec, tvec, mtx, dist)
        
            pt_tail = tuple(map(int, points_2d[0].ravel()))
            pt_head = tuple(map(int, points_2d[1].ravel()))
            cv2.arrowedLine(frame_fin, pt_tail, pt_head, (0, 0, 255), 6, tipLength=0.3)
            
    return frame_fin


def highlight(frame, annotated_frame, model, active_object, color = (255, 0, 255)):
    """Podświetla maskę składnika; nakładka zastępcza dla czynności bez dedykowanej nakładki."""

    orig_h, orig_w = annotated_frame.orig_shape    
    mask_color = np.full_like(frame, color)
    frame_fin = frame.copy()

    if annotated_frame.masks is not None:
        objects_arr = annotated_frame.masks.data.cpu().numpy()
        
        for i, maska in enumerate(objects_arr):
            class_id = int(annotated_frame.boxes.cls[i])
            class_name = model.names[class_id]

            if active_object != class_name:
                continue

            mask_resized = cv2.resize(maska, (orig_w, orig_h))
            mask_binary = (mask_resized * 255).astype(np.uint8)
            
            mask_binary_color = cv2.cvtColor(mask_binary, cv2.COLOR_GRAY2BGR)
            mask_comb = cv2.bitwise_and(mask_binary_color, mask_color)
            frame_fin = cv2.addWeighted(frame_fin, 0.9, mask_comb, 0.3, 0.0)
        return frame_fin
    else:
        return frame


