import cv2
import numpy as np
import random
import mediapipe as mp
import math

SHAPES = ['circle', 'rectangle', 'triangle', 'hexagon', 'pentagon']
COLORS = [(0, 255, 0), (255, 0, 0), (0, 0, 255)]

SPAWN_INTERVAL = 60
MAX_SHAPES = 2

PINCH_ON = 40 # расстояние при котором захватывается объект
PINCH_OFF = 50 # расстояние при котором объект отпускается

def create_shape()->dict:
    "Функция создания фигуры из пула фигур"
    size = random.randint(60, 120)
    return {
        'type': random.choice(SHAPES),
        'pos': [random.randint(200, 1080), random.randint(150, 570)], # точка центра фигуры
        'size': size,
        'color': random.choice(COLORS)
    }

def polygon_points(shape:dict)->np.ndarray:
    "Функция формирования массива точек фигуры для отрисовки"
    x, y = shape['pos']
    size = shape['size']
    figure_type = shape['type']
    res = None

    if figure_type == 'triangle':
        # Преобразуем в нужный формат для OpenCV
        res = np.array([
            [x, y - size // 2],
            [x - size // 2, y + size // 2],
            [x + size // 2, y + size // 2]
        ], np.int32).reshape((-1, 1, 2))
    elif figure_type == 'hexagon':
        points = []
        for i in range(6):
            angle_deg = 60 * i
            angle_rad = math.radians(angle_deg)
            vertex_x = int(x + (size // 2) * math.cos(angle_rad))
            vertex_y = int(y + (size // 2) * math.sin(angle_rad))
            points.append([vertex_x, vertex_y])
        res = np.array(points, np.int32).reshape((-1, 1, 2))
    elif figure_type == 'pentagon':
        points = []
        for i in range(5):
            angle_deg = 72 * i - 90
            angle_rad = math.radians(angle_deg)
            vertex_x = int(x + (size // 2) * math.cos(angle_rad))
            vertex_y = int(y + (size // 2) * math.sin(angle_rad))
            points.append([vertex_x, vertex_y])
        res = np.array(points, np.int32).reshape((-1, 1, 2))

    return res

def draw_shape(frame:np.ndarray, shape:dict):
    "Функция отрисовки фигуры во frame"
    x, y = shape['pos'] # центр фигуры
    size = shape['size']
    color = shape['color']
    figure_type = shape['type']
    conture_color = (255, 255, 255)

    if figure_type == 'circle':
        cv2.circle(frame, (x, y), size // 2, color, -1)
        cv2.circle(frame, (x, y), size // 2, conture_color, 2)
    elif figure_type == 'rectangle':
        cv2.rectangle(frame, (x - size // 2, y - size // 2), (x + size // 2, y + size // 2), color, -1)
        cv2.rectangle(frame, (x - size // 2, y - size // 2), (x + size // 2, y + size // 2), conture_color, 2)
    else:
        pts = polygon_points(shape)
        if pts is not None:
            cv2.fillPoly(frame, [pts], color)
            cv2.polylines(frame, [pts], True, conture_color, 2)

def shape_contains(shape:dict, point:tuple) -> bool:
    "Функция определения, находится ли точка в котуре фигуры"
    x, y = point
    sx, sy = shape['pos']
    s = shape['size']
    return (sx - s // 2 <= x <= sx + s // 2) and (sy - s // 2 <= y <= sy + s // 2)

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

def detect_hand(frame:np.ndarray, hands:mp.solutions.hands.Hands) -> list[3]:
    "Функция нахождения объекта руки из frame. Возвращает объект руки, точку центра между большим и указательным пальцами и расстояние между ними"
    # приводит изображение из формата BGR в формат RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # главный вызов MediaPipe
    res = hands.process(rgb_frame) # возвращает объект с полями

    # обработка списока рук (если найдены):
    if not res.multi_hand_landmarks:
        return None, None, None

    lm = res.multi_hand_landmarks[0] # рука
    height, width = frame.shape[:2]

    def normCoord2pixelCoord(id:int) -> list[2]:
        "Функция перевода из нормализованных координат (от 0 до 1) в координаты пикселей изображения"
        pt = lm.landmark[id]
        return int(pt.x * width), int(pt.y * height)

    thumb = normCoord2pixelCoord(mp_hands.HandLandmark.THUMB_TIP) # кончик большого пальца
    index = normCoord2pixelCoord(mp_hands.HandLandmark.INDEX_FINGER_TIP) # кончик указательного пальца
    # расстояние между пальцами
    dist = np.hypot(thumb[0] - index[0], thumb[1] - index[1])
    # точка центра между пальцами
    center = ((thumb[0] + index[0]) // 2, (thumb[1] + index[1]) // 2)

    return lm, center, dist

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280) # ширина кадра
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720) # высота кадра

    print('FRAME WIDTH = {}\nFRAME HEIGHT = {}'.format(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.5, # порог уверенности нахождения руки
        min_tracking_confidence=0.5 # порог уверенности трекинга
    )

    shapes = []
    spawn_timer = 0
    pinch_active = False # захвачена ли фигура
    active_shape = None # активная фигура (захваченная)

    while 1:
        ret, frame = cap.read() # возвращает кортеж (return val, image)
        # frame: ndarray
        if not ret:
            print("Fail from read frame")
            continue

        frame = cv2.flip(frame, 1)

        spawn_timer += 1
        if spawn_timer > SPAWN_INTERVAL and len(shapes) < MAX_SHAPES:
            shapes.append(create_shape())
            spawn_timer = 0

        # обрабатываем руку
        lm, pinch_point, dist = detect_hand(frame, hands)

        if dist is not None:
            if not pinch_active and dist <= PINCH_ON:
                pinch_active = True
            elif pinch_active and dist > PINCH_OFF:
                pinch_active = False
                active_shape = None

        if pinch_active and pinch_point:
            if active_shape:
                active_shape['pos'] = list(pinch_point)
            else:
                for s in shapes:
                    if shape_contains(s, pinch_point):
                        active_shape = s
                        break

        for s in shapes:
            draw_shape(frame, s)

        # отрисовка руки
        if lm:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        # отрисовка pinch_point
        if pinch_point is not None and pinch_active:
            cv2.circle(frame, pinch_point, 10, (0, 255, 0), -1)

        cv2.imshow("Hand Pinch Game", frame)
        if (cv2.waitKey(1) & 0xFF) == ord('q'): # возвращает 32-битный код
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
