# 15. 비전 주행 + 빨강 라인에서 정지
# 위쪽 "설정값"을 내 트랙에 맞게 고치며 주행하세요. 종료: Ctrl+C
import cv2
import numpy as np
from HandsON_BuildHat_API import MotorPair, ColorSensor

# ---------------- 설정값 ----------------
ROI_TOP, ROI_BOTTOM = 270, 450        
LOWER = np.array([20, 80, 120])       #  H, S, V 
UPPER = np.array([40, 255, 255])      #  H, S, V
SPEED = 20                            
KP = 0.25                             
SHOW = True                           # False면 영상 창 없이 더 빠르게
motors = MotorPair('E', 'F')          
color = ColorSensor('A')              


# ---------------- 카메라 켜기 ----------------
def open_camera():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                             
    for _ in range(10):                                             
        cap.read()
    return cap


# ---------------- ROI 자르기 + 노란색만 남기기 ----------------
def make_mask(frame):
    roi = frame[ROI_TOP:ROI_BOTTOM]                       # ROI 자르기
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)            # HSV로 바꾸기
    mask = cv2.inRange(hsv, LOWER, UPPER)                 # 노란색만 흰색
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # 작은 점 지우기
    return roi, mask


# ---------------- 컨투어로 라인 위치 찾기 ----------------
def find_lines(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    center = mask.shape[1] // 2
    left_x = right_x = None
    for c in contours:
        if cv2.contourArea(c) < 300:              
            continue
        x, y, w, h = cv2.boundingRect(c)
        if h < mask.shape[0] * 0.3:               
            continue
        M = cv2.moments(c)
        cx = int(M["m10"] / M["m00"])             
        if cx < center:
            if left_x is None or cx > left_x:
                left_x = cx
        elif right_x is None or cx < right_x:
            right_x = cx
    return left_x, right_x


# ---------------- 오차 계산 ----------------
lane_width = 380        


def get_error(left_x, right_x, width):
    global lane_width
    if left_x is not None and right_x is not None:   # 둘 다 보이면
        lane_width = right_x - left_x                 # 폭을 기억하고 가운데 계산
        center = (left_x + right_x) // 2
    elif left_x is not None:                          # 왼쪽만 보이면 (코너)
        center = left_x + lane_width // 2             # 기억한 폭으로 가운데 추정
    elif right_x is not None:                         # 오른쪽만 보이면 (코너)
        center = right_x - lane_width // 2
    else:
        return None                                   # 하나도 안 보이면 멈춤
    return center - width // 2


# ---------------- 주행 ----------------
def lane_drive(speed, kp):
    ret, frame = cap.read()                   
    if not ret:
        return None
    roi, mask = make_mask(frame)              
    left_x, right_x = find_lines(mask)        
    error = get_error(left_x, right_x, roi.shape[1])   

    if error is None:
        motors.stop()                         
    else:
        turn = int(error * kp)                # P제어: 오차 x 민감도만큼 꺾기
        left = max(-100, min(100, speed + turn))
        right = max(-100, min(100, speed - turn))
        motors.start_tank(left, right)

    if SHOW:                                  # 라인 화면 보기
        view = frame.copy()
        cv2.rectangle(view, (0, ROI_TOP), (view.shape[1], ROI_BOTTOM), (0, 255, 0), 2)
        for x in (left_x, right_x):
            if x is not None:
                cv2.circle(view, (x, (ROI_TOP + ROI_BOTTOM) // 2), 8, (255, 0, 0), -1)
        cv2.imshow("camera", view)
        cv2.imshow("mask", mask)
        cv2.waitKey(1)
    return frame


# ---------------- 메인 코드 ----------------
cap = open_camera()

try:
    while True:
        lane_drive(SPEED, KP)                 # 한 번 주행
        if color.get_color() == "red":        # 빨강 라인이면 끝
            print("red line -> stop")
            break
except KeyboardInterrupt:
    print("Ctrl+C -> 정지")
finally:
    motors.stop()
    cap.release()
    cv2.destroyAllWindows()
