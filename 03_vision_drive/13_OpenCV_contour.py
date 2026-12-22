# 13. 컨투어로 라인 위치 찾기 (슬라이드: findContours)
# 모터는 움직이지 않습니다. 로봇을 손으로 트랙 위에 놓고 밀어 보면서
# LEFT / STRAIGHT / RIGHT 가 맞게 나오는지 확인하세요. 종료: q
# 여기서 만든 함수 make_mask, find_lines, get_error를 14번 주행 코드에서 그대로 씁니다.
import cv2
import numpy as np

# ---------------- 설정값 ----------------
ROI_TOP, ROI_BOTTOM = 270, 450        # 화면에서 볼 부분 (11번에서 찾은 값)
LOWER = np.array([20, 80, 120])       # 노란색 아래 H, S, V (12번에서 찾은 값)
UPPER = np.array([40, 255, 255])      # 노란색 위 H, S, V
MIN_AREA = 300                        # 이보다 작은 덩어리는 잡음
MIN_HEIGHT = 0.3                      # ROI 높이의 이 비율보다 세로로 짧으면 빛 반사


def open_camera():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def make_mask(frame):
    """① ROI 자르기 → ② HSV로 바꾸기 → ③ 노란색만 흰색 → ④ 작은 점 지우기"""
    roi = frame[ROI_TOP:ROI_BOTTOM]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return roi, mask


def find_lines(mask):
    """흰 덩어리마다 무게중심 x를 구해, 화면 가운데에서 가장 가까운 왼쪽/오른쪽 라인을 고릅니다."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    center = mask.shape[1] // 2
    left_x = right_x = None
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA:          # 작은 덩어리 = 잡음
            continue
        x, y, w, h = cv2.boundingRect(c)           # 덩어리를 감싸는 사각형
        if h < mask.shape[0] * MIN_HEIGHT:         # 세로로 짧은 덩어리 = 빛 반사
            continue
        M = cv2.moments(c)
        cx = int(M["m10"] / M["m00"])
        if cx < center:
            if left_x is None or cx > left_x:
                left_x = cx
        elif right_x is None or cx < right_x:
            right_x = cx
    return left_x, right_x


def get_error(left_x, right_x, width):
    """차선 가운데 - 화면 가운데 (양쪽 라인이 모두 보일 때만)"""
    if left_x is None or right_x is None:
        return None
    return (left_x + right_x) // 2 - width // 2


cap = open_camera()
while True:
    ret, frame = cap.read()
    if not ret:
        break
    roi, mask = make_mask(frame)
    left_x, right_x = find_lines(mask)
    error = get_error(left_x, right_x, roi.shape[1])

    if error is None:
        direction = "LINE?"
    elif error < -20:
        direction = "LEFT"
    elif error > 20:
        direction = "RIGHT"
    else:
        direction = "STRAIGHT"
    print(f"left {left_x}  right {right_x}  error {error}  ->  {direction}")

    # 화면 표시: 초록 = ROI, 파랑 = 라인, 빨강 = 화면 가운데
    width, y = frame.shape[1], (ROI_TOP + ROI_BOTTOM) // 2
    cv2.rectangle(frame, (0, ROI_TOP), (width, ROI_BOTTOM), (0, 255, 0), 2)
    cv2.line(frame, (width // 2, ROI_TOP), (width // 2, ROI_BOTTOM), (0, 0, 255), 2)
    for x in (left_x, right_x):
        if x is not None:
            cv2.circle(frame, (x, y), 8, (255, 0, 0), -1)
    cv2.putText(frame, direction, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imshow("Camera", frame)
    cv2.imshow("Mask", mask)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
