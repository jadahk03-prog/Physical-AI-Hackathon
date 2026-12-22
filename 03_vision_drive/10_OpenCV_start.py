# 10. 카메라 켜기 (슬라이드: 카메라 확인하기)
# 화면 왼쪽 위에 FPS(1초에 몇 장)가 보입니다. 화면을 클릭하고 q를 누르면 종료합니다.
import cv2
import time


def open_camera(width=640, height=480):
    """카메라를 켜고 화면 크기를 정합니다."""
    cap = cv2.VideoCapture(0)                                       # /dev/video0
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # 압축해서 받기 (빠름)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                             # 가장 최근 사진만 받기
    return cap


def show_fps(frame, last_time):
    """지난 사진과의 시간 차이로 FPS를 계산해 화면에 씁니다."""
    now = time.time()
    fps = 1 / max(now - last_time, 1e-6)
    cv2.putText(frame, f"FPS {fps:.0f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return now


cap = open_camera()
last = time.time()

while True:
    ret, frame = cap.read()
    if not ret:                 # 카메라에서 화면을 못 받으면 종료
        print("카메라를 찾을 수 없습니다. 케이블과 ls /dev/video0 을 확인하세요")
        break
    frame = cv2.flip(frame, 1)  # 0 = 상하, 1 = 좌우, -1 = 상하+좌우 뒤집기
    last = show_fps(frame, last)
    cv2.imshow("Camera", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):   # q를 누르면 종료
        break

cap.release()
cv2.destroyAllWindows()
