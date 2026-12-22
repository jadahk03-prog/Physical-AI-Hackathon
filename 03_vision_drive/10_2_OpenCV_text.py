# 10-2. 영상에 글자 쓰기 (슬라이드: 영상 텍스트 출력하기)
# "Hello" 대신 나만의 글자를 넣어 보세요. 한글은 지원되지 않습니다. 종료: q
import cv2
import time

cap = cv2.VideoCapture(0)                # /dev/video0
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)    # 화면 크기를 640x480으로 고정 (ROI 숫자가 이 크기 기준)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
time.sleep(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)

    # cv2.putText(이미지, 글자, (x, y), 글꼴, 크기, 색(B, G, R), 두께)
    cv2.putText(frame, "Hello", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Camera", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
