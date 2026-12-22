# 11. 관심영역(ROI) 잘라내기 (슬라이드: ROI 예시코드)
# ROI_TOP, ROI_BOTTOM을 바꿔서 라인이 잘 보이는 영역을 찾으세요. 종료: q
import cv2

cap = cv2.VideoCapture(0)                # /dev/video0
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)    # 화면 크기를 640x480으로 고정 (ROI 숫자가 이 크기 기준)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# ROI 설정 (y좌표, 화면 높이 480 기준)
ROI_TOP = 270
ROI_BOTTOM = 450

while True:
    ret, frame = cap.read()
    if not ret:
        break
    height, width = frame.shape[:2]

    # 원본 화면에 ROI 위치를 초록 사각형으로 표시
    cv2.rectangle(frame, (0, ROI_TOP), (width, ROI_BOTTOM), (0, 255, 0), 2)
    cv2.putText(frame, "ROI", (10, ROI_TOP + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # ROI = frame[세로 범위, 가로 범위]
    roi = frame[ROI_TOP:ROI_BOTTOM, 0:width]

    cv2.imshow("Original", frame)
    cv2.imshow("ROI", roi)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
