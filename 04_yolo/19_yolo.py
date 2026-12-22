# 19. 내가 학습한 YOLO 모델로 물체 찾기
# 준비: 코랩에서 받은 best.pt를 이 파일과 같은 폴더(04_yolo)에 넣으세요.
# 종료: 영상 창을 클릭하고 q
import os
import cv2
from ultralytics import YOLO

MODEL = "best.pt"   # 모델 파일 이름


path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL)   # 이 파일이 있는 폴더에서 찾기
if not os.path.exists(path):
    raise SystemExit(f"{MODEL} 파일이 없습니다. 04_yolo 폴더에 넣었는지 확인하세요.")
model = YOLO(path, task="detect")    # 모델 불러오기

cap = cv2.VideoCapture(0)            # 카메라 켜기
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

count = 0
annotated = None                     # 박스를 그린 화면

while True:
    ret, frame = cap.read()          # 사진 한 장
    if not ret:
        break
    count += 1

    # 3장에 한 번만 YOLO 실행 (라즈베리파이가 덜 느려짐)
    if count % 3 == 0:
        results = model(frame, conf=0.5, imgsz=320, verbose=False)   # conf 0.5 = 50% 이상 확실한 것만
        annotated = results[0].plot()                                # 찾은 물체에 박스 그리기

        if len(results[0].boxes) == 0:
            print("no detections")
        for box in results[0].boxes:                 # 찾은 물체마다
            label = model.names[int(box.cls)]        # 이름
            conf = float(box.conf)                   # 확실한 정도 (0~1)
            box_w = float(box.xywh[0][2])            # 박스 너비 = 물체가 가까울수록 커짐
            print(f"label: {label}  conf: {conf:.2f}  box_w: {box_w:.0f}")

    cv2.imshow("YOLO", annotated if annotated is not None else frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
