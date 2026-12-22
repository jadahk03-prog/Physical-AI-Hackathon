# 18. 학습용 사진 찍기
# 스페이스 = 한 장 저장 / a = 자동 촬영 켜기·끄기(0.5초마다) / q = 종료
# 사진은 이 파일 옆 photos 폴더에 저장됩니다. 물체를 여러 각도·거리·조명에서 50장 이상 찍으세요.
import cv2
import os
import time

SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "photos")
os.makedirs(SAVE_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

count = len(os.listdir(SAVE_DIR))   # 이어 찍어도 번호가 겹치지 않게
auto = False
last_save = 0

def save(frame):
    global count
    name = os.path.join(SAVE_DIR, f"photo_{int(time.time())}_{count:04d}.jpg")
    cv2.imwrite(name, frame)
    count += 1
    print("저장:", name)

while True:
    ret, frame = cap.read()
    if not ret:
        print("카메라를 읽지 못했습니다. 연결을 확인하세요.")
        break

    if auto and time.time() - last_save > 0.5:
        save(frame)
        last_save = time.time()

    view = frame.copy()       # 글씨는 화면에만 표시 (저장되는 사진에는 안 들어감)
    cv2.putText(view, f"Saved: {count}  AUTO: {'ON' if auto else 'OFF'}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.imshow("Capture", view)

    key = cv2.waitKey(1) & 0xFF
    if key == ord(' '):
        save(frame)
    elif key == ord('a'):
        auto = not auto
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"전체 {count}장")
