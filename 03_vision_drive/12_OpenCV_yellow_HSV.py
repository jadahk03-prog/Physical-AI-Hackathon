# 12. 노란색만 골라내기
# 슬라이더로 LOWER(아래)와 UPPER(위) 값을 맞춰 Mask에 노란 라인만 하얗게 남기세요.
# 카메라 화면을 위아래로 드래그하면 ROI가 바뀝니다.
# q: 값을 출력하고 종료 → 출력된 세 줄을 주행 코드 맨 위 "설정값"에 붙여 넣기
import cv2
import numpy as np

WIN = "Yellow HSV"
START = {"LOWER H": 20, "LOWER S": 80, "LOWER V": 120,     # 노란색 시작값
         "UPPER H": 40, "UPPER S": 255, "UPPER V": 255}
MAX = {"H": 179, "S": 255, "V": 255}
roi = [180, 300]
drag = [None]
bars = {}


def on_mouse(event, x, y, flags, param):
    if x >= 320:                                    # 왼쪽 카메라 화면에서만
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        drag[0] = y * 2                             # 화면을 반으로 줄였으므로 x2
    elif event == cv2.EVENT_LBUTTONUP and drag[0] is not None:
        if abs(y * 2 - drag[0]) > 15:
            roi[:] = [min(drag[0], y * 2), max(drag[0], y * 2)]
        drag[0] = None


def color_bars(lower, upper):
    """H·S·V 막대. 고른 범위는 빨간 네모, 빠지는 곳은 어둡게"""
    key = (tuple(lower), tuple(upper))
    if key in bars:                                 # 값이 그대로면 다시 그리지 않음
        return bars[key]
    if len(bars) > 50:
        bars.clear()
    p = np.full((150, 640, 3), 245, np.uint8)
    hue = (lower[0] + upper[0]) // 2
    for i, ch in enumerate("HSV"):
        t = np.linspace(0, MAX[ch], 500)
        hsv = np.full((24, 500, 3), 255, np.uint8)
        hsv[:, :, 0] = t if ch == "H" else hue
        hsv[:, :, i] = t
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        keep = (t >= lower[i]) & (t <= upper[i])
        img[:, ~keep] //= 4
        xs = np.where(keep)[0]
        if len(xs):
            cv2.rectangle(img, (int(xs[0]), 0), (int(xs[-1]), 23), (0, 0, 255), 2)
        y = 14 + i * 46
        cv2.putText(p, f"{ch}  {lower[i]} ~ {upper[i]}", (10, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1, cv2.LINE_AA)
        p[y:y + 24, 130:630] = img
    bars[key] = p
    return p


def save(lower, upper):
    print("\n---- 주행 코드 맨 위 설정값에 붙여 넣으세요 ----")
    print(f"ROI_TOP, ROI_BOTTOM = {roi[0]}, {roi[1]}")
    print(f"LOWER = np.array({lower})")
    print(f"UPPER = np.array({upper})")


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cv2.namedWindow(WIN)
cv2.setMouseCallback(WIN, on_mouse)
for name, val in START.items():
    cv2.createTrackbar(name, WIN, val, MAX[name[-1]], lambda x: None)

while True:
    ret, frame = cap.read()
    if not ret:
        break
    v = {n: cv2.getTrackbarPos(n, WIN) for n in START}
    lower = [v["LOWER H"], v["LOWER S"], v["LOWER V"]]
    upper = [v["UPPER H"], v["UPPER S"], v["UPPER V"]]

    # Mask: ROI 부분만 노란색 찾기
    mask = np.zeros(frame.shape[:2], np.uint8)
    hsv = cv2.cvtColor(frame[roi[0]:roi[1]], cv2.COLOR_BGR2HSV)
    mask[roi[0]:roi[1]] = cv2.inRange(hsv, np.array(lower), np.array(upper))

    # 카메라 | Mask 를 같은 크기(320x240)로 나란히
    cv2.rectangle(frame, (0, roi[0]), (639, roi[1]), (0, 255, 0), 3)
    cam = cv2.resize(frame, (320, 240))
    msk = cv2.cvtColor(cv2.resize(mask, (320, 240)), cv2.COLOR_GRAY2BGR)
    cv2.imshow(WIN, np.vstack([np.hstack([cam, msk]), color_bars(lower, upper)]))

    key = cv2.waitKey(1) & 0xFF
    if key == ord("r"):                             # r: 시작값으로
        for n, val in START.items():
            cv2.setTrackbarPos(n, WIN, val)
    elif key == ord("q"):
        save(lower, upper)
        break

cap.release()
cv2.destroyAllWindows()
