# 23. ArUco 마커 만들기 (4X4, ID 0~9)
# 실행하면 이 파일 옆 markers 폴더에 marker_0.png ~ marker_9.png 가 생깁니다. 인쇄해서 쓰세요.
import cv2
import os

SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "markers")
os.makedirs(SAVE_DIR, exist_ok=True)

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

for marker_id in range(10):
    marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, 400)
    # 흰 테두리가 있어야 잘 인식됩니다
    marker = cv2.copyMakeBorder(marker, 50, 50, 50, 50, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(marker, f"ID {marker_id}", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, 0, 2)
    filename = os.path.join(SAVE_DIR, f"marker_{marker_id}.png")
    cv2.imwrite(filename, marker)
    print(filename, "저장")
