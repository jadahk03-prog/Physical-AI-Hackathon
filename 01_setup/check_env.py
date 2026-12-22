"""1차시 환경 점검: 라즈베리파이에서  python check_env.py  실행 -> [X] 항목만 해결하면 됩니다.
로봇은 연결하지 않아도 됩니다. 로봇을 연결한 뒤(2차시) 다시 실행하면 모터·센서 포트 배선까지 확인합니다."""
import importlib
import os
import re
import signal
import socket
import sys


def check(name, fn, hint):
    try:
        msg = fn()
        print(f"[OK] {name}" + (f" ({msg})" if msg else ""))
        return True
    except Exception as e:
        print(f"[X]  {name}: {e}\n     -> {hint}")
        return False


def in_venv():
    if sys.prefix == sys.base_prefix:
        raise RuntimeError(f"가상환경이 아닌 {sys.executable}로 실행됨")
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError(f"Python {sys.version.split()[0]} (수업 기준은 3.11)")
    return f"Python {sys.version.split()[0]}"


def module(name):
    return lambda: getattr(importlib.import_module(name), "__version__", "")


def opencv():
    import cv2
    if not cv2.__version__.startswith("4."):
        raise RuntimeError(f"버전이 {cv2.__version__} (수업 기준은 4.x)")
    return cv2.__version__


def serial_port_on():
    # /dev/serial0은 라즈베리파이 5에서 Serial Port를 꺼도 있으므로, Build HAT이 쓰는 장치를 직접 확인합니다.
    for p in ("/dev/ttyAMA0", "/dev/ttyS0"):
        if os.path.exists(p):
            return p
    raise FileNotFoundError("/dev/ttyAMA0 (Pi 4는 /dev/ttyS0) 없음")


def serial_console_off():
    # 부팅하면 serial0이 실제 장치 이름으로 바뀌므로 그 이름으로 찾습니다. (ttyAMA10은 별도 단자라 괜찮음)
    with open("/proc/cmdline") as f:
        m = re.search(r"console=(serial0|ttyAMA0|ttyS0)\b", f.read())
    if m:
        raise RuntimeError(f"Serial Console이 켜져 있음 ({m.group(1)})")


def build_hat():
    """Build HAT이 응답하는지, config.py의 포트대로 꽂혀 있는지 확인"""
    import config

    def timeout(*_):
        raise TimeoutError("Build HAT이 3초 동안 응답하지 않음")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(3)  # 응답이 없으면 라이브러리가 끝없이 기다리므로 3초 뒤 끊습니다
    try:
        from HandsON_BuildHat_API import BuildHat
        hat = BuildHat()
        if not hasattr(hat, "show_connected_modules"):  # 구버전 라이브러리(1.0.4)
            hat.start_button.is_pressed()
            return "응답 확인, 포트는 직접 확인하세요"
        found = hat.show_connected_modules()
    finally:
        signal.alarm(0)

    want = [("왼쪽 모터", config.LEFT_MOTOR, "Motor"), ("오른쪽 모터", config.RIGHT_MOTOR, "Motor"),
            ("컬러센서", config.COLOR_PORT, "ColorSensor"), ("거리센서", config.DISTANCE_PORT, "DistanceSensor")]
    wrong = [f"{n} {p}포트 = {found[p] or '비어 있음'}" for n, p, kind in want if kind not in found[p]]
    if wrong:
        raise RuntimeError(", ".join(wrong))
    return " ".join(f"{p}:{m}" for p, m in found.items() if m)


def camera():
    import cv2
    for i in range(5):
        cap = cv2.VideoCapture(i)
        ok, frame = cap.read()
        cap.release()
        if ok:
            return f"{i}번, {frame.shape[1]}x{frame.shape[0]}"
    raise RuntimeError("0~4번 카메라에서 프레임을 읽지 못함")


def broker():
    import config
    socket.create_connection((config.BROKER, 1883), timeout=2).close()
    return config.BROKER


today = [
    ("가상환경 ~/env", in_venv, "source ~/env/bin/activate 후 다시 실행 / VS Code는 인터프리터를 ~/env/bin/python으로"),
    ("numpy", module("numpy"), "bash setup.sh basic 다시 실행"),
    ("OpenCV (cv2)", opencv, "가상환경에서 pip install opencv-python==4.11.0.86"),
    ("Build HAT 라이브러리", module("HandsON_BuildHat_API"), "Serial Port를 켜고 재부팅했는지 확인, 그래도 안 되면 bash setup.sh basic"),
    ("Serial Port 켜짐", serial_port_on, "Raspberry Pi Configuration > Interfaces > Serial Port 켜고 재부팅"),
    ("Serial Console 꺼짐", serial_console_off, "Interfaces > Serial Console 끄고 재부팅 (켜져 있으면 Build HAT과 충돌)"),
]
later = [
    ("Build HAT 응답 + 포트 배선 (로봇 연결 후)", build_hat,
     "배터리 전원과 케이블 확인, 배선이 다르면 config.py 수정 / 계속 응답이 없으면 선생님께 (구형 HAT은 라이브러리 1.0.4 필요)"),
    ("카메라 (3차시)", camera, "USB 케이블 확인"),
    ("ultralytics (4차시 YOLO)", module("ultralytics"), "bash setup.sh yolo"),
    ("paho-mqtt (5차시)", module("paho.mqtt.client"), "pip install paho-mqtt"),
    ("MQTT 브로커 연결 (5차시)", broker, "config.py의 BROKER IP, 같은 네트워크인지 확인"),
]

if __name__ == "__main__":
    print("== 오늘 필요한 항목 ==")
    ok = sum([check(*c) for c in today])
    print("\n== 나중에 쓰는 항목 (지금은 [X]여도 괜찮아요) ==")
    for c in later:
        check(*c)
    print(f"\n오늘 필요한 항목 {ok}/{len(today)} 통과" + (" - 준비 완료!" if ok == len(today) else " - [X] 항목을 해결하고 다시 실행하세요"))
