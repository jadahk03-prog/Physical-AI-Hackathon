#!/usr/bin/env python3
"""기둥 순서 판정 테스트 (가짜 거리 센서, 모터 없음).  python3 tests/test_pillar.py"""
import importlib.util
import os

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "vpd", os.path.join(HERE, "..", "06_challenge", "vision_parking_drive.py"))
vpd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vpd)


class FakeDistance:
    def __init__(self, values):
        self.values = list(values)

    def get_distance_cm(self):
        value = self.values.pop(0) if self.values else -1
        if value == "error":
            raise OSError("센서 읽기 실패")
        return value


def run(values, dt=0.07):
    """읽기마다 dt초가 지난다고 보고, 주차가 시작된 읽기 번호(없으면 None)를 돌려준다."""
    car = vpd.VisionParkingDrive.__new__(vpd.VisionParkingDrive)
    car.distance = FakeDistance(values)
    car.reset_state()
    for i in range(len(values)):
        if car.update_pillar_sequence(i * dt):
            return i
    return None


FAR = [-1] * 12          # 0.84초 동안 아무것도 없음 (0.6초 기준을 넘김)
cases = {
    "정상: 기둥1 -> 지나감 -> 기둥2": ([10, 10, 10] + FAR + [9, 9], 16),
    "잡음 한 번(15cm 미만 1회)은 무시": ([-1, 8, -1, -1] + FAR + [9, 9], None),
    "센서가 3번 놓쳐도 같은 기둥을 두 번 세지 않음": ([10, 10, -1, -1, -1, 10, 10, 10], None),
    "None / -1 / 0 / 예외는 근접 아님": ([None, -1, 0, "error", None], None),
    "기둥1 직후 0.6초 안에 다시 가까워져도 기둥2 아님": ([10, 10] + [-1] * 5 + [10, 10], None),
}
failed = 0
for name, (values, expected) in cases.items():
    got = run(values)
    ok = got == expected
    failed += not ok
    print(f"{'OK  ' if ok else 'FAIL'} {name}: 주차 시작 읽기={got} (기대 {expected})")
raise SystemExit(1 if failed else 0)
