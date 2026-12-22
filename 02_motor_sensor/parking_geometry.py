"""오른쪽 평행주차용 계산 예제. 직접 실행해도 모터는 움직이지 않는다.

거리 단위는 cm. 바퀴 직결, 평지, 미끄럼 없는 제자리 회전을 가정한다.
기준점은 두 구동 바퀴 사이의 중앙이다. 진입 전 도로와 평행하게 정렬한다.
"""
from math import atan2, degrees, hypot, isfinite, pi


def plan(back_cm, right_cm, track_cm, diameter_cm, turn_gain=1.0):
    """목표까지 뒤/오른쪽 거리, 좌우 바퀴 중심 간격, 바퀴 지름을 받는다.
    turn_gain은 시험 회전 시 목표 차체각 / 실측 차체각으로 보정한다.
    반환값은 (차체 회전각, 제자리 회전용 모터 각도, 후진용 모터 각도).
    """
    values = (back_cm, right_cm, track_cm, diameter_cm, turn_gain)
    if not all(isfinite(v) and v > 0 for v in values):
        raise ValueError("거리, 치수, 보정계수는 양의 유한값이어야 합니다.")
    heading = degrees(atan2(right_cm, back_cm))
    turn = round(heading * track_cm / diameter_cm * turn_gain)
    travel = round(360 * hypot(back_cm, right_cm) / (pi * diameter_cm))
    if min(turn, travel) < 1:
        raise ValueError("이동량이 모터의 각도 단위보다 작습니다.")
    return heading, turn, travel


if __name__ == "__main__":
    # 가상 치수로 계산만 확인한다. 차체와 기둥 간 충돌 여부는 별도 확인 필요.
    for back in (12, 18):
        angle, turn, travel = plan(back, 10, 12, 5.6)
        print(f"뒤 {back} cm, 우측 10 cm → 차체 좌회전 {angle:.1f}°, "
              f"바퀴 회전 {turn}°, 후진 {travel}°, 반대 회전 {turn}°")
