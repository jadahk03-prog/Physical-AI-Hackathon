# Physical AI Hackathon 인천대 x 울산대

Raspberry Pi와 LEGO Build HAT 기반 로봇에 카메라·센서 인식과 주행 제어를 적용합니다.

## 최종 주행 버전

최종 주행 코드는 [`race simpe/race simpe.txt`](./race%20simpe/race%20simpe.txt)입니다. 레이스 코드와 함께 사용하는 차선 인식·주행 모듈은 [`race simpe/race drvie.txt`](./race%20simpe/race%20drvie.txt)에서 확인할 수 있습니다.

현재 두 파일은 `.txt`로 보관되어 있습니다. Raspberry Pi에서 실행할 때는 같은 디렉터리에 각각 `race_simple.py`, `race_drive.py`라는 이름으로 준비한 뒤, 프로젝트 환경에 맞는 Python으로 실행하세요.

```bash
python3 race_simple.py
```

연습 시에는 `--no-motor`(모터 비활성화), `--no-yolo`(YOLO 비활성화), `--no-park`(주차 비활성화), `--no-mqtt`(MQTT 비활성화) 옵션을 사용할 수 있습니다.

## 대회 주행 구현 성과

2026년 울산대학교·인천대학교 초광역 Physical AI 해커톤에서 **20팀 중 4위**를 기록했습니다. 완주 기록은 **44초**이며, **우수상**을 수상했습니다.

![우수상 수상 사진](assets/images/award.png)

- 카메라 영상에서 HSV·Lab 기반으로 노란 차선을 검출하고, 2-원호 경로 추적으로 차선을 따라 주행합니다.
- 빨간색 출발선과 YOLO 표지판을 인식해 정지·출발하는 미션을 구현했습니다.
- 거리 센서를 활용한 기둥 감지와 주차 동작을 통합했습니다.
- ArUco 마커 인식과 MQTT 통신을 이용한 풍차 미션도 주행 코드에 연결했습니다.
- 직선·곡선 주행 속도 조절과 차선 인식 디버깅 기능을 마련했습니다.

![대회 주행 현장](assets/images/competition-track.png)

## 대회 미션

트랙을 따라 차선을 유지하며 아래 미션을 순서대로 수행하고, 지정된 구역에 정확히 주차하는 것이 목표입니다.

![대회 미션 코스 안내](assets/images/mission-map.png)

1. **AI 감지** — 카메라와 YOLO로 트랙의 AI 표지판(인형)을 인식합니다.
2. **주차 1** — 기둥을 감지하고 첫 번째 주차 동작을 수행합니다.
3. **S 코스** — 차선 인식을 바탕으로 S자 구간을 주행합니다.
4. **MQTT** — ArUco 마커를 인식해 정차한 뒤 MQTT로 풍차 미션을 수행합니다.
5. **주차 2** — 주차 표지판을 인식해 마지막 지정 구역에 주차하고 주행을 마칩니다.

## 주행 트랙 및 비전 디버깅

![주행 트랙 전경](assets/images/track-overview.png)

![노란색 차선 HSV 범위 튜닝 화면](assets/images/yellow-hsv-tuning.png)

![차선 검출 및 경로 추적 디버깅 화면](assets/images/vision-debug.png)

## 프로젝트 구성

| 경로 | 내용 |
| --- | --- |
| `01_setup/` | 환경 설정과 기기 점검 |
| `02_motor_sensor/` | 모터·센서 기초 및 주차 미션 |
| `03_vision_drive/` | OpenCV 차선 인식과 비전 주행 |
| `04_yolo/` | YOLO 객체 인식 |
| `05_mqtt/` | ArUco 및 MQTT 통신 |
| `06_challenge/` | 통합 챌린지 주행 |
| `race simpe/` | 레이스 최종본 및 주행 튜닝 코드 |
