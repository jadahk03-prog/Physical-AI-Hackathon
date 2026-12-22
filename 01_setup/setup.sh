#!/bin/bash
# 1차시 환경 설정 — 라즈베리파이 터미널에서 이 폴더로 이동한 뒤:
#   bash setup.sh          전부 설치 (약 20~30분, 대부분 YOLO)
#   bash setup.sh basic    1~3차시에 필요한 것만 먼저 설치
#   bash setup.sh yolo     YOLO만 나중에 설치 (4차시 전까지)
# 인터넷 필요. 중간에 끊기면 같은 명령을 다시 실행하면 됩니다. 끝나면 재부팅하세요.
set -e
MODE="${1:-all}"
# 라즈베리파이 기본 설정의 piwheels 대신 공식 PyPI만 사용 (piwheels 파일 오류로 설치가 실패한 적이 있음)
export PIP_CONFIG_FILE=/dev/null

case "$MODE" in all|basic|yolo) ;; *) echo "사용법: bash setup.sh [all|basic|yolo]"; exit 1 ;; esac
if [ "$(id -u)" -eq 0 ]; then
  echo "sudo 없이 실행하세요: bash setup.sh   (sudo를 붙이면 가상환경이 /root에 만들어집니다)"; exit 1
fi
if ! grep -q "bookworm" /etc/os-release || [ "$(uname -m)" != "aarch64" ]; then
  echo "이 수업은 Raspberry Pi OS (Legacy, 64-bit) = Bookworm 64-bit 기준입니다. OS를 다시 확인하세요."; exit 1
fi

# 수업 중에 새 버전이 나와도 모든 팀이 같은 환경이 되도록 버전을 고정합니다.
OPENCV="opencv-python==4.11.0.86"   # 고정하지 않으면 5.x가 설치됩니다
NUMPY="numpy<2"                     # 라즈베리파이 기본 패키지와 충돌 방지
TORCH="torch==2.12.1 torchvision==0.27.1"
YOLO="ultralytics==8.4.77 ncnn==1.0.20261020"
# 2025-08-27 이전에 판매된 Build HAT이면 아래를 "HandsON-BuildHat-API==1.0.4"로 바꾸세요 (통신 방식이 다릅니다)
BUILDHAT="HandsON-BuildHat-API==1.1.0"

if [ "$MODE" != "yolo" ]; then
  echo "[1/5] 패키지 목록 업데이트 & 업그레이드"
  sudo apt update && sudo apt upgrade -y

  echo "[2/5] 시스템 패키지: pip/venv, 한글 폰트, Geany"
  sudo apt install -y python3-pip python3-venv fonts-unfonts-core geany
  # Geany에서 F5로 실행하면 가상환경(~/env) 파이썬을 쓰도록 설정
  mkdir -p ~/.config/geany/filedefs
  printf '[build-menu]\nEX_00_LB=_Execute\nEX_00_CM=/home/pi/env/bin/python3 "%%f"\nEX_00_WD=%%d\n' > ~/.config/geany/filedefs/filetypes.python

  echo "[3/5] 인터페이스: I2C 켜기, Serial Port 켜기 + Serial Console 끄기(Build HAT), VNC 켜기"
  sudo raspi-config nonint do_i2c 0
  sudo raspi-config nonint do_serial_hw 0
  sudo raspi-config nonint do_serial_cons 1
  sudo raspi-config nonint do_vnc 0

  echo "      연결 안정화: 와이파이 절전 끄기, 이름(raspi-01.local) 접속 켜기, VNC 화면 1280x720"
  printf '[connection]\nwifi.powersave = 2\n' | sudo tee /etc/NetworkManager/conf.d/99-wifi-powersave-off.conf >/dev/null
  sudo apt install -y avahi-daemon
  sudo systemctl enable --now avahi-daemon
  sudo raspi-config nonint do_vnc_resolution 1280x720 || true   # 모니터 없이 쓸 때 화면 크기 고정 (전송량 감소)

  echo "[4/5] 가상환경 ~/env + 로봇·카메라·통신 라이브러리"
  python3 -m venv --system-site-packages ~/env
  source ~/env/bin/activate
  pip install --upgrade pip          # 기본 pip(23.0)는 오래돼 torch 설치 중 이름 검사 오류가 남
  pip install "$NUMPY" "$OPENCV" "$BUILDHAT" "paho-mqtt==2.1.0"
fi

if [ "$MODE" != "basic" ]; then
  if [ ! -f ~/env/bin/activate ]; then echo "먼저 bash setup.sh basic 을 실행하세요."; exit 1; fi
  source ~/env/bin/activate
  pip install --upgrade pip
  echo "[5/5] YOLO 설치 (4차시용). CPU 전용 torch를 먼저 깔아야 CUDA 패키지를 받지 않습니다"
  pip install $TORCH --index-url https://download.pytorch.org/whl/cpu
  pip install "$NUMPY" "$OPENCV" $YOLO
fi

echo ""
echo "완료! 재부팅(sudo reboot) 후 아래 명령으로 점검하세요:"
echo "  source ~/env/bin/activate && cd $(pwd) && python check_env.py"
