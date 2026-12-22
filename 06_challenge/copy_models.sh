#!/bin/bash
# 4차시에서 학습한 표지판 모델을 6차시 폴더로 복사합니다.
# 사용법: 라즈베리파이 터미널에서  cd ~/Desktop/06_challenge && bash copy_models.sh
cd "$(dirname "$0")"
SRC="../04_yolo"
for f in best.pt best_ncnn_model; do
  if [ -e "$SRC/$f" ]; then
    cp -r "$SRC/$f" .
    echo "복사함: $f"
  else
    echo "없음: $f"
  fi
done
echo "완료. 모델이 없으면 best(sample).pt로 달립니다."
