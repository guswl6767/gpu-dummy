#!/usr/bin/env bash
# GPU 0,1,2에 gpu_burn_train.py를 병렬로 계속 돌리는 스크립트
# 프로세스가 죽으면 5초 후 자동 재실행

PYTHON_BIN="/home/ubuntu/miniforge3/envs/pt25_py311/bin/python3"
SCRIPT_PATH="/home/ubuntu/Projects/gpu-dummy/dummy_train.py"

BATCH_SIZE=64
IMAGE_SIZE=224

run_one_gpu() {
  local gpu_id=$1
  echo "[INFO] GPU ${gpu_id} worker 시작"

  while true; do
    CUDA_VISIBLE_DEVICES=${gpu_id} "${PYTHON_BIN}" "${SCRIPT_PATH}" \
      --batch-size "${BATCH_SIZE}" \
      --image-size "${IMAGE_SIZE}" \
      --device cuda \
      2>&1 | sed "s/^/[GPU ${gpu_id}] /"

    echo "[WARN] GPU ${gpu_id} 프로세스 종료됨. 5초 후 재시작"
    sleep 5
  done
}

# 백그라운드로 0,1,2 번 GPU에 각각 실행
run_one_gpu 0 &
run_one_gpu 1 &
run_one_gpu 2 &
run_one_gpu 3 &

# 모든 백그라운드 job 기다리기
wait
