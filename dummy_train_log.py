import torch
import time
import datetime
import subprocess
import os
import re

LOG_DIR = "/root/Storage/gpu-dummy"
os.makedirs(LOG_DIR, exist_ok=True)
LOG_FILE = f"{LOG_DIR}/gpu_load.log"

DEVICE = "cuda"
MATRIX_SIZE = 6144
SLEEP = 0.001

A = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device=DEVICE)
B = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device=DEVICE)

print(f"🚀 GPU dummy load started. Logging to: {LOG_FILE}")

def get_gpu_status():
    try:
        result = subprocess.check_output(
            ["nvidia-smi",
             "--query-gpu=utilization.gpu,memory.used,temperature.gpu",
             "--format=csv,noheader,nounits"]
        )
        output = result.decode("utf-8").strip()

        # 여러 줄일 수 있으므로 첫 줄만 사용
        first_line = output.split("\n")[0]

        # 숫자 3개만 추출 (GPU util, mem used, temp)
        nums = re.findall(r"\d+", first_line)

        # 혹시 3개 이상 나오면 앞 3개만 사용
        return nums[:3]

    except Exception as e:
        return ["0", "0", "0"]

# Header
with open(LOG_FILE, "w") as f:
    f.write("timestamp,gpu_util,memory_used,temp\n")

while True:
    # GPU 연산
    C = torch.matmul(A, B)
    torch.cuda.synchronize()

    gpu_util, mem_used, temp = get_gpu_status()

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"{timestamp},{gpu_util},{mem_used},{temp}\n"

    with open(LOG_FILE, "a") as f:
        f.write(line)

    time.sleep(SLEEP)
