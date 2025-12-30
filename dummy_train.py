#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
gpu_burn_train.py
- 랜덤 이미지/라벨을 생성해서 CNN을 무한 루프로 학습시켜 GPU를 계속 사용하게 만듦.
- 실제 학습 목적 X, GPU 사용률 테스트/고정에만 사용.
"""

import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 112x112
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 56x56
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),          # 28x28
            nn.Flatten(),
            nn.Linear(256 * 28 * 28, 1024),
            nn.ReLU(),
            nn.Linear(1024, num_classes),
        )

    def forward(self, x):
        return self.net(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=64,
                        help="배치 사이즈 (클수록 GPU 더 많이 씀)")
    parser.add_argument("--image-size", type=int, default=224,
                        help="가짜 이미지 한 변 크기")
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda",
                        help="'cuda', 'cuda:0', 'cuda:1' 등")
    parser.add_argument("--sleep", type=float, default=0.0,
                        help="각 step 후 잠깐 쉬는 시간(초). 0이면 풀부하.")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="0이면 무한 루프, 0보다 크면 해당 step까지만 실행")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 사용 불가. GPU 서버 맞는지 / 드라이버 확인 필요")

    device = torch.device(args.device)

    print(f"[INFO] device = {device}")
    print(f"[INFO] batch_size = {args.batch_size}, image_size = {args.image_size}")

    torch.backends.cudnn.benchmark = True  # 성능 최적화

    model = SimpleCNN(num_classes=args.num_classes).to(device)
    model.train()

    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()

    batch_size = args.batch_size
    img_size = args.image_size

    # 입력/라벨 텐서 미리 만들어두고 매 step마다 값만 바꿔서 사용 (메모리 안정성 ↑)
    inputs = torch.empty(batch_size, 3, img_size, img_size, device=device)
    targets = torch.empty(batch_size, dtype=torch.long, device=device)

    step = 0
    start_time = time.time()

    while True:
        try:
            # 가짜 데이터 채우기
            inputs.normal_()
            targets.random_(0, args.num_classes)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            step += 1
            if step % 50 == 0:
                elapsed = time.time() - start_time
                print(f"[STEP {step}] loss={loss.item():.4f} elapsed={elapsed:.1f}s",
                      flush=True)

            if args.max_steps > 0 and step >= args.max_steps:
                print(f"[INFO] max_steps={args.max_steps} 도달, 종료")
                break

            if args.sleep > 0:
                time.sleep(args.sleep)

        except RuntimeError as e:
            # 주로 CUDA out of memory 같은 에러 방지용
            msg = str(e)
            print(f"[WARN] RuntimeError 발생: {msg}", flush=True)
            if "out of memory" in msg:
                print("[WARN] CUDA OOM 감지 → cache 비우고 5초 대기 후 계속 시도", flush=True)
                torch.cuda.empty_cache()
                time.sleep(5)
                continue
            else:
                # 다른 CUDA 에러면 그냥 터뜨려서 로그라도 보게
                raise


if __name__ == "__main__":
    main()
