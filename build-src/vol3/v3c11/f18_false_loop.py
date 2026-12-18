# SLAM 3일차 · 18교시 그림: 쌍둥이 방, 거짓 루프 셋과 커널별 결과, 커널의 무게 곡선
import matplotlib.pyplot as plt
import numpy as np

import 그림도구
import 슬램실습
from 루프심화 import 가우스뉴턴_펴기, 커널_무게
from 방장면 import 라이다_스캔, 방_만들기, 스캔_점들
from 장면심화 import 쌍둥이_간격, 쌍둥이방_만들기
from 주행데이터 import 주행_기록
from 포즈도구 import 점_옮기기, 포즈_행렬

# 1) 쌍둥이 방
모델, 데이터 = 쌍둥이방_만들기()
생성기 = np.random.default_rng(0)
그림, 칸 = plt.subplots(figsize=(10, 3.9))
그림도구.방_그리기(칸, 모델)
for 포즈, 색 in [([2.0, 1.5, 0.3], "tab:red"), ([2.0 + 쌍둥이_간격, 1.5, 0.3], "tab:blue")]:
    점 = 점_옮기기(포즈_행렬(포즈), 스캔_점들(라이다_스캔(모델, 데이터, 포즈, 생성기, 0.02)))
    칸.scatter(점[:, 0], 점[:, 1], s=5, color=색)
    칸.arrow(포즈[0], 포즈[1], 0.5 * np.cos(포즈[2]), 0.5 * np.sin(포즈[2]), width=0.06, color="tab:green")
칸.set_xlim(-0.6, 14.6)
칸.set_ylim(-0.6, 5.6)
칸.set_title("가구까지 똑같은 두 방: 빨간 스캔과 파란 스캔은 로봇 기준으로 똑같다")
그림.tight_layout()
그림.savefig("twin.png", dpi=200)

# 2) 거짓 루프 셋과 커널
참_포즈들, 바퀴_증분들, 스캔들 = 주행_기록(레이_개수=90)
정합_포즈들, 이웃_간선들 = 슬램실습.정합_오도메트리(스캔들, 바퀴_증분들, 참_포즈들[0])
루프_간선들 = 슬램실습.루프_찾기(정합_포즈들, 스캔들)
거짓_간선들 = [(0, 42, np.zeros(3)), (10, 60, np.zeros(3)), (25, 70, np.zeros(3))]
방, _ = 방_만들기()
그림, 칸들 = plt.subplots(1, 3, figsize=(15, 4.6))
for 칸, 커널, 제목 in zip(칸들, [None, "huber", "cauchy"], ["커널 없음", "Huber", "Cauchy"]):
    펴진, _, _, _ = 가우스뉴턴_펴기(정합_포즈들, 이웃_간선들 + 루프_간선들 + 거짓_간선들, 반복=30, 커널=커널)
    오차 = np.linalg.norm(펴진[:, :2] - 참_포즈들[:, :2], axis=1).mean()
    그림도구.방_그리기(칸, 방)
    칸.plot(참_포즈들[:, 0], 참_포즈들[:, 1], color="0.3", lw=4, alpha=0.3)
    for 가, 나, _ in 거짓_간선들:
        칸.plot(참_포즈들[[가, 나], 0], 참_포즈들[[가, 나], 1], "--", color="tab:red", lw=1.2)
    칸.plot(펴진[:, 0], 펴진[:, 1], "o-", ms=2, lw=1, color="tab:blue")
    칸.set_xlim(-3, 13)
    칸.set_ylim(-3, 11)
    칸.set_title(f"{제목}: 위치 오차 평균 {오차:.2f}m")
그림.tight_layout()
그림.savefig("false_loop.png", dpi=200)

# 3) 커널의 무게
r = np.linspace(0, 12, 300)
그림, 칸 = plt.subplots(figsize=(6.2, 4.0))
for 커널, 색, 이름 in [(None, "0.4", "커널 없음"), ("huber", "tab:orange", "Huber"), ("cauchy", "tab:blue", "Cauchy")]:
    칸.plot(r, [커널_무게(x, 커널, 3.0) for x in r], color=색, lw=2, label=이름)
칸.axvline(3.0, color="0.6", ls="--", lw=1)
칸.text(3.15, 0.9, "k = 3", color="0.4")
칸.set_xlabel(r"간선 오차 크기 $r = \sqrt{e^{T} \Omega e}$  (시그마 몇 개만큼 어긋났나)")
칸.set_ylabel("그 간선을 믿는 무게")
칸.grid(alpha=0.3)
칸.legend()
그림.tight_layout()
그림.savefig("kernel.png", dpi=200)
print("저장: twin.png, false_loop.png, kernel.png")
