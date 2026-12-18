# SLAM 3일차 · 17교시 그림: 루프 하나로 펴진 경로, 그리고 H 행렬의 희소 구조
import matplotlib.pyplot as plt
import numpy as np

import 그림도구
from 루프심화 import 가우스뉴턴_펴기
from 방장면 import 방_만들기
from 정합심화 import 상관_정합_두단계
from 주행데이터 import 주행_기록
from 포즈도구 import 상대_포즈, 포즈_쌓기

참_포즈들, 바퀴_증분들, 스캔들 = 주행_기록()
바퀴_포즈들 = 포즈_쌓기(참_포즈들[0], 바퀴_증분들)
루프 = 상관_정합_두단계(스캔들[84], 스캔들[0], 상대_포즈(바퀴_포즈들[0], 바퀴_포즈들[84]), 1.5, np.deg2rad(30))
간선들 = [(k, k + 1, 바퀴_증분들[k]) for k in range(84)] + [(0, 84, 루프)]
펴진, _, H, _ = 가우스뉴턴_펴기(바퀴_포즈들, 간선들)

모델, _ = 방_만들기()
그림, 칸 = plt.subplots(figsize=(7.2, 6.0))
그림도구.방_그리기(칸, 모델)
칸.plot(참_포즈들[:, 0], 참_포즈들[:, 1], color="0.3", lw=4, alpha=0.35, label="참 경로")
칸.plot(바퀴_포즈들[:, 0], 바퀴_포즈들[:, 1], "o-", ms=2.5, color="tab:orange", lw=1.2, label="바퀴만 (끝점 1.11m 틀림)")
칸.plot(펴진[:, 0], 펴진[:, 1], "o-", ms=2.5, color="tab:blue", lw=1.2, label="루프 하나 넣고 편 경로")
칸.plot([바퀴_포즈들[0, 0], 바퀴_포즈들[84, 0]], [바퀴_포즈들[0, 1], 바퀴_포즈들[84, 1]], "--",
       color="tab:red", lw=1.5, label="루프 간선: 84번은 0번 자리")
칸.legend(loc="upper left", fontsize=9)
칸.set_xlabel("x (m)")
칸.set_ylabel("y (m)")
그림.tight_layout()
그림.savefig("pg_before_after.png", dpi=200)

그림, 칸 = plt.subplots(figsize=(5.2, 5.0))
칸.spy(np.abs(H) > 1e-9, markersize=0.8, color="tab:blue")
칸.set_title(f"H 행렬 {H.shape[0]}×{H.shape[1]}: 0이 아닌 칸 {np.mean(np.abs(H) > 1e-9):.1%}", fontsize=11)
칸.annotate("루프 간선 (0번 ↔ 84번)", xy=(252, 2), xytext=(120, 60), fontsize=10, color="tab:red",
           arrowprops={"arrowstyle": "->", "color": "tab:red"})
그림.tight_layout()
그림.savefig("pg_sparse.png", dpi=200)
print("저장: pg_before_after.png, pg_sparse.png")
