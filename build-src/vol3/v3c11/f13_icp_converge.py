# SLAM 3일차 · 13교시 그림: 스캔의 법선, 그리고 점-대-점과 점-대-선이 다가가는 속도
import matplotlib.pyplot as plt
import numpy as np

import 그림도구  # noqa: F401  (한글 글꼴 설정)
from 정합심화 import icp_비교, 법선_구하기
from 주행데이터 import 주행_기록
from 포즈도구 import 상대_포즈, 행렬_포즈

참_포즈들, _, 스캔들 = 주행_기록()
기준 = 스캔들[0]
법선 = 법선_구하기(기준)

# 1) 법선: 0번 스캔 전체. 방향은 로봇 쪽을 보게 뒤집어 그린다(법선의 앞뒤는 정해져 있지 않다)
법선 = np.where((np.einsum("ij,ij->i", 법선, 기준) > 0)[:, None], -법선, 법선)
그림, 칸 = plt.subplots(figsize=(7.0, 5.0))
칸.scatter(기준[:, 0], 기준[:, 1], s=8, color="0.35", zorder=3, label="0번 스캔 점")
칸.quiver(기준[:, 0], 기준[:, 1], 법선[:, 0] * 0.35, 법선[:, 1] * 0.35, angles="xy", scale_units="xy",
         scale=1, color="tab:blue", width=0.004, label="법선 (이웃 5점에 맞춘 선의 수직)")
칸.arrow(0, 0, 0.5, 0, width=0.05, color="tab:green")
칸.set_aspect("equal")
칸.grid(alpha=0.3)
칸.set_xlabel("x (m, 로봇 기준)")
칸.set_ylabel("y (m)")
칸.legend(loc="upper right", fontsize=9)
그림.tight_layout()
그림.savefig("icp_normals.png", dpi=200)

# 2) 0.25m 떨어진 1번 스캔을 '안 움직였다'에서 출발해 맞출 때의 위치 오차
정답 = 상대_포즈(참_포즈들[0], 참_포즈들[1])
그림, 칸 = plt.subplots(figsize=(6.4, 4.4))
for 방식, 색, 이름 in [("점점", "tab:orange", "점-대-점"), ("점선", "tab:blue", "점-대-선")]:
    _, T들 = icp_비교(스캔들[1], 기준, 방식)
    오차 = [np.hypot(*(행렬_포즈(T) - 정답)[:2]) * 1000 for T in T들]
    칸.plot(range(len(오차)), 오차, "o-", color=색, label=f"{이름} ({len(오차) - 1}번에 멈춤, {오차[-1]:.1f}mm)")
칸.set_yscale("log")
칸.set_xlabel("반복 횟수")
칸.set_ylabel("위치 오차 (mm, 로그 눈금)")
칸.grid(alpha=0.3, which="both")
칸.legend()
칸.set_title("0.25m 떨어진 두 스캔 맞추기")
그림.tight_layout()
그림.savefig("icp_converge.png", dpi=200)
print("저장: icp_normals.png, icp_converge.png")
