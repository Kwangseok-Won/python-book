# SLAM 3일차 · 14교시 그림: 초기 회전 오차에 따른 성공 수, 그리고 복도에서 평평해지는 오차
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import KDTree

import 그림도구
from 방장면 import 라이다_스캔, 방_만들기, 스캔_점들
from 장면심화 import 복도_만들기
from 정합심화 import icp_비교
from 주행데이터 import 주행_기록
from 포즈도구 import 각도_정리, 상대_포즈, 점_옮기기, 포즈_행렬, 행렬_포즈

참_포즈들, _, 스캔들 = 주행_기록()
번호들 = range(0, 84, 4)

# 1) 초기 회전 오차에 따른 성공 수
각도들 = np.arange(0, 65, 5)
그림, 칸 = plt.subplots(figsize=(6.4, 4.2))
for 방식, 색, 이름 in [("점점", "tab:orange", "점-대-점"), ("점선", "tab:blue", "점-대-선")]:
    성공 = []
    for 도 in 각도들:
        맞음 = 0
        for k in 번호들:
            정답 = 상대_포즈(참_포즈들[k], 참_포즈들[k + 1])
            T, _ = icp_비교(스캔들[k + 1], 스캔들[k], 방식, 포즈_행렬(정답 + [0, 0, np.deg2rad(도)]))
            차 = 행렬_포즈(T) - 정답
            맞음 += np.hypot(*차[:2]) < 0.05 and abs(각도_정리(차[2])) < np.deg2rad(2)
        성공.append(맞음)
    칸.plot(각도들, 성공, "o-", color=색, label=이름)
칸.set_xlabel("초기 회전 오차 (도)")
칸.set_ylabel("21쌍 중 맞춘 수")
칸.set_ylim(0, 22)
칸.grid(alpha=0.3)
칸.legend()
그림.tight_layout()
그림.savefig("icp_init.png", dpi=200)

# 2) 복도: 두 번째 스캔을 x로 밀며 잰 평균 짝 거리
생성기 = np.random.default_rng(0)
밀기들 = np.linspace(-1.0, 1.0, 81)
그림, (왼, 오) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
장면들 = [("맨 복도", 복도_만들기(False), [20.0, 1.0, 0.0], "tab:red"),
        ("사물함 있는 복도", 복도_만들기(True), [20.0, 1.0, 0.0], "tab:purple"),
        ("1일차 방", 방_만들기(), [4.0, 1.5, 0.0], "tab:green")]
for 이름, (모델, 데이터), 포즈, 색 in 장면들:
    가 = 스캔_점들(라이다_스캔(모델, 데이터, 포즈, 생성기, 0.02))
    나 = 스캔_점들(라이다_스캔(모델, 데이터, np.add(포즈, [0.5, 0, 0]), 생성기, 0.02))
    트리 = KDTree(가)
    비용 = [np.minimum(트리.query(나 + [0.5 + s, 0])[0], 0.5).mean() for s in 밀기들 - 0.5]
    오.plot(밀기들, 비용, color=색, label=이름)
    if 이름 == "사물함 있는 복도":
        그림도구.방_그리기(왼, 모델)
        점 = 점_옮기기(포즈_행렬(포즈), 가)
        왼.scatter(점[:, 0], 점[:, 1], s=4, color="tab:red")
        왼.arrow(포즈[0], 포즈[1], 0.6, 0, width=0.06, color="tab:green")
        왼.set_xlim(10, 30)
        왼.set_ylim(-1.5, 3.5)
        왼.set_title("길이 40m 복도 (라이다 8m, 사물함 세 개)")
오.axvline(0.5, color="0.4", ls="--", lw=1)
오.text(0.52, 0.02, "정답 0.5m", color="0.3")
오.set_xlabel("두 번째 스캔을 x로 민 거리 (m)")
오.set_ylabel("평균 짝 거리 (m)")
오.set_ylim(0, None)
오.grid(alpha=0.3)
오.legend()
오.set_title("밀어도 오차가 그대로인 방향")
그림.tight_layout()
그림.savefig("corridor.png", dpi=200)
print("저장: icp_init.png, corridor.png")
