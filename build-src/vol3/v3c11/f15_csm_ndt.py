# SLAM 3일차 · 15교시 그림: 상관 스캔 매칭의 각도별 점수와 점수표, NDT의 칸별 정규분포
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

import 그림도구
from 방장면 import 방_만들기
from 정합심화 import icp_비교, ndt_칸들, 상관_정합, 점수표_만들기
from 주행데이터 import 주행_기록
from 포즈도구 import 상대_포즈, 점_옮기기, 포즈_행렬, 행렬_포즈

참_포즈들, _, 스캔들 = 주행_기록()
k = 40
정답 = 상대_포즈(참_포즈들[k], 참_포즈들[k + 1])
초기 = 정답 + [0, 0, np.deg2rad(45)]
점수표 = 점수표_만들기(스캔들[k], 0.05, 0.1)
최고, 각도들, 각별_점수 = 상관_정합(스캔들[k + 1], 점수표, 초기, 1.0, np.deg2rad(60), np.deg2rad(1))
icp_포즈 = 행렬_포즈(icp_비교(스캔들[k + 1], 스캔들[k], "점선", 포즈_행렬(초기))[0])
print("정답", np.round(정답, 3), "CSM", np.round(최고, 3), "ICP", np.round(icp_포즈, 3))

그림, (왼, 오) = plt.subplots(1, 2, figsize=(12, 4.6))
표, 원점, 칸 = 점수표
범위 = [원점[0], 원점[0] + 표.shape[0] * 칸, 원점[1], 원점[1] + 표.shape[1] * 칸]
왼.imshow(표.T, origin="lower", extent=범위, cmap="Greys")
점 = 점_옮기기(포즈_행렬(최고), 스캔들[k + 1])
왼.scatter(점[:, 0], 점[:, 1], s=5, color="tab:red", label="새 스캔 (가장 높은 점수 자리)")
왼.set_aspect("equal")
왼.set_title("점수표: 기준 스캔 가까울수록 진하다")
왼.legend(loc="lower left", fontsize=9)
왼.set_xlabel("x (m)")
왼.set_ylabel("y (m)")
오.plot(np.rad2deg(각도들 - 정답[2]), 각별_점수, color="tab:blue")
오.axvline(0, color="0.4", ls="--", lw=1)
오.axvline(np.rad2deg(icp_포즈[2] - 정답[2]), color="tab:orange", lw=1.5)
오.text(1, 각별_점수.max() * 0.97, "정답", color="0.3")
오.text(np.rad2deg(icp_포즈[2] - 정답[2]) + 1, 각별_점수.max() * 0.6, "ICP가 멈춘 곳", color="tab:orange")
오.set_xlabel("정답에서 벗어난 각도 (도)  · 출발은 +45도")
오.set_ylabel("그 각도에서 가장 좋은 x·y의 점수 (점 하나당)")
오.grid(alpha=0.3)
오.set_title("±60도를 1도씩 모두 점수 매기기")
그림.tight_layout()
그림.savefig("csm_score.png", dpi=200)

# NDT: 0번 스캔을 방 기준으로 놓고 1m 칸마다 정규분포 타원(2σ)
모델, _ = 방_만들기()
기준 = 점_옮기기(포즈_행렬(참_포즈들[0]), 스캔들[0])
그림, 칸 = plt.subplots(figsize=(7.2, 6.0))
그림도구.방_그리기(칸, 모델, 색="0.88")
for x in range(-1, 12):
    칸.axvline(x, color="0.8", lw=0.6)
for y in range(-1, 10):
    칸.axhline(y, color="0.8", lw=0.6)
칸.scatter(기준[:, 0], 기준[:, 1], s=5, color="0.25")
for 평균, 역 in ndt_칸들(기준, 1.0).values():
    값, 벡터 = np.linalg.eigh(np.linalg.inv(역))
    각 = np.degrees(np.arctan2(벡터[1, 1], 벡터[0, 1]))
    칸.add_patch(patches.Ellipse(평균, 4 * np.sqrt(값[1]), 4 * np.sqrt(값[0]), angle=각,
                                 fill=False, color="tab:blue", lw=1.4))
칸.set_title("1m 칸마다 점들의 평균과 공분산 (타원은 2σ)")
칸.set_xlabel("x (m)")
칸.set_ylabel("y (m)")
그림.tight_layout()
그림.savefig("ndt_cells.png", dpi=200)
print("저장: csm_score.png, ndt_cells.png")
