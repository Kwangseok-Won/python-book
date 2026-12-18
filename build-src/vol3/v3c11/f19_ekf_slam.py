# SLAM 4일차 · 19교시 그림: EKF-SLAM의 경로와 랜드마크 타원, 로봇 위치 σ, 마지막 공분산의 상관
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

import 그림도구
from 랜드마크슬램 import EKF슬램, 관측_만들기
from 방장면 import 방_만들기
from 주행데이터 import 주행_기록
from 포즈도구 import 포즈_쌓기

참_포즈들, 바퀴_증분들, _ = 주행_기록()
관측들, 랜드마크 = 관측_만들기(참_포즈들, np.random.default_rng(1))
ekf = EKF슬램(참_포즈들[0], len(랜드마크))
경로, 시그마, 중간 = [], [], None
for k in range(len(참_포즈들)):
    if k > 0:
        ekf.예측(바퀴_증분들[k - 1])
    for j, 거리, 방위 in 관측들[k]:
        ekf.고치기(j, 거리, 방위)
    경로.append(ekf.mu[:3].copy())
    시그마.append(np.sqrt(ekf.S[0, 0] + ekf.S[1, 1]))
    if k == 73:
        중간 = (ekf.mu.copy(), ekf.S.copy(), ekf.본적.copy())
경로 = np.array(경로)
바퀴 = 포즈_쌓기(참_포즈들[0], 바퀴_증분들)


def 타원(칸, 평균, C, 색, **kw):
    값, 벡터 = np.linalg.eigh(C)
    각 = np.degrees(np.arctan2(벡터[1, 1], 벡터[0, 1]))
    칸.add_patch(patches.Ellipse(평균, 4 * np.sqrt(값[1]), 4 * np.sqrt(값[0]), angle=각, fill=False, color=색, **kw))


모델, _ = 방_만들기()
그림, 칸들 = plt.subplots(1, 2, figsize=(13, 5.6))
for 칸, (mu, S, 본적), 제목 in [(칸들[0], 중간, "73번 걸음 (0번 기둥을 다시 보기 직전)"),
                          (칸들[1], (ekf.mu, ekf.S, ekf.본적), "84번 걸음 (한 바퀴 끝)")]:
    그림도구.방_그리기(칸, 모델)
    끝 = 74 if 칸 is 칸들[0] else 85
    칸.plot(참_포즈들[:끝, 0], 참_포즈들[:끝, 1], color="0.3", lw=4, alpha=0.3)
    칸.plot(바퀴[:끝, 0], 바퀴[:끝, 1], color="tab:orange", lw=1.2, label="바퀴만")
    칸.plot(경로[:끝, 0], 경로[:끝, 1], color="tab:blue", lw=1.2, label="EKF-SLAM이 그때 낸 위치")
    for j in np.flatnonzero(본적):
        k = slice(3 + 2 * j, 5 + 2 * j)
        타원(칸, mu[k], S[k, k], "tab:red", lw=1.6)
        칸.plot(*mu[k], "+", color="tab:red", ms=10)
    타원(칸, mu[:2], S[:2, :2], "tab:blue", lw=2)
    칸.set_title(제목 + ": 빨간 타원은 랜드마크 2σ")
    칸.legend(loc="center", fontsize=9)
그림.tight_layout()
그림.savefig("ekf_map.png", dpi=200)

그림, (왼, 오) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
왼.plot(시그마, color="tab:blue")
보인수 = [len(o) for o in 관측들]
왼.bar(range(85), np.array(보인수) * 0.02, color="0.8", width=1.0, label="보인 랜드마크 수 (×0.02)")
왼.axvline(74, color="tab:red", ls="--", lw=1)
왼.text(75, max(시그마) * 0.9, "74번: 0번 기둥을\n다시 봄", color="tab:red")
왼.set_xlabel("걸음")
왼.set_ylabel("로봇 위치 σ (m)")
왼.grid(alpha=0.3)
왼.legend(loc="upper left")
d = np.sqrt(np.diag(ekf.S))
상관 = ekf.S / np.outer(d, d)
그림자 = 오.imshow(np.abs(상관), cmap="Blues", vmin=0, vmax=1)
이름 = ["x", "y", "θ"] + [f"{j}{a}" for j in range(len(랜드마크)) for a in "xy"]
오.set_xticks(range(len(이름)), 이름, fontsize=8)
오.set_yticks(range(len(이름)), 이름, fontsize=8)
오.set_title("84번 걸음 공분산의 |상관|")
그림.colorbar(그림자, ax=오, fraction=0.046)
그림.tight_layout()
그림.savefig("ekf_sigma.png", dpi=200)
print("저장: ekf_map.png, ekf_sigma.png")
