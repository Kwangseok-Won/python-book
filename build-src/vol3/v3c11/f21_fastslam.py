# SLAM 4일차 · 21교시 그림: FastSLAM 입자 수에 따른 오차, 그리고 입자 200개의 조상 수
import matplotlib.pyplot as plt
import numpy as np

import 그림도구  # noqa: F401
from 랜드마크슬램 import FastSLAM, 관측_만들기
from 주행데이터 import 주행_기록

참_포즈들, 바퀴_증분들, _ = 주행_기록()
관측들, 랜드마크 = 관측_만들기(참_포즈들, np.random.default_rng(1))


def 돌리기(입자_수, 씨앗):
    f = FastSLAM(참_포즈들[0], len(랜드마크), 입자_수, np.random.default_rng(씨앗))
    조상 = []
    for k in range(85):
        if k > 0:
            f.예측(바퀴_증분들[k - 1])
        for j, r, b in 관측들[k]:
            f.고치기(j, r, b)
        f.다시_뽑기()
        조상.append(len(set(f.조상)))
    return f, 조상


그림, (왼, 오) = plt.subplots(1, 2, figsize=(13, 4.4))
수들 = [5, 10, 20, 50, 100, 200]
끝점 = []
for n in 수들:
    값 = []
    for s in range(3):
        f, _ = 돌리기(n, s)
        값.append(np.linalg.norm(f.포즈[f.가장_좋은(), :2] - 참_포즈들[-1, :2]))
    끝점.append(값)
끝점 = np.array(끝점)
왼.errorbar(수들, 끝점.mean(axis=1), yerr=[끝점.mean(axis=1) - 끝점.min(axis=1), 끝점.max(axis=1) - 끝점.mean(axis=1)],
           fmt="o-", color="tab:blue", capsize=4, label="FastSLAM (씨앗 셋: 평균, 가장 작은~큰)")
왼.axhline(0.025, color="tab:green", ls="--", label="EKF-SLAM 0.025m")
왼.axhline(1.112, color="tab:orange", ls="--", label="바퀴만 1.112m")
왼.set_xscale("log")
왼.set_xlabel("입자 수")
왼.set_ylabel("84번 걸음 위치 오차 (m)")
왼.grid(alpha=0.3, which="both")
왼.legend(fontsize=9)
_, 조상 = 돌리기(200, 0)
오.plot(조상, color="tab:purple")
오.set_yscale("log")
오.set_xlabel("걸음")
오.set_ylabel("0번 걸음의 서로 다른 조상 수")
오.set_title("입자 200개: 다시 뽑을수록 과거가 하나로 모인다")
오.grid(alpha=0.3, which="both")
그림.tight_layout()
그림.savefig("fastslam.png", dpi=200)
print("저장: fastslam.png")
