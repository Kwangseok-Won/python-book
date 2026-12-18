# SLAM 4일차 · 21교시 직접 실행: 입자마다 작은 지도를 들고 다니는 FastSLAM. 입자 수와 고갈, 그리고 세 방식 비교
import time

import numpy as np

from 랜드마크슬램 import EKF슬램, FastSLAM, 관측_만들기
from 주행데이터 import 주행_기록
from 포즈도구 import 포즈_쌓기

참_포즈들, 바퀴_증분들, _ = 주행_기록()
관측들, 랜드마크 = 관측_만들기(참_포즈들, np.random.default_rng(1))      # c19와 같은 관측


def fastslam(입자_수: int, 씨앗: int = 0):
    f = FastSLAM(참_포즈들[0], len(랜드마크), 입자_수, np.random.default_rng(씨앗))
    조상_수, 뽑은_수 = [], 0
    for k in range(len(참_포즈들)):
        if k > 0:
            f.예측(바퀴_증분들[k - 1])
        for j, 거리, 방위 in 관측들[k]:
            f.고치기(j, 거리, 방위)
        뽑은_수 += f.다시_뽑기()
        조상_수.append(len(set(f.조상)))
    return f, 조상_수, 뽑은_수


print("1) 입자 수를 바꾸면 (가장 무거운 입자의 끝점과 랜드마크 오차, 씨앗 0~2 평균)")
for 입자_수 in [10, 50, 200]:
    끝점, 랜드, 시작 = [], [], time.perf_counter()
    for 씨앗 in range(3):
        f, _, _ = fastslam(입자_수, 씨앗)
        i = f.가장_좋은()
        끝점.append(np.linalg.norm(f.포즈[i, :2] - 참_포즈들[-1, :2]))
        랜드.append(np.linalg.norm(f.평균[i] - 랜드마크, axis=1).mean())
    print(f"  입자 {입자_수:3d}개: 끝점 {np.mean(끝점):.3f}m, 랜드마크 평균 {np.mean(랜드):.3f}m, "
          f"한 번에 {(time.perf_counter() - 시작) / 3:.2f}초")

print("\n2) 입자 200개: 0번 걸음의 서로 다른 조상이 몇 개 남았나 (다시 뽑을 때마다 줄어든다)")
_, 조상_수, 뽑은_수 = fastslam(200)
print(f"  다시 뽑은 횟수 {뽑은_수}번. 걸음 0, 10, 20, … 84의 조상 수:", [조상_수[k] for k in range(0, 85, 10)] + [조상_수[84]])

print("\n3) 같은 관측으로 세 방식의 끝점과 평균 (평균은 '그 걸음에 필터가 낸 값'의 평균)")
ekf = EKF슬램(참_포즈들[0], len(랜드마크))
경로 = []
for k in range(len(참_포즈들)):
    if k > 0:
        ekf.예측(바퀴_증분들[k - 1])
    for j, 거리, 방위 in 관측들[k]:
        ekf.고치기(j, 거리, 방위)
    경로.append(ekf.mu[:3].copy())
for 이름, 포즈들 in [("바퀴만", 포즈_쌓기(참_포즈들[0], 바퀴_증분들)), ("EKF-SLAM", np.array(경로))]:
    오차 = np.linalg.norm(포즈들[:, :2] - 참_포즈들[:, :2], axis=1)
    print(f"  {이름:12s}: 끝점 {오차[-1]:.3f}m, 평균 {오차.mean():.3f}m")
f, _, _ = fastslam(200)
print(f"  {'FastSLAM 200':12s}: 끝점 {np.linalg.norm(f.포즈[f.가장_좋은(), :2] - 참_포즈들[-1, :2]):.3f}m")
print("  (17교시 포즈 그래프는 라이다 루프 하나로 끝점 0.008m, 평균 0.098m: 지난 포즈까지 다시 고친다)")
