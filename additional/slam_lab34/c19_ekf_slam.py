# SLAM 4일차 · 19교시 직접 실행: 로봇과 랜드마크 7개를 한 상태에 넣은 EKF-SLAM. 루프에서 무엇이 함께 좋아질까?
import numpy as np

from 랜드마크슬램 import EKF슬램, 관측_만들기
from 주행데이터 import 주행_기록
from 포즈도구 import 포즈_쌓기

print("1) 랜드마크 n개면 상태는 3 + 2n개, 공분산은 (3 + 2n)²칸 (8바이트씩)")
for n in [7, 100, 1000, 10000]:
    print(f"  n = {n:5d}: 상태 {3 + 2 * n:6d}개, 공분산 {(3 + 2 * n) ** 2:>12,}칸 = {(3 + 2 * n) ** 2 * 8 / 1e6:9.1f}MB")

참_포즈들, 바퀴_증분들, _ = 주행_기록()
관측들, 랜드마크 = 관측_만들기(참_포즈들, np.random.default_rng(1))
print(f"\n2) 기둥 4개 + 상자 3개, 3m 안에서만 보인다. 걸음마다 보인 수: {''.join(str(len(o)) for o in 관측들)}")
ekf = EKF슬램(참_포즈들[0], len(랜드마크))
경로, 로봇_시그마, 랜드4_시그마 = [], [], []
for k in range(len(참_포즈들)):
    if k > 0:
        ekf.예측(바퀴_증분들[k - 1])
    for j, 거리, 방위 in 관측들[k]:
        ekf.고치기(j, 거리, 방위)
    경로.append(ekf.mu[:3].copy())
    로봇_시그마.append(np.sqrt(ekf.S[0, 0] + ekf.S[1, 1]))
    랜드4_시그마.append(np.sqrt(np.trace(ekf.랜드마크_공분산(4))) if ekf.본적[4] else np.nan)
경로 = np.array(경로)
for 이름, 포즈들 in [("바퀴만", 포즈_쌓기(참_포즈들[0], 바퀴_증분들)), ("EKF-SLAM", 경로)]:
    오차 = np.linalg.norm(포즈들[:, :2] - 참_포즈들[:, :2], axis=1)
    print(f"  {이름:8s}: 끝점 {오차[-1]:.3f}m, 평균 {오차.mean():.3f}m, 가장 큰 {오차.max():.3f}m")
print("  랜드마크 위치 오차(m):", np.round(np.linalg.norm(ekf.mu[3:].reshape(-1, 2) - 랜드마크, axis=1), 3))

print("\n3) 0번 기둥을 다시 본 순간(루프)")
다시 = next(k for k in range(20, len(관측들)) if any(j == 0 for j, _, _ in 관측들[k]))
print(f"  {다시}번 걸음에 다시 봄. 그때 보인 랜드마크: {[j for j, _, _ in 관측들[다시]]}")
print(f"  로봇 위치 σ: {다시 - 1}번 {로봇_시그마[다시 - 1]:.3f}m → {다시}번 {로봇_시그마[다시]:.3f}m")
print(f"  4번 상자(이때 안 보임) σ: {랜드4_시그마[다시 - 1]:.3f}m → {랜드4_시그마[다시]:.3f}m")

print("\n4) 번호를 모를 때: 마할라노비스 거리가 가장 작은 랜드마크로 짝지으면 (본 적 있는 것만)")
ekf = EKF슬램(참_포즈들[0], len(랜드마크))
맞음 = 전체 = 0
for k in range(len(참_포즈들)):
    if k > 0:
        ekf.예측(바퀴_증분들[k - 1])
    for j, 거리, 방위 in 관측들[k]:
        if ekf.본적[j]:
            추측, _ = ekf.마할라노비스(거리, 방위)
            전체 += 1
            맞음 += 추측 == j
        ekf.고치기(j, 거리, 방위)
print(f"  {전체}번 중 {맞음}번 맞힘")
