# SLAM 12교시 · 7교시 직접 실행: 짝이 몇 개만 틀려도 답이 무너질까? 두 스캔이 멀어지면 ICP는 몇 번 돌아야 할까?
import numpy as np

from 정합도구 import icp, 최적_변환
from 주행데이터 import 주행_기록
from 포즈도구 import 각도_정리, 상대_포즈, 점_옮기기, 포즈_행렬, 행렬_포즈

print("1) 점 50개 중 짝이 틀린 비율에 따라 (참 변환 x 0.4m, y -0.2m, 25도)")
생성기 = np.random.default_rng(0)
기준 = 생성기.uniform(-3, 3, size=(50, 2))                               # b07_best_fit.py와 같은 장면
원본 = 점_옮기기(np.linalg.inv(포즈_행렬([0.4, -0.2, np.deg2rad(25)])), 기준)
원본 = 원본 + 생성기.normal(0, 0.02, 원본.shape)
for 틀린_수 in [0, 5, 15, 50]:
    번호 = np.arange(50)
    번호[:틀린_수] = np.random.default_rng(1).permutation(번호[:틀린_수])   # 앞쪽 몇 개의 짝만 섞는다
    x, y, 각 = 행렬_포즈(최적_변환(원본, 기준[번호]))
    print(f"  틀린 짝 {틀린_수:2d}개: x {x:6.3f}m, y {y:6.3f}m, 각 {np.rad2deg(각):6.2f}도")

print("\n2) '안 움직였다'에서 출발해 0번 스캔에 맞출 때 (짝_한계 0.5m)")
참_포즈들, _, 스캔들 = 주행_기록()
for k in [1, 2, 3, 4]:
    정답 = 상대_포즈(참_포즈들[0], 참_포즈들[k])
    T, 기록 = icp(스캔들[k], 스캔들[0])
    차이 = 행렬_포즈(T) - 정답
    print(f"  {정답[0]:.2f}m 떨어짐: 반복 {len(기록):2d}번, 위치 오차 {np.hypot(*차이[:2]):.3f}m, "
          f"각 오차 {np.rad2deg(abs(각도_정리(차이[2]))):.2f}도, 마지막 평균 거리 {기록[-1]:.3f}m")
