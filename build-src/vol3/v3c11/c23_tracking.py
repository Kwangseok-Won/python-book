# SLAM 4일차 · 23교시 직접 실행: ORB-SLAM의 추적을 작게. 두 장으로 지도점 만들기 → 세 번째 사진을 PnP로 → 번들 조정
import time

import cv2
import numpy as np

from 시각도구 import K, 두장_움직임, 삼각측량, 작은_번들_조정, 짝짓기, 특징점
from 주행데이터 import 주행_기록
from 카메라장면 import 카메라, 카메라_포즈

참_포즈들, _, _ = 주행_기록()
카 = 카메라()
가, 나, 다 = 0, 2, 4
특징 = [특징점(카.사진(참_포즈들[i])) for i in (가, 나, 다)]


def 참_상대(i: int, j: int):
    R1, t1 = 카메라_포즈(참_포즈들[i])
    R2, t2 = 카메라_포즈(참_포즈들[j])
    R = R2 @ R1.T
    return R, t2 - R @ t1


def 위치_차이(R, t, R참, t참) -> float:
    return float(np.linalg.norm(-R.T @ t - (-R참.T @ t참)))


print(f"1) 지도 만들기: {가}번과 {나}번 사진 (0.5m)")
p1, p2, 짝 = 짝짓기(특징[0], 특징[1])
R, t, 안 = 두장_움직임(p1, p2)
R참, t참 = 참_상대(가, 나)
t = t * np.linalg.norm(t참)            # 단안은 길이를 모른다: 여기서는 참 길이를 준다(바퀴가 알려 준 셈)
X = 삼각측량(R, t, p1[안], p2[안])
쓸만 = (X[:, 2] > 0.2) & (X[:, 2] < 15)
print(f"  짝 {len(짝)}개 → RANSAC {안.sum()}개 → 앞에 있는 지도점 {쓸만.sum()}개")
print(f"  {나}번 카메라 위치 오차 {위치_차이(R, t, R참, t참):.3f}m")

print(f"\n2) 추적: {다}번 사진의 특징점을 지도점에 짝짓고 PnP")
나_번호 = np.array([m.trainIdx for m in 짝])[안][쓸만]
X, uv가, uv나 = X[쓸만], p1[안][쓸만], p2[안][쓸만]
나다 = {m.queryIdx: m.trainIdx for m in cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(특징[1][1], 특징[2][1])}
고른 = [i for i, k in enumerate(나_번호) if k in 나다]
uv다 = np.float32([특징[2][0][나다[나_번호[i]]].pt for i in 고른])
_, rv, tv, 통과 = cv2.solvePnPRansac(X[고른], uv다, K, None, reprojectionError=2.0)
R다, t다, 통과 = cv2.Rodrigues(rv)[0], tv.ravel(), 통과.ravel()
R참다, t참다 = 참_상대(가, 다)
print(f"  지도점과 짝 {len(고른)}개 → RANSAC {len(통과)}개, {다}번 카메라 위치 오차 {위치_차이(R다, t다, R참다, t참다):.3f}m")

print("\n3) 세 카메라와 셋 다에 보인 지도점 60개를 함께 고친다 (0번 카메라 고정)")
번호 = np.array(고른)[통과][:60]
관측 = [(np.arange(len(번호)), uv가[번호]), (np.arange(len(번호)), uv나[번호]), (np.arange(len(번호)), uv다[통과][:60])]
시작 = time.perf_counter()
Rs, ts, _, 처음, 나중 = 작은_번들_조정([np.eye(3), R, R다], [np.zeros(3), t, t다], X[번호], 관측)
print(f"  재투영 오차 RMS {처음:.2f}픽셀 → {나중:.2f}픽셀 ({time.perf_counter() - 시작:.1f}초)")
