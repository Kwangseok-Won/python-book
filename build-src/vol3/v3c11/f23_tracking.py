# SLAM 4일차 · 23교시 그림: 0번·2번 사진으로 만든 지도점을 방 위에서 내려다보기
import matplotlib.pyplot as plt
import numpy as np

import 그림도구
from 방장면 import 방_만들기
from 시각도구 import 두장_움직임, 삼각측량, 짝짓기, 특징점
from 주행데이터 import 주행_기록
from 카메라장면 import 카메라, 카메라_포즈

참_포즈들, _, _ = 주행_기록()
카 = 카메라()
가, 나 = 특징점(카.사진(참_포즈들[0])), 특징점(카.사진(참_포즈들[2]))
p1, p2, _ = 짝짓기(가, 나)
R, t, 안 = 두장_움직임(p1, p2)
R1, t1 = 카메라_포즈(참_포즈들[0])
R2, t2 = 카메라_포즈(참_포즈들[2])
t = t * np.linalg.norm(t2 - (R2 @ R1.T) @ t1)
X = 삼각측량(R, t, p1[안], p2[안])
X = X[(X[:, 2] > 0.2) & (X[:, 2] < 15)]
방_X = (X - t1) @ R1                       # 0번 카메라 기준 → 방 기준 (P = R1ᵀ(P_카 − t1))
모델, _ = 방_만들기()
그림, 칸 = plt.subplots(figsize=(8, 6.4))
그림도구.방_그리기(칸, 모델)
칸.scatter(방_X[:, 0], 방_X[:, 1], s=6, c=np.clip(방_X[:, 2], 0, 1), cmap="viridis", label="지도점 (색: 높이 0~1m)")
for i, 색 in [(0, "tab:red"), (2, "tab:orange")]:
    p = 참_포즈들[i]
    칸.arrow(p[0], p[1], 0.5 * np.cos(p[2]), 0.5 * np.sin(p[2]), width=0.06, color=색)
칸.set_title(f"0번·2번 사진에서 만든 지도점 {len(X)}개 (방 위에서)")
칸.legend(loc="upper right")
그림.tight_layout()
그림.savefig("map_points.png", dpi=200)
print("저장: map_points.png")
