# SLAM 4일차 · 22교시 그림: 카메라 사진과 투영한 점, ORB 짝과 RANSAC, 두 배로 키운 방
import cv2
import matplotlib.pyplot as plt
import numpy as np

import 그림도구  # noqa: F401
from 시각도구 import 두장_움직임, 짝짓기, 특징점
from 주행데이터 import 주행_기록
from 카메라장면 import 카메라, 투영

참_포즈들, _, _ = 주행_기록()
카 = 카메라()
사진0, 사진1 = 카.사진(참_포즈들[0]), 카.사진(참_포즈들[1])

# 1) 투영: 기둥 꼭대기·바닥, 섬 모서리
점들 = np.array([[5.0, 0.6, 1.0], [5.0, 0.6, 0.0], [7.0, 3.0, 1.0], [7.0, 3.0, 0.0]])
uv = 투영(점들, 참_포즈들[0])
그림, 칸 = plt.subplots(figsize=(8, 6))
칸.imshow(사진0)
칸.scatter(uv[:, 0], uv[:, 1], s=160, facecolors="none", edgecolors="tab:red", linewidths=2.5)
for (u, v), p in zip(uv, 점들):
    칸.text(u + 14, v + 5, f"({p[0]:g}, {p[1]:g}, {p[2]:g})", color="tab:red", fontsize=12,
            bbox={"facecolor": "white", "alpha": 0.8, "lw": 0, "pad": 1})
칸.set_xlabel("u (픽셀)")
칸.set_ylabel("v (픽셀)")
그림.tight_layout()
그림.savefig("cam_proj.png", dpi=200)

# 2) ORB 짝: RANSAC 통과(초록)와 탈락(빨강)
가, 나 = 특징점(사진0), 특징점(사진1)
p1, p2, 짝 = 짝짓기(가, 나)
_, _, 안 = 두장_움직임(p1, p2)
그림, 칸 = plt.subplots(figsize=(13, 5))
칸.imshow(np.hstack([사진0, 사진1]))
생성기 = np.random.default_rng(0)
for i in 생성기.choice(len(p1), size=120, replace=False):
    (u1, v1), (u2, v2) = p1[i], p2[i]
    칸.plot([u1, u2 + 640], [v1, v2], color="tab:green" if 안[i] else "tab:red", lw=0.8, alpha=0.8)
칸.set_title(f"0번과 1번 사진 (0.25m): 짝 {len(짝)}개 중 RANSAC 통과 {안.sum()}개 (초록) · 탈락 {len(짝) - 안.sum()}개 (빨강) · 120개만 그림")
칸.axis("off")
그림.tight_layout()
그림.savefig("orb_match.png", dpi=200)

# 3) 두 배로 키운 방
큰 = 카메라(배율=2.0).사진(참_포즈들[0])
그림, 칸들 = plt.subplots(1, 3, figsize=(15, 4))
for 칸, 그림판, 제목 in zip(칸들, [사진0, 큰, np.abs(사진0.astype(int) - 큰.astype(int)).astype(np.uint8) * 10],
                     ["1배 방, (2.75, 1.5)", "2배 방, (5.5, 3.0)", "차이 ×10 (거의 검다)"]):
    칸.imshow(그림판)
    칸.set_title(제목)
    칸.axis("off")
그림.tight_layout()
그림.savefig("scale.png", dpi=200)
print("저장: cam_proj.png, orb_match.png, scale.png")
