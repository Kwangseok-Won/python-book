# SLAM 4일차 · 24교시 그림: 단안 시각 주행거리의 궤적. 크기를 모를 때와 맞췄을 때
import matplotlib.pyplot as plt
import numpy as np

import 그림도구
from 방장면 import 방_만들기
from 시각도구 import ate, 맞춰_놓기, 단안_주행거리, 카메라_위치
from 주행데이터 import 주행_기록
from 카메라장면 import 카메라

참_포즈들, 바퀴_증분들, _ = 주행_기록()
카 = 카메라()
사진들 = [카.사진(p) for p in 참_포즈들]
참 = 카메라_위치(참_포즈들)
가, _ = 단안_주행거리(사진들)
나, _ = 단안_주행거리(사진들, np.abs(바퀴_증분들[:, 0]))
가_회전만, _ = 맞춰_놓기(가, 참, 크기도=False)
가_크기, s = 맞춰_놓기(가, 참, 크기도=True)
나_회전만, _ = 맞춰_놓기(나, 참, 크기도=False)
모델, _ = 방_만들기()
그림, (왼, 오) = plt.subplots(1, 2, figsize=(14, 5.6))
왼.plot(참[:, 0], 참[:, 1], color="0.3", lw=4, alpha=0.3, label="참 경로")
왼.plot(가_회전만[:, 0], 가_회전만[:, 1], color="tab:red", lw=1.5, label=f"길이 1로 이음 (ATE {ate(가_회전만, 참):.2f}m)")
왼.set_aspect("equal")
왼.grid(alpha=0.3)
왼.legend(loc="lower right")
왼.set_title("단안: 걸음 길이를 모르면 크기가 3.8배")
그림도구.방_그리기(오, 모델)
오.plot(참[:, 0], 참[:, 1], color="0.3", lw=4, alpha=0.3, label="참 경로")
오.plot(가_크기[:, 0], 가_크기[:, 1], color="tab:red", lw=1.3, label=f"길이 1 + 크기 맞춤 ×{s:.3f} (ATE {ate(가_크기, 참):.3f}m)")
오.plot(나_회전만[:, 0], 나_회전만[:, 1], color="tab:blue", lw=1.3, label=f"바퀴 길이 (ATE {ate(나_회전만, 참):.3f}m)")
오.legend(loc="center", fontsize=9)
오.set_title("크기를 맞추거나 바퀴가 길이를 알려 주면")
그림.tight_layout()
그림.savefig("mono_vo.png", dpi=200)
print("저장: mono_vo.png")
