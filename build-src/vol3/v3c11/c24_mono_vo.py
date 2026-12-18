# SLAM 4일차 · 24교시 직접 실행: 섬 한 바퀴를 단안 카메라로. 길이를 모르면? ATE·RPE로 재 본다
import time

import numpy as np

from 시각도구 import ate, rpe, 맞춰_놓기, 단안_주행거리, 카메라_위치
from 주행데이터 import 주행_기록
from 카메라장면 import 카메라

참_포즈들, 바퀴_증분들, _ = 주행_기록()
시작 = time.perf_counter()
카 = 카메라()
사진들 = [카.사진(p) for p in 참_포즈들]
참_위치 = 카메라_위치(참_포즈들)
print(f"사진 {len(사진들)}장 렌더링 {time.perf_counter() - 시작:.1f}초")

print("\n1) 이웃 사진끼리 움직임을 구해 잇는다. 길이는 (가) 늘 1, (나) 바퀴가 잰 걸음 길이")
가, 짝수 = 단안_주행거리(사진들)
나, _ = 단안_주행거리(사진들, np.abs(바퀴_증분들[:, 0]))
print(f"  RANSAC을 통과한 짝: 가장 적은 {min(짝수)}개, 평균 {np.mean(짝수):.0f}개")

print("\n2) 참 경로에 맞춰 놓고 재기 (ATE: 경로 전체, RPE: 한 걸음씩)")
for 이름, 추정 in [("(가) 길이 1", 가), ("(나) 바퀴 길이", 나)]:
    for 크기도 in [False, True]:
        맞춘, s = 맞춰_놓기(추정, 참_위치, 크기도)
        print(f"  {이름:10s} {'회전·이동·크기' if 크기도 else '회전·이동만  '}: 크기 {s:.3f}배, "
              f"ATE {ate(맞춘, 참_위치):.3f}m, RPE {rpe(맞춘, 참_위치):.3f}m")
