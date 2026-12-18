# SLAM 4일차 · 20교시 그림: KLD로 줄어드는 입자 수, 그리고 납치 뒤 길 잃음 감지가 올리는 새 입자 비율
import matplotlib.pyplot as plt
import numpy as np

import 그림도구  # noqa: F401
from 격자도구 import 지도_만들기
from 입자도구 import 다시_뽑기, 벽까지_거리표, 입자_뿌리기, 입자_움직이기
from 입자심화 import kld_입자_수, 길잃음_감지, 새_입자_섞기, 입자_점수
from 주행데이터 import 주행_기록

참_포즈들, 바퀴_증분들, 스캔들 = 주행_기록()
확률 = 지도_만들기(참_포즈들, 스캔들).확률()
거리표 = 벽까지_거리표(확률)

그림, (왼, 오) = plt.subplots(1, 2, figsize=(13, 4.6))
for 씨앗, 색 in zip(range(3), ["tab:blue", "tab:green", "tab:purple"]):
    생성기 = np.random.default_rng(씨앗)
    입자들 = 입자_뿌리기(5000, 확률, 생성기)
    수들, 오차들 = [], []
    for k in range(85):
        if k > 0:
            입자들 = 입자_움직이기(입자들, 바퀴_증분들[k - 1], 생성기)
        가중치, _ = 입자_점수(입자들, 스캔들[k][::12], 거리표)
        오차들.append(np.linalg.norm(np.average(입자들[:, :2], weights=가중치, axis=0) - 참_포즈들[k, :2]))
        입자들 = 다시_뽑기(입자들, 가중치, 생성기)
        수들.append(len(입자들))
        n, _ = kld_입자_수(입자들)
        입자들 = 입자들[생성기.integers(len(입자들), size=n)]
    왼.plot(수들, color=색, label=f"씨앗 {씨앗}")
왼.axhline(5000, color="0.5", ls="--", lw=1)
왼.text(40, 3500, "고정이면 늘 5000개", color="0.4")
왼.set_yscale("log")
왼.set_xlabel("걸음")
왼.set_ylabel("입자 수 (로그 눈금)")
왼.set_title("위치를 모른 채 출발: KLD가 입자 수를 줄인다")
왼.grid(alpha=0.3, which="both")
왼.legend()

순서 = list(range(0, 30)) + list(range(60, 85))
for 방식, 색, 이름 in [(0.05, "tab:orange", "늘 5%"), ("감지", "tab:blue", "길 잃음 감지")]:
    생성기 = np.random.default_rng(0)
    입자들 = 참_포즈들[0] + 생성기.normal(0, [0.1, 0.1, 0.05], size=(2000, 3))
    감지 = 길잃음_감지()
    비율들, 오차들 = [], []
    for 걸음, k in enumerate(순서):
        if 걸음 > 0:
            입자들 = 입자_움직이기(입자들, 바퀴_증분들[0] if 걸음 == 30 else 바퀴_증분들[k - 1], 생성기)
        가중치, 점수_평균 = 입자_점수(입자들, 스캔들[k][::12], 거리표)
        오차들.append(np.linalg.norm(np.average(입자들[:, :2], weights=가중치, axis=0) - 참_포즈들[k, :2]))
        입자들 = 다시_뽑기(입자들, 가중치, 생성기)
        비율 = 감지.새_입자_비율(점수_평균) if 방식 == "감지" else 방식
        비율들.append(비율)
        입자들 = 새_입자_섞기(입자들, 비율, 확률, 생성기)
    오.plot(오차들, color=색, lw=2, label=f"{이름}: 위치 오차 (m)")
    오.plot(np.array(비율들) * 10, color=색, ls=":", lw=1.5, label=f"{이름}: 새 입자 비율 ×10")
오.axvline(30, color="tab:red", ls="--", lw=1)
오.text(31, 4.5, "30번: 납치", color="tab:red")
오.set_xlabel("걸음 (0~29번, 그다음 60~84번 자리)")
오.set_title("납치 뒤 (씨앗 0)")
오.grid(alpha=0.3)
오.legend(fontsize=9)
그림.tight_layout()
그림.savefig("amcl.png", dpi=200)
print("저장: amcl.png")
