# SLAM 3일차 · 16교시 그림: 같은 자리에서 방향만 다른 두 스캔의 Scan Context, 그리고 루프 찾기 비교
import matplotlib.pyplot as plt
import numpy as np

import 그림도구  # noqa: F401
from 루프심화 import 링_수, 문맥_거리, 문맥_루프_찾기, 섹터_수, 스캔_문맥
from 방장면 import 라이다_스캔, 방_만들기, 스캔_점들
from 장면심화 import 주행_만들기
from 포즈도구 import 포즈_쌓기

모델, 데이터 = 방_만들기()
생성기 = np.random.default_rng(0)
스캔_가 = 스캔_점들(라이다_스캔(모델, 데이터, [7.6, 6.0, 0.0], 생성기, 0.02))
스캔_나 = 스캔_점들(라이다_스캔(모델, 데이터, [7.6, 6.0, np.pi / 2], 생성기, 0.02))
거리, 밀기 = 문맥_거리(스캔_문맥(스캔_나), 스캔_문맥(스캔_가))

그림, 칸들 = plt.subplots(2, 2, figsize=(12, 7.2), gridspec_kw={"height_ratios": [1.5, 1]})
for 열, (스캔, 제목) in enumerate([(스캔_가, "0도를 보고 잰 스캔"), (스캔_나, "같은 자리에서 90도를 보고 잰 스캔")]):
    위 = 칸들[0, 열]
    for r in range(1, 링_수 + 1):
        위.add_patch(plt.Circle((0, 0), r, fill=False, color="0.85", lw=0.6))
    for s in range(0, 섹터_수, 5):
        a = 2 * np.pi * s / 섹터_수
        위.plot([0, 8 * np.cos(a)], [0, 8 * np.sin(a)], color="0.9", lw=0.6)
    위.scatter(스캔[:, 0], 스캔[:, 1], s=5, color="tab:red")
    위.arrow(0, 0, 0.8, 0, width=0.08, color="tab:green")
    위.set_aspect("equal")
    위.set_xlim(-8.2, 8.2)
    위.set_ylim(-6.5, 6.5)
    위.set_title(제목 + " (로봇 기준)")
    아래 = 칸들[1, 열]
    아래.imshow(스캔_문맥(스캔), origin="lower", aspect="auto", cmap="Greys",
              extent=[0, 360, 0, 8])
    아래.set_xlabel("부채꼴 방향 (도, 6도씩 60칸)")
    아래.set_ylabel("고리 (m)")
칸들[1, 1].set_title(f"왼쪽 그림을 옆으로 {밀기}칸 밀면 이 그림과 거리 {거리:.3f}")
칸들[1, 0].set_title("Scan Context: 칸에 점이 있으면 검게")
그림.tight_layout()
그림.savefig("sc_images.png", dpi=200)

# 루프 찾기 비교
참_포즈들, _, 스캔들 = 주행_만들기(바퀴_수=2)
문맥들 = [스캔_문맥(s) for s in 스캔들]
질문들 = range(86, len(스캔들))
찾은 = {지금: 문맥_루프_찾기(문맥들, 지금) for 지금 in 질문들}
거리_맞음, 끝점 = [], []
for 배수 in [1, 2, 3]:
    _, 바퀴_증분들, _ = 주행_만들기(바퀴_수=2, 치우침=0.004 * 배수)
    추정 = 포즈_쌓기(참_포즈들[0], 바퀴_증분들)
    맞음 = 0
    for 지금 in 질문들:
        거리들 = np.linalg.norm(추정[:지금 - 20, :2] - 추정[지금, :2], axis=1)
        예전 = int(거리들.argmin())
        맞음 += 거리들[예전] < 1.0 and np.linalg.norm(참_포즈들[예전, :2] - 참_포즈들[지금, :2]) < 1.0
    거리_맞음.append(맞음)
    끝점.append(np.linalg.norm(추정[-1, :2] - 참_포즈들[-1, :2]))
문턱들 = np.linspace(0.05, 0.5, 46)
정밀도, 재현율 = [], []
for 문턱 in 문턱들:
    제안 = [(지금, r) for 지금, r in 찾은.items() if r[1] < 문턱]
    맞음 = sum(np.linalg.norm(참_포즈들[r[0], :2] - 참_포즈들[지금, :2]) < 1.0 for 지금, r in 제안)
    정밀도.append(맞음 / max(len(제안), 1))
    재현율.append(맞음 / 84)
문맥_맞음 = sum(np.linalg.norm(참_포즈들[r[0], :2] - 참_포즈들[지금, :2]) < 1.0
            for 지금, r in 찾은.items() if r[1] < 0.4)

그림, (왼, 오) = plt.subplots(1, 2, figsize=(12, 4.4))
이름들 = [f"거리로\n끝점 {e:.1f}m" for e in 끝점] + ["Scan Context\n(문턱 0.4)"]
왼.bar(이름들, 거리_맞음 + [문맥_맞음], color=["tab:orange"] * 3 + ["tab:blue"])
for x, v in enumerate(거리_맞음 + [문맥_맞음]):
    왼.text(x, v + 1, str(v), ha="center")
왼.set_ylabel("둘째 바퀴 84곳 중 맞게 찾은 수")
왼.set_ylim(0, 90)
왼.set_title("쌓인 틀림이 커지면 (치우침 1·2·3배)")
오.plot(문턱들, 정밀도, color="tab:blue", label="정밀도 (제안 중 맞은 비율)")
오.plot(문턱들, 재현율, color="tab:green", label="재현율 (84곳 중 찾은 비율)")
오.set_xlabel("Scan Context 문턱")
오.set_ylim(0, 1.05)
오.grid(alpha=0.3)
오.legend()
오.set_title("문턱을 올리면 더 찾지만 틀린 것도 섞인다")
그림.tight_layout()
그림.savefig("sc_loops.png", dpi=200)
print("저장: sc_images.png, sc_loops.png")
