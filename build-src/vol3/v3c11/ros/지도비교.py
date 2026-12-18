"""SLAM 12교시 · 12교시: slam_toolbox가 저장한 방지도.pgm을 참 지도, 바퀴 오도메트리 지도와 비교한다.

v3c11 폴더에서: uv run --project ../../../examples/vol3 python ros/지도비교.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt

v3c11 = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
sys.path.insert(0, str(v3c11))
import 격자도구  # noqa: E402
from 격자도구 import 지도_만들기  # noqa: E402
from 방장면 import 스캔_점들  # noqa: E402
from 포즈도구 import 포즈_잇기  # noqa: E402

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

출력 = v3c11 / "ros" / "out"
기록 = np.load(출력 / "주행기록.npz")
스캔들 = [스캔_점들(r) for r in 기록["ranges"]]
시작 = 기록["start"]


def pgm_읽기(경로: Path) -> np.ndarray:
    """P5 pgm을 2차원 배열로(첫 줄이 지도 맨 위)."""
    자료 = 경로.read_bytes()
    머리 = 자료.split(b"\n", 3)                       # P5 / 가로 세로 / 최댓값 / 픽셀
    가로, 세로 = map(int, 머리[1].split())
    return np.frombuffer(머리[3], dtype=np.uint8)[: 가로 * 세로].reshape(세로, 가로)


# slam_toolbox 지도: 0 찬칸, 254 빈칸, 205 모름(trinary). map 좌표 = 출발 자리 기준
설정 = dict(줄.split(": ", 1) for 줄 in (출력 / "방지도.yaml").read_text().splitlines() if ": " in 줄)
원점 = [float(v) for v in 설정["origin"].strip("[]").split(",")[:2]]
해상도 = float(설정["resolution"])
그림 = pgm_읽기(출력 / "방지도.pgm")[::-1]           # 아래 줄이 y가 작은 쪽이 되게 뒤집는다
찬_j, 찬_i = np.nonzero(그림 == 0)
# 출발 자리의 방향이 0도라 map 좌표에 출발 위치만 더하면 방 좌표다
찬칸_방 = np.stack([원점[0] + (찬_i + 0.5) * 해상도, 원점[1] + (찬_j + 0.5) * 해상도], axis=1) + 시작[:2]

참_지도 = 지도_만들기(기록["truth"], 스캔들).확률() > 0.65
바퀴_포즈들 = np.array([포즈_잇기(시작, p) for p in 기록["odom"]])
바퀴_지도 = 지도_만들기(바퀴_포즈들, 스캔들).확률() > 0.65

# slam_toolbox 찬칸을 11장 격자 칸에 찍어 같은 잣대로 잰다
슬램_지도 = np.zeros(격자도구.지도_크기, dtype=bool)
칸 = np.floor((찬칸_방 - 격자도구.지도_원점) / 격자도구.해상도).astype(int)
안 = (칸[:, 0] >= 0) & (칸[:, 0] < 격자도구.지도_크기[0]) & (칸[:, 1] >= 0) & (칸[:, 1] < 격자도구.지도_크기[1])
슬램_지도[칸[안, 0], 칸[안, 1]] = True

참_벽까지 = distance_transform_edt(~참_지도) * 격자도구.해상도
for 이름, 지도 in [("바퀴 오도메트리", 바퀴_지도), ("slam_toolbox", 슬램_지도)]:
    벽까지 = distance_transform_edt(~지도) * 격자도구.해상도
    덮음 = (벽까지[참_지도] <= 0.1).mean()            # 참 벽 칸 중 10cm 안에 그려진 비율(11장 b20과 같은 잣대)
    정확 = (참_벽까지[지도] <= 0.1).mean()            # 그린 찬칸 중 참 벽 10cm 안에 있는 비율
    print(f"{이름:14s}: 참 벽의 {덮음:.1%}를 10cm 안에 그렸고, 그린 찬칸의 {정확:.1%}가 참 벽 10cm 안")
print(f"slam_toolbox 지도: {그림.shape[1]} × {그림.shape[0]}칸, 찬 {(그림 == 0).sum()}, 빈 {(그림 == 254).sum()}, 모름 {(그림 == 205).sum()}")

그, 칸들 = plt.subplots(1, 2, figsize=(10, 4.2))
바퀴_확률 = 지도_만들기(바퀴_포즈들, 스캔들)
칸들[0].imshow(바퀴_확률.확률().T, origin="lower", extent=바퀴_확률.범위(), cmap="gray_r", vmin=0, vmax=1)
칸들[0].plot(바퀴_포즈들[:, 0], 바퀴_포즈들[:, 1], color="tab:red", lw=1)
칸들[0].set_title("바퀴 오도메트리만으로")
표시 = np.where(그림 == 0, 1.0, np.where(그림 == 254, 0.0, 0.5))
범위 = [원점[0] + 시작[0], 원점[0] + 시작[0] + 그림.shape[1] * 해상도,
        원점[1] + 시작[1], 원점[1] + 시작[1] + 그림.shape[0] * 해상도]
칸들[1].imshow(표시, origin="lower", extent=범위, cmap="gray_r", vmin=0, vmax=1)
칸들[1].plot(기록["truth"][:, 0], 기록["truth"][:, 1], color="tab:green", lw=1)
칸들[1].set_title("slam_toolbox (ROS 2)")
for 축 in 칸들:
    축.set_xlim(-0.8, 10.8)
    축.set_ylim(-0.8, 8.8)
    축.set_aspect("equal")
    축.set_xticks([])
    축.set_yticks([])
그.tight_layout()
그.savefig(출력 / "지도비교.png", dpi=200)
print("저장: ros/out/지도비교.png")
