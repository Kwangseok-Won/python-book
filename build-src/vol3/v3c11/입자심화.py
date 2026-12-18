"""4일차: 실제로 쓰는 파티클 필터(AMCL)의 두 장치. 입자 수를 스스로 줄이기(KLD), 길을 잃으면 새 입자 늘리기."""
import numpy as np

import 입자도구
from 격자도구 import 지도_원점, 지도_크기, 해상도
from 입자도구 import 입자_뿌리기


def 입자_점수(입자들: np.ndarray, 스캔: np.ndarray, 거리표: np.ndarray) -> tuple[np.ndarray, float]:
    """입자도구.입자_가중치와 같은 가중치에, '점 하나당 점수의 평균'(정규화 전)을 함께 돌려준다.

    점수 평균이 갑자기 떨어지면 입자들이 모두 엉뚱한 곳에 있다는 뜻이다.
    """
    c, s = np.cos(입자들[:, 2])[:, None], np.sin(입자들[:, 2])[:, None]
    x = 입자들[:, 0:1] + c * 스캔[:, 0] - s * 스캔[:, 1]
    y = 입자들[:, 1:2] + s * 스캔[:, 0] + c * 스캔[:, 1]
    i = np.floor((x - 지도_원점[0]) / 해상도).astype(int)
    j = np.floor((y - 지도_원점[1]) / 해상도).astype(int)
    안 = (i >= 0) & (i < 지도_크기[0]) & (j >= 0) & (j < 지도_크기[1])
    d = np.where(안, 거리표[np.clip(i, 0, 지도_크기[0] - 1), np.clip(j, 0, 지도_크기[1] - 1)], 1.0)
    로그 = -0.5 * (np.minimum(d, 0.5) / 입자도구.측정_시그마) ** 2      # (입자 수, 점 수)
    w = np.exp(로그.sum(axis=1) - 로그.sum(axis=1).max())
    점수_평균 = float(np.exp(로그.mean(axis=1)).mean())                 # 점 하나당 점수를 입자들에 걸쳐 평균
    return w / w.sum(), 점수_평균


def kld_입자_수(입자들: np.ndarray, 칸: tuple = (0.5, 0.5, np.deg2rad(10)), 오차: float = 0.05,
             z: float = 2.326, 최소: int = 100, 최대: int = 5000) -> tuple[int, int]:
    """입자들이 차지한 칸 수 k로 '분포를 이만큼 정확히 담는 데 필요한 입자 수'를 구한다(Fox 2003).

    입자들이 한곳에 모이면 k가 작아져 적은 입자로 충분하다. 돌려주는 것: (입자 수, k).
    """
    칸_번호 = np.floor(입자들 / np.asarray(칸)).astype(int)
    k = len(np.unique(칸_번호, axis=0))
    if k <= 1:
        return 최소, k
    a = 2 / (9 * (k - 1))
    n = (k - 1) / (2 * 오차) * (1 - a + np.sqrt(a) * z) ** 3
    return int(np.clip(n, 최소, 최대)), k


class 길잃음_감지:
    """점수 평균의 느린 평균과 빠른 평균. 빠른 쪽이 느린 쪽보다 크게 떨어지면 새 입자 비율을 올린다.

    Thrun의 Augmented MCL. nav2 AMCL의 recovery_alpha_slow / recovery_alpha_fast가 이 두 값이다.
    """

    def __init__(self, 느린: float = 0.001, 빠른: float = 0.1):
        self.a_느린, self.a_빠른 = 느린, 빠른
        self.느린 = self.빠른 = None

    def 새_입자_비율(self, 점수_평균: float) -> float:
        if self.느린 is None:
            self.느린 = self.빠른 = 점수_평균
        self.느린 += self.a_느린 * (점수_평균 - self.느린)
        self.빠른 += self.a_빠른 * (점수_평균 - self.빠른)
        return max(0.0, 1.0 - self.빠른 / self.느린)


def 새_입자_섞기(입자들: np.ndarray, 비율: float, 점유확률: np.ndarray, 생성기) -> np.ndarray:
    새로 = int(비율 * len(입자들))
    if 새로 > 0:
        입자들 = 입자들.copy()
        입자들[:새로] = 입자_뿌리기(새로, 점유확률, 생성기)
    return 입자들
