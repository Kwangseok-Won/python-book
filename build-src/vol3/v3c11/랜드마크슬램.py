"""4일차: 기둥·상자 7개를 랜드마크로 보는 EKF-SLAM과 FastSLAM."""
import mujoco
import numpy as np

from 방장면 import 라이다_높이, 방_만들기, 최대_거리
from 포즈도구 import 각도_정리

거리_시그마 = 0.05        # m. 랜드마크까지 거리 잡음
방위_시그마 = 0.02        # rad. 랜드마크 방향 잡음(약 1.1도)
움직임_시그마 = (0.02, 0.02, 0.01)   # 한 걸음 증분 (앞, 옆, 회전)을 이만큼 못 믿는다고 본다


def 랜드마크_목록(모델: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """방의 기둥 4개와 상자 3개: (geom 번호들, 가운데 x·y 7×2). 벽과 섬은 넣지 않는다."""
    번호 = [g for g in range(모델.ngeom)
          if 모델.geom_bodyid[g] == 0 and g > 0 and max(모델.geom_size[g][:2]) < 1.0]   # 작은 것만
    return np.array(번호), 모델.geom_pos[번호, :2].copy()


관측_거리 = 3.0          # m. 이보다 먼 랜드마크는 검출기가 못 알아본다고 한다


def 관측_만들기(참_포즈들: np.ndarray, 생성기: np.random.Generator):
    """걸음마다 보이는 랜드마크의 (번호, 거리, 방위) 목록. 레이가 그 물체에 먼저 닿아야 보인다."""
    모델, 데이터 = 방_만들기()
    번호들, 위치들 = 랜드마크_목록(모델)
    로봇 = 모델.body("robot").id
    관측들 = []
    for 포즈 in 참_포즈들:
        데이터.mocap_pos[0] = [포즈[0], 포즈[1], 0.0]
        mujoco.mj_forward(모델, 데이터)
        이번 = []
        for j, (g, (lx, ly)) in enumerate(zip(번호들, 위치들)):
            차 = np.array([lx - 포즈[0], ly - 포즈[1]])
            거리 = np.hypot(*차)
            if 거리 > min(관측_거리, 최대_거리):
                continue
            맞은 = np.array([-1], dtype=np.int32)
            mujoco.mj_ray(모델, 데이터, np.array([포즈[0], 포즈[1], 라이다_높이]),
                          np.r_[차 / 거리, 0.0], None, 1, 로봇, 맞은)
            if 맞은[0] != g:
                continue
            이번.append((j, 거리 + 생성기.normal(0, 거리_시그마),
                       float(각도_정리(np.arctan2(차[1], 차[0]) - 포즈[2] + 생성기.normal(0, 방위_시그마)))))
        관측들.append(이번)
    return 관측들, 위치들


def 움직이기(포즈: np.ndarray, 증분: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """로봇 기준 증분 (앞, 옆, 회전)으로 움직인 포즈와, 포즈·증분에 대한 미분 G, V."""
    c, s = np.cos(포즈[2]), np.sin(포즈[2])
    새 = 포즈 + [c * 증분[0] - s * 증분[1], s * 증분[0] + c * 증분[1], 증분[2]]
    새[2] = 각도_정리(새[2])
    G = np.array([[1, 0, -s * 증분[0] - c * 증분[1]], [0, 1, c * 증분[0] - s * 증분[1]], [0, 0, 1]])
    V = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return 새, G, V


def 예상_관측(포즈: np.ndarray, 랜드마크: np.ndarray):
    """포즈에서 본 랜드마크의 (거리, 방위)와, 포즈(3)·랜드마크(2)에 대한 미분."""
    dx, dy = 랜드마크[0] - 포즈[0], 랜드마크[1] - 포즈[1]
    q = dx * dx + dy * dy
    r = np.sqrt(q)
    z = np.array([r, 각도_정리(np.arctan2(dy, dx) - 포즈[2])])
    H포즈 = np.array([[-dx / r, -dy / r, 0], [dy / q, -dx / q, -1.0]])
    H랜드 = np.array([[dx / r, dy / r], [-dy / q, dx / q]])
    return z, H포즈, H랜드


R관측 = np.diag([거리_시그마**2, 방위_시그마**2])
Q움직임 = np.diag(np.square(움직임_시그마))


class EKF슬램:
    """상태 = [x, y, θ, 랜드마크0 x, y, 랜드마크1 x, y, …]. 공분산은 (3+2n)×(3+2n)."""

    def __init__(self, 시작_포즈, 랜드마크_수: int):
        self.n = 랜드마크_수
        self.mu = np.zeros(3 + 2 * 랜드마크_수)
        self.mu[:3] = 시작_포즈
        self.S = np.zeros((3 + 2 * 랜드마크_수,) * 2)
        self.본적 = np.zeros(랜드마크_수, dtype=bool)

    def 예측(self, 증분) -> None:
        """로봇 부분만 움직인다. 랜드마크는 가만히 있지만 로봇과의 상관은 G로 함께 돈다."""
        self.mu[:3], G, V = 움직이기(self.mu[:3], 증분)
        self.S[:3, :] = G @ self.S[:3, :]
        self.S[:, :3] = self.S[:, :3] @ G.T
        self.S[:3, :3] += V @ Q움직임 @ V.T

    def 고치기(self, j: int, 거리: float, 방위: float) -> None:
        k = slice(3 + 2 * j, 5 + 2 * j)
        if not self.본적[j]:            # 처음 본 랜드마크: 지금 포즈에서 본 자리에 놓고 공분산을 늘린다
            x, y, th = self.mu[:3]
            a = th + 방위
            self.mu[k] = [x + 거리 * np.cos(a), y + 거리 * np.sin(a)]
            Gr = np.array([[1, 0, -거리 * np.sin(a)], [0, 1, 거리 * np.cos(a)]])
            Gz = np.array([[np.cos(a), -거리 * np.sin(a)], [np.sin(a), 거리 * np.cos(a)]])
            self.S[k, :] = 0
            self.S[:, k] = 0
            self.S[k, k] = Gr @ self.S[:3, :3] @ Gr.T + Gz @ R관측 @ Gz.T
            보인 = np.r_[np.arange(3), *[np.arange(3 + 2 * i, 5 + 2 * i) for i in np.flatnonzero(self.본적)]]
            self.S[k, 보인] = Gr @ self.S[:3, 보인]
            self.S[보인, k] = self.S[k, 보인].T
            self.본적[j] = True
            return
        예상, H포즈, H랜드 = 예상_관측(self.mu[:3], self.mu[k])
        H = np.zeros((2, len(self.mu)))
        H[:, :3], H[:, k] = H포즈, H랜드
        Sz = H @ self.S @ H.T + R관측
        K = self.S @ H.T @ np.linalg.inv(Sz)
        차 = np.array([거리, 방위]) - 예상
        차[1] = 각도_정리(차[1])
        self.mu += K @ 차
        self.mu[2] = 각도_정리(self.mu[2])
        self.S = (np.eye(len(self.mu)) - K @ H) @ self.S

    def 마할라노비스(self, 거리: float, 방위: float) -> tuple[int, float]:
        """번호를 모를 때: 본 적 있는 랜드마크 중 이 관측과 가장 '그럴듯한' 것과 그 거리²."""
        최고 = (-1, np.inf)
        for j in np.flatnonzero(self.본적):
            k = slice(3 + 2 * j, 5 + 2 * j)
            예상, H포즈, H랜드 = 예상_관측(self.mu[:3], self.mu[k])
            H = np.zeros((2, len(self.mu)))
            H[:, :3], H[:, k] = H포즈, H랜드
            Sz = H @ self.S @ H.T + R관측
            차 = np.array([거리, 방위]) - 예상
            차[1] = 각도_정리(차[1])
            d2 = float(차 @ np.linalg.solve(Sz, 차))
            if d2 < 최고[1]:
                최고 = (int(j), d2)
        return 최고

    def 랜드마크_공분산(self, j: int) -> np.ndarray:
        k = slice(3 + 2 * j, 5 + 2 * j)
        return self.S[k, k]


class FastSLAM:
    """입자마다 경로 하나(지금 포즈)와 랜드마크마다 2×2 EKF 하나."""

    def __init__(self, 시작_포즈, 랜드마크_수: int, 입자_수: int, 생성기: np.random.Generator):
        self.g = 생성기
        self.포즈 = np.tile(np.asarray(시작_포즈, dtype=float), (입자_수, 1))
        self.평균 = np.zeros((입자_수, 랜드마크_수, 2))
        self.공분산 = np.zeros((입자_수, 랜드마크_수, 2, 2))
        self.본적 = np.zeros((입자_수, 랜드마크_수), dtype=bool)
        self.로그무게 = np.zeros(입자_수)
        self.조상 = np.arange(입자_수)          # 0번 걸음에 어느 입자에서 갈라져 나왔나

    def 예측(self, 증분) -> None:
        n = len(self.포즈)
        잡음 = self.g.normal(0, 1, (n, 3)) * 움직임_시그마
        for i in range(n):
            self.포즈[i] = 움직이기(self.포즈[i], np.asarray(증분) + 잡음[i])[0]

    def 고치기(self, j: int, 거리: float, 방위: float) -> None:
        z = np.array([거리, 방위])
        for i in range(len(self.포즈)):
            p = self.포즈[i]
            if not self.본적[i, j]:
                a = p[2] + 방위
                self.평균[i, j] = [p[0] + 거리 * np.cos(a), p[1] + 거리 * np.sin(a)]
                _, _, H = 예상_관측(p, self.평균[i, j])
                Hi = np.linalg.inv(H)
                self.공분산[i, j] = Hi @ R관측 @ Hi.T
                self.본적[i, j] = True
                continue
            예상, _, H = 예상_관측(p, self.평균[i, j])
            Sz = H @ self.공분산[i, j] @ H.T + R관측
            K = self.공분산[i, j] @ H.T @ np.linalg.inv(Sz)
            차 = z - 예상
            차[1] = 각도_정리(차[1])
            self.평균[i, j] += K @ 차
            self.공분산[i, j] = (np.eye(2) - K @ H) @ self.공분산[i, j]
            self.로그무게[i] += -0.5 * 차 @ np.linalg.solve(Sz, 차) - 0.5 * np.log(np.linalg.det(Sz))

    def 다시_뽑기(self) -> bool:
        """유효 입자 수가 절반 아래로 떨어지면 무게대로 다시 뽑는다. 뽑았으면 True."""
        w = np.exp(self.로그무게 - self.로그무게.max())
        w /= w.sum()
        n = len(w)
        if 1.0 / np.sum(w**2) > n / 2:
            return False
        빗 = (self.g.random() + np.arange(n)) / n
        번호 = np.minimum(np.searchsorted(np.cumsum(w), 빗), n - 1)
        for 이름 in ("포즈", "평균", "공분산", "본적", "조상"):
            setattr(self, 이름, getattr(self, 이름)[번호].copy())
        self.로그무게[:] = 0
        return True

    def 가장_좋은(self) -> int:
        return int(self.로그무게.argmax())
