"""3일차: ICP 깊게 보기(점-대-선, 퇴화, 바깥점)와 짝을 찾지 않는 정합(상관 스캔 매칭, NDT)."""
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import KDTree

from 정합도구 import 최적_변환
from 포즈도구 import 각도_정리, 점_옮기기, 포즈_행렬


# ---------- 13교시: 점-대-점 대 점-대-선 ----------

def 법선_구하기(점들: np.ndarray, 이웃_수: int = 5) -> np.ndarray:
    """점마다 이웃 점들에 맞춘 선의 수직 방향(N×2). 이웃 공분산의 가장 작은 고유벡터다."""
    _, 번호 = KDTree(점들).query(점들, k=이웃_수)
    이웃 = 점들[번호] - 점들[번호].mean(axis=1, keepdims=True)     # N×k×2
    _, 벡터 = np.linalg.eigh(np.einsum("nki,nkj->nij", 이웃, 이웃))  # 고유값이 작은 것부터
    return 벡터[:, :, 0]


def icp_비교(원본: np.ndarray, 기준: np.ndarray, 방식: str = "점점", 초기_T: np.ndarray | None = None,
           반복: int = 60, 짝_한계: float = 0.5, 멈춤: float = 1e-6, 이웃_수: int = 5,
           버릴_비율: float = 0.0):
    """정합도구.icp와 같은 순서로 돌되, 방식('점점' 또는 '점선')을 고르고 반복마다의 T를 모두 남긴다.

    버릴_비율 > 0이면 짝 거리가 가장 먼 그만큼을 바깥점으로 보고 버린다.
    """
    트리 = KDTree(기준)
    법선 = 법선_구하기(기준, 이웃_수) if 방식 == "점선" else None
    T = np.eye(3) if 초기_T is None else 초기_T.copy()
    T들 = [T.copy()]
    for _ in range(반복):
        옮긴 = 점_옮기기(T, 원본)
        거리, 번호 = 트리.query(옮긴)
        좋은 = 거리 < 짝_한계
        if 버릴_비율 > 0:
            좋은 &= 거리 <= np.quantile(거리, 1 - 버릴_비율)
        if 좋은.sum() < 3:
            break
        p, q = 옮긴[좋은], 기준[번호[좋은]]
        if 방식 == "점점":
            변화 = 최적_변환(p, q)
        else:
            n = 법선[번호[좋은]]
            # 법선 방향 거리 n·(p - q)만 줄인다. 작은 각 근사로 (tx, ty, θ)에 대한 선형 최소제곱
            J = np.column_stack([n[:, 0], n[:, 1], n[:, 1] * p[:, 0] - n[:, 0] * p[:, 1]])
            r = np.einsum("ij,ij->i", n, p - q)
            변화 = 포즈_행렬(np.linalg.lstsq(J, -r, rcond=None)[0])
        T = 변화 @ T
        T들.append(T.copy())
        if np.abs(변화 - np.eye(3)).max() < 멈춤:
            break
    return T, T들


# ---------- 14교시: ICP를 믿을지 정하는 세 숫자 ----------

def 이동_정보(점들: np.ndarray, 법선: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """점-대-선 정합이 x, y 이동을 얼마나 잘 아는지: Σ n nᵀ(2×2)의 고유값과 고유벡터.

    고유값이 0에 가까운 방향은 스캔을 그쪽으로 밀어도 오차가 변하지 않는 방향이다.
    """
    return np.linalg.eigh(법선.T @ 법선)


def 정합_점검(원본: np.ndarray, 기준: np.ndarray, T: np.ndarray, 짝_한계: float = 0.3) -> dict:
    """ICP가 끝난 뒤의 짝 비율, 평균 잔차(m), 가장 약한 이동 방향의 정보와 그 방향."""
    옮긴 = 점_옮기기(T, 원본)
    거리, 번호 = KDTree(기준).query(옮긴)
    좋은 = 거리 < 짝_한계
    값, 벡터 = 이동_정보(옮긴[좋은], 법선_구하기(기준)[번호[좋은]])
    return {"짝_비율": float(좋은.mean()), "잔차": float(거리[좋은].mean()),
            "약한_정보": float(값[0]), "강한_정보": float(값[1]), "약한_방향": 벡터[:, 0]}


# ---------- 15교시: 상관 스캔 매칭(CSM) ----------

def 점수표_만들기(기준: np.ndarray, 칸: float = 0.05, 시그마: float = 0.1, 여유: float = 2.0):
    """기준 점들 둘레의 격자. 칸마다 가장 가까운 기준 점까지 거리 d로 점수 exp(-d²/2σ²)를 매긴다."""
    원점 = 기준.min(axis=0) - 여유
    크기 = np.ceil((기준.max(axis=0) + 여유 - 원점) / 칸).astype(int)
    i, j = np.meshgrid(np.arange(크기[0]), np.arange(크기[1]), indexing="ij")
    중심 = 원점 + (np.stack([i, j], axis=-1) + 0.5) * 칸
    거리, _ = KDTree(기준).query(중심.reshape(-1, 2))
    return np.exp(-거리.reshape(크기) ** 2 / (2 * 시그마**2)), 원점, 칸


def 상관_정합(원본: np.ndarray, 점수표: tuple, 중심_포즈, xy_범위: float = 1.0,
           각_범위: float = np.deg2rad(60), 각_간격: float = np.deg2rad(1)):
    """중심_포즈 둘레의 (x, y, θ) 후보를 모두 점수 매겨 가장 높은 포즈와 각도별 최고 점수를 돌려준다.

    짝을 찾지 않는다. 회전마다 점들을 칸 번호로 바꾼 뒤, x·y 이동은 칸 번호를 더하는 것으로 끝낸다.
    """
    표, 원점, 칸 = 점수표
    m = int(round(xy_범위 / 칸))
    di, dj = [a.ravel() for a in np.meshgrid(np.arange(-m, m + 1), np.arange(-m, m + 1), indexing="ij")]
    각도들 = 중심_포즈[2] + np.arange(-각_범위, 각_범위 + 1e-9, 각_간격)
    최고 = (-1.0, None)
    각별_점수 = []
    for 각 in 각도들:
        점 = 점_옮기기(포즈_행렬([중심_포즈[0], 중심_포즈[1], 각]), 원본)
        i0, j0 = np.floor((점 - 원점) / 칸).astype(int).T
        ii, jj = i0[:, None] + di, j0[:, None] + dj            # (점 수, 후보 수)
        안 = (ii >= 0) & (ii < 표.shape[0]) & (jj >= 0) & (jj < 표.shape[1])
        점수 = np.where(안, 표[np.clip(ii, 0, 표.shape[0] - 1), np.clip(jj, 0, 표.shape[1] - 1)], 0).sum(axis=0)
        k = int(점수.argmax())
        각별_점수.append(점수[k] / len(원본))
        if 점수[k] > 최고[0]:
            최고 = (점수[k], np.array([중심_포즈[0] + di[k] * 칸, 중심_포즈[1] + dj[k] * 칸, 각]))
    return 최고[1], 각도들, np.array(각별_점수)


def 상관_정합_두단계(원본: np.ndarray, 기준: np.ndarray, 중심_포즈, xy_범위: float = 1.0,
                각_범위: float = np.deg2rad(60)):
    """굵은 격자(0.1m, 2도)로 넓게 찾고, 가는 격자(0.02m, 0.25도)로 그 둘레만 다시 찾는다."""
    굵은, _, _ = 상관_정합(원본, 점수표_만들기(기준, 0.1, 0.15), 중심_포즈, xy_범위, 각_범위, np.deg2rad(2))
    가는, _, _ = 상관_정합(원본, 점수표_만들기(기준, 0.02, 0.05), 굵은, 0.12, np.deg2rad(2), np.deg2rad(0.25))
    return 가는


# ---------- 15교시: NDT ----------

def ndt_칸들(기준: np.ndarray, 칸: float = 1.0) -> dict:
    """칸마다 그 안 점들의 평균과 공분산의 역. 점이 5개 미만인 칸은 건너뛴다."""
    번호 = np.floor(기준 / 칸).astype(int)
    칸들 = {}
    for 키 in set(map(tuple, 번호)):
        안 = 기준[(번호 == 키).all(axis=1)]
        if len(안) < 5:
            continue
        C = np.cov(안.T) + np.eye(2) * 1e-3                    # 한 줄로 늘어선 점들도 역행렬이 있게
        칸들[키] = (안.mean(axis=0), np.linalg.inv(C))
    return 칸들


def ndt_정합(원본: np.ndarray, 기준: np.ndarray, 초기_포즈, 칸: float = 1.0) -> np.ndarray:
    """옮긴 점마다 자기 칸 정규분포의 점수 exp(-½ dᵀΣ⁻¹d)를 더한 값이 가장 큰 (x, y, θ)."""
    칸들 = ndt_칸들(기준, 칸)

    def 마이너스_점수(포즈: np.ndarray) -> float:
        점 = 점_옮기기(포즈_행렬(포즈), 원본)
        합 = 0.0
        for p, 키 in zip(점, map(tuple, np.floor(점 / 칸).astype(int))):
            if 키 in 칸들:
                평균, 역 = 칸들[키]
                d = p - 평균
                합 += np.exp(-0.5 * d @ 역 @ d)
        return -합

    결과 = minimize(마이너스_점수, np.asarray(초기_포즈, dtype=float), method="Powell",
                  options={"xtol": 1e-4, "ftol": 1e-6})
    x, y, 각 = 결과.x
    return np.array([x, y, float(각도_정리(각))])
