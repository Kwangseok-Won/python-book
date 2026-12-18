"""3일차: 스캔만 보고 루프 후보 찾기(Scan Context)와 가우스-뉴턴으로 직접 푸는 포즈 그래프(강인 커널 포함)."""
import numpy as np

from 포즈도구 import 각도_정리

# ---------- 16교시: Scan Context ----------

링_수 = 8          # 0~8m를 1m 간격 고리로
섹터_수 = 60        # 한 바퀴를 6도씩
최대_거리 = 8.0


def 스캔_문맥(점들: np.ndarray) -> np.ndarray:
    """로봇 기준 점들을 고리 × 부채꼴 격자에 담은 그림(링_수 × 섹터_수). 칸에 점이 있으면 1.

    원래 Scan Context는 3차원 라이다의 칸별 최대 높이를 담는다. 평면 라이다에는 높이가 없어
    점이 있는지만 담는다.
    """
    거리 = np.linalg.norm(점들, axis=1)
    각 = np.mod(np.arctan2(점들[:, 1], 점들[:, 0]), 2 * np.pi)
    안 = 거리 < 최대_거리
    링 = (거리[안] / 최대_거리 * 링_수).astype(int)
    섹터 = (각[안] / (2 * np.pi) * 섹터_수).astype(int) % 섹터_수
    그림 = np.zeros((링_수, 섹터_수))
    그림[링, 섹터] = 1.0
    return 그림


def 문맥_거리(가: np.ndarray, 나: np.ndarray, 밀기_허용: bool = True) -> tuple[float, int]:
    """두 문맥의 거리(0이면 같다, 1이면 전혀 다르다)와 가장 잘 맞는 섹터 밀기(칸 수).

    로봇이 다른 방향을 보고 있었다면 같은 곳이어도 그림이 옆으로 밀려 있다. 그래서 나를 한 칸씩
    돌려 가며(60가지를 한꺼번에) 열(부채꼴)끼리 코사인 거리를 재고 가장 작은 값을 쓴다.
    """
    밀기들 = np.arange(섹터_수) if 밀기_허용 else np.array([0])
    번호 = (np.arange(섹터_수)[None, :] - 밀기들[:, None]) % 섹터_수
    돌린 = 나[:, 번호].transpose(1, 0, 2)                   # (밀기, 링, 섹터)
    가_크기 = np.linalg.norm(가, axis=0)
    나_크기 = np.linalg.norm(돌린, axis=1)                   # (밀기, 섹터)
    둘다 = (가_크기 > 0) & (나_크기 > 0)
    하나만 = (가_크기 > 0) ^ (나_크기 > 0)
    닮음 = (가[None] * 돌린).sum(axis=1) / np.where(둘다, 가_크기 * 나_크기, 1.0)
    거리 = (np.where(둘다, 1 - 닮음, 0).sum(axis=1) + 하나만.sum(axis=1)) / np.maximum(둘다.sum(axis=1) + 하나만.sum(axis=1), 1)
    k = int(거리.argmin())
    return float(거리[k]), int(밀기들[k])


def 고리_열쇠(문맥: np.ndarray) -> np.ndarray:
    """고리마다 점이 찬 비율. 로봇이 어느 쪽을 보든 같은 값이라 후보를 빨리 추릴 때 쓴다."""
    return 문맥.mean(axis=1)


def 문맥_루프_찾기(문맥들: list, 지금: int, 간격: int = 20, 후보_수: int = 10):
    """지금 스캔과 가장 닮은 예전 스캔 (번호, 문맥 거리, 밀기). 고리 열쇠로 후보를 추린 뒤 비교한다."""
    if 지금 - 간격 <= 0:
        return None
    열쇠들 = np.array([고리_열쇠(m) for m in 문맥들[:지금 - 간격]])
    가까운 = np.argsort(np.linalg.norm(열쇠들 - 고리_열쇠(문맥들[지금]), axis=1))[:후보_수]
    결과 = [(int(i), *문맥_거리(문맥들[지금], 문맥들[i])) for i in 가까운]
    return min(결과, key=lambda r: r[1])


def 밀기_각도(밀기: int) -> float:
    """섹터 밀기 칸 수를 '나에서 본 가의 대략적인 회전(rad)'으로."""
    return float(각도_정리(-밀기 * 2 * np.pi / 섹터_수))


# ---------- 17·18교시: 가우스-뉴턴 포즈 그래프 ----------

def 간선_오차와_야코비안(가_포즈: np.ndarray, 나_포즈: np.ndarray, 잰_값: np.ndarray):
    """오차 e = (가에서 본 나) - 잰_값 과, 가·나 포즈에 대한 미분(각각 3×3)."""
    c, s = np.cos(가_포즈[2]), np.sin(가_포즈[2])
    Rt = np.array([[c, s], [-s, c]])                       # 가의 방향으로 돌려 적기
    dRt = np.array([[-s, c], [-c, -s]])                    # 그것을 가의 각으로 미분
    차이 = 나_포즈[:2] - 가_포즈[:2]
    e = np.r_[Rt @ 차이 - 잰_값[:2], 각도_정리(나_포즈[2] - 가_포즈[2] - 잰_값[2])]
    J가 = np.zeros((3, 3))
    J가[:2, :2], J가[:2, 2], J가[2, 2] = -Rt, dRt @ 차이, -1.0
    J나 = np.zeros((3, 3))
    J나[:2, :2], J나[2, 2] = Rt, 1.0
    return e, J가, J나


def 커널_무게(r: float, 커널: str | None, k: float) -> float:
    """정보로 잰 오차 크기 r = √(eᵀΩe)에 따라 간선을 얼마나 믿을지. 커널이 없으면 늘 1."""
    if 커널 == "huber":
        return 1.0 if r <= k else k / r
    if 커널 == "cauchy":
        return 1.0 / (1.0 + (r / k) ** 2)
    return 1.0


def 가우스뉴턴_펴기(처음_포즈들: np.ndarray, 간선들: list, 위치_시그마: float = 0.05,
               각_시그마: float = 0.02, 반복: int = 10, 커널: str | None = None, 커널_k: float = 3.0):
    """포즈그래프.그래프_펴기와 같은 문제를 직접 푼다. 0번 포즈는 고정.

    간선은 (가, 나, 잰 상대 포즈) 또는 (가, 나, 잰 상대 포즈, 믿음 배수).
    돌려주는 것: 펴진 포즈들, 반복마다의 비용, 마지막 H(희소 구조 그림용), 간선별 마지막 무게.
    """
    포즈들 = np.array(처음_포즈들, dtype=float)
    n = len(포즈들)
    기본_Ω = np.diag([1 / 위치_시그마**2, 1 / 위치_시그마**2, 1 / 각_시그마**2])
    비용들 = []
    for _ in range(반복):
        H = np.zeros((3 * n, 3 * n))
        b = np.zeros(3 * n)
        비용 = 0.0
        무게들 = []
        for 간선 in 간선들:
            가, 나, 잰 = 간선[:3]
            Ω = 기본_Ω * (간선[3] if len(간선) > 3 else 1.0)
            e, J가, J나 = 간선_오차와_야코비안(포즈들[가], 포즈들[나], np.asarray(잰))
            r = float(np.sqrt(e @ Ω @ e))
            w = 커널_무게(r, 커널, 커널_k)
            무게들.append(w)
            비용 += w * r**2
            Ωw = w * Ω
            for i, Ji in ((가, J가), (나, J나)):
                b[3 * i:3 * i + 3] += Ji.T @ Ωw @ e
                for j, Jj in ((가, J가), (나, J나)):
                    H[3 * i:3 * i + 3, 3 * j:3 * j + 3] += Ji.T @ Ωw @ Jj
        비용들.append(비용)
        # 0번 포즈를 고정: 그 행과 열을 빼고 푼다
        Δ = np.zeros(3 * n)
        Δ[3:] = np.linalg.solve(H[3:, 3:], -b[3:])
        포즈들 += Δ.reshape(n, 3)
        포즈들[:, 2] = 각도_정리(포즈들[:, 2])
        if np.abs(Δ).max() < 1e-8:
            break
    return 포즈들, 비용들, H, np.array(무게들)


def 라이브러리로_펴기(처음_포즈들: np.ndarray, 간선들: list, 손실: str = "cauchy", 척도: float = 3.0,
               위치_시그마: float = 0.05, 각_시그마: float = 0.02) -> np.ndarray:
    """포즈그래프.그래프_펴기와 같되 scipy least_squares의 강인 손실(loss)을 켠다. 0번 포즈 고정."""
    from scipy.optimize import least_squares

    from 포즈그래프 import 상대_포즈들
    가 = np.array([e[0] for e in 간선들])
    나 = np.array([e[1] for e in 간선들])
    잰_값 = np.array([e[2] for e in 간선들])
    무게 = np.array([1 / 위치_시그마, 1 / 위치_시그마, 1 / 각_시그마])

    def 잔차(변수: np.ndarray) -> np.ndarray:
        포즈들 = np.vstack([처음_포즈들[:1], 변수.reshape(-1, 3)])
        차 = 상대_포즈들(포즈들, 가, 나) - 잰_값
        차[:, 2] = 각도_정리(차[:, 2])
        return (차 * 무게).ravel()

    결과 = least_squares(잔차, 처음_포즈들[1:].ravel(), loss=손실, f_scale=척도)
    return np.vstack([처음_포즈들[:1], 결과.x.reshape(-1, 3)])
