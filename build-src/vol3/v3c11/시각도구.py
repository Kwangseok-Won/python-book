"""4일차: 사진 두 장에서 움직임 구하기, 삼각측량, PnP, 작은 번들 조정, 단안 시각 주행거리와 그 평가."""
import cv2
import numpy as np
from scipy.optimize import least_squares

from 카메라장면 import 내부_행렬, 카메라_포즈

K = 내부_행렬()
_orb = cv2.ORB_create(1500)


def 특징점(사진: np.ndarray):
    """ORB 특징점과 기술자(점마다 256비트)."""
    return _orb.detectAndCompute(cv2.cvtColor(사진, cv2.COLOR_RGB2GRAY), None)


def 짝짓기(가, 나) -> tuple[np.ndarray, np.ndarray, list]:
    """두 사진의 (특징점, 기술자)를 해밍 거리로 짝짓는다. 서로가 서로의 가장 가까운 짝인 것만."""
    짝 = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(가[1], 나[1])
    p1 = np.float32([가[0][m.queryIdx].pt for m in 짝])
    p2 = np.float32([나[0][m.trainIdx].pt for m in 짝])
    return p1, p2, 짝


def 두장_움직임(p1: np.ndarray, p2: np.ndarray):
    """기본 행렬(E)을 RANSAC으로 구하고 회전 R과 이동 방향 t(길이 1)로 푼다. x2 = R x1 + t."""
    E, 안 = cv2.findEssentialMat(p1, p2, K, cv2.RANSAC, 0.999, 1.0)
    _, R, t, 안 = cv2.recoverPose(E, p1, p2, K, mask=안)
    return R, t.ravel(), 안.ravel() > 0


def 삼각측량(R: np.ndarray, t: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """첫 카메라 기준 3차원 점들(N×3). 두 번째 카메라는 x2 = R x1 + t."""
    P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P2 = K @ np.hstack([R, t.reshape(3, 1)])
    X = cv2.triangulatePoints(P1, P2, p1.T.astype(float), p2.T.astype(float))
    return (X[:3] / X[3]).T


def 재투영(R: np.ndarray, t: np.ndarray, X: np.ndarray) -> np.ndarray:
    uv = (X @ R.T + t) @ K.T
    return uv[:, :2] / uv[:, 2:3]


def 작은_번들_조정(Rs: list, ts: list, X: np.ndarray, 관측: list) -> tuple:
    """카메라 여러 대(0번 고정)와 점들을 함께 고쳐 재투영 오차를 줄인다.

    관측[c] = (점 번호들, 픽셀들). 돌려주는 것: (Rs, ts, X, 처음 RMS, 나중 RMS) (픽셀).
    """
    n카 = len(Rs)

    def 풀기(v):
        Rs_, ts_ = [Rs[0]], [ts[0]]
        for c in range(1, n카):
            r = v[6 * (c - 1):6 * c]
            Rs_.append(cv2.Rodrigues(r[:3])[0])
            ts_.append(r[3:])
        return Rs_, ts_, v[6 * (n카 - 1):].reshape(-1, 3)

    def 잔차(v):
        Rs_, ts_, X_ = 풀기(v)
        return np.concatenate([(재투영(Rs_[c], ts_[c], X_[i]) - uv).ravel() for c, (i, uv) in enumerate(관측)])

    v0 = np.concatenate([np.r_[cv2.Rodrigues(Rs[c])[0].ravel(), ts[c]] for c in range(1, n카)] + [X.ravel()])
    처음 = np.sqrt(np.mean(잔차(v0) ** 2))
    결과 = least_squares(잔차, v0, loss="huber", f_scale=2.0)
    나중 = np.sqrt(np.mean(잔차(결과.x) ** 2))
    Rs_, ts_, X_ = 풀기(결과.x)
    return Rs_, ts_, X_, 처음, 나중


def 카메라_위치(로봇_포즈들: np.ndarray) -> np.ndarray:
    """로봇 포즈들에 달린 카메라의 방 기준 위치(N×3)."""
    out = []
    for p in 로봇_포즈들:
        R, t = 카메라_포즈(p)
        out.append(-R.T @ t)
    return np.array(out)


def 단안_주행거리(사진들: list, 걸음_길이: np.ndarray | None = None):
    """이웃 사진끼리 움직임을 구해 이어 붙인 카메라 위치(N×3, 첫 카메라 기준).

    단안 카메라는 이동의 길이를 모른다. 걸음_길이(걸음마다 m)를 주면 그 길이로, 안 주면 1로 잇는다.
    """
    C = np.eye(4)                                   # 첫 카메라 기준에서 본 지금 카메라 (방_카메라)
    위치 = [C[:3, 3].copy()]
    짝수, 이전 = [], 특징점(사진들[0])
    for k in range(1, len(사진들)):
        지금 = 특징점(사진들[k])
        p1, p2, _ = 짝짓기(이전, 지금)
        R, t, 안 = 두장_움직임(p1, p2)
        짝수.append(int(안.sum()))
        s = 1.0 if 걸음_길이 is None else 걸음_길이[k - 1]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, s * t              # 이전 카메라 → 지금 카메라
        C = C @ np.linalg.inv(T)
        위치.append(C[:3, 3].copy())
        이전 = 지금
    return np.array(위치), 짝수


def 맞춰_놓기(추정: np.ndarray, 참: np.ndarray, 크기도: bool = True):
    """추정 궤적을 참 궤적에 가장 잘 겹치는 회전·이동(·크기)으로 옮긴다(Umeyama). (옮긴 추정, 크기)."""
    m추, m참 = 추정.mean(axis=0), 참.mean(axis=0)
    A, B = 추정 - m추, 참 - m참
    U, S, Vt = np.linalg.svd(B.T @ A / len(A))
    D = np.eye(3)
    D[2, 2] = np.sign(np.linalg.det(U @ Vt))
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (A**2).sum(axis=1).mean() if 크기도 else 1.0
    return (s * (R @ A.T)).T + m참, s


def ate(추정: np.ndarray, 참: np.ndarray) -> float:
    """절대 궤적 오차: 맞춰 놓은 뒤 위치 차이의 제곱 평균 제곱근(m)."""
    return float(np.sqrt(np.mean(np.sum((추정 - 참) ** 2, axis=1))))


def rpe(추정: np.ndarray, 참: np.ndarray, 간격: int = 1) -> float:
    """상대 이동 오차: 간격 걸음마다의 이동 벡터 차이의 제곱 평균 제곱근(m). 맞춰 놓은 궤적에 쓴다."""
    d추, d참 = 추정[간격:] - 추정[:-간격], 참[간격:] - 참[:-간격]
    return float(np.sqrt(np.mean(np.sum((d추 - d참) ** 2, axis=1))))
