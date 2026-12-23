# SLAM 12교시 · 6교시 직접 실행: 방향을 모르는 정도에 따라 EKF의 곧은 타원은 얼마나 틀리고, 각도를 그냥 빼면 무슨 일이 생길까?
import numpy as np

from 포즈도구 import 각도_정리


def 움직이기(상태: np.ndarray, 이동: float) -> np.ndarray:
    """방향 θ로 이동만큼 곧게 간다(회전 없음). v3c08/바퀴로봇.py의 움직이기와 같다."""
    x, y, θ = 상태
    return np.array([x + 이동 * np.cos(θ), y + 이동 * np.sin(θ), θ])


print("1) 방향 표준편차를 바꿔 1m 앞으로 (점 5000개 vs EKF)")
print("  방향 표준편차 | 점들 평균 x | EKF 평균 x | 점들 x 표준편차 | EKF x 표준편차")
생성기 = np.random.default_rng(0)
for 방향_도 in [5, 15, 30, 60]:                                         # 30은 책 b15_banana.py 그대로
    P = np.diag([0.02**2, 0.02**2, np.deg2rad(방향_도) ** 2])
    점들 = np.array([움직이기(p, 1.0) for p in 생성기.multivariate_normal(np.zeros(3), P, 5000)])
    F = np.array([[1, 0, 0], [0, 1, 1.0], [0, 0, 1]])                   # 평균(방향 0)에서 잰 야코비안
    EKF_P = F @ P @ F.T
    print(f"  {방향_도:6d}도      |   {점들[:, 0].mean():.3f}m   |   1.000m   |     "
          f"{점들[:, 0].std():.3f}m     |    {np.sqrt(EKF_P[0, 0]):.3f}m")

print("\n2) 예상 +179.1도, 잰 값 -179.5도의 차이")
예상, 잰 = np.deg2rad(179.1), np.deg2rad(-179.5)
print(f"  그냥 빼면: {np.rad2deg(잰 - 예상):7.1f}도")
print(f"  각도_정리: {np.rad2deg(각도_정리(잰 - 예상)):7.1f}도")
print(f"  350도와 -10도: 그냥 {350 - (-10)}도, 정리하면 {np.rad2deg(각도_정리(np.deg2rad(360))):.1f}도")
