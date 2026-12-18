"""4일차: 1일차 방에 무늬를 입히고 로봇에 앞을 보는 카메라를 단다. 핀홀 투영과 렌더링."""
import cv2
import mujoco
import numpy as np

from 방장면 import 방_XML

너비, 높이, 시야각 = 640, 480, 60.0      # 픽셀, 픽셀, 세로 시야각(도)
카메라_높이 = 0.3                         # m. 라이다와 같은 높이에서 앞을 본다
카메라_앞 = 0.15                          # m. 로봇 가운데에서 앞으로

_카메라 = f'<camera name="앞" pos="{카메라_앞} 0 {카메라_높이}" xyaxes="0 -1 0 0 0 1" fovy="{시야각}"/>'


def _얼룩(씨앗: int, 바탕, 칸: tuple = (40, 10)) -> bytes:
    """벽마다 다른 얼룩 무늬 PNG. 무늬가 없으면 특징점이 거의 안 나오고, 같은 무늬가 되풀이되면 짝이 헷갈린다."""
    생성기 = np.random.default_rng(씨앗)
    밝기 = 생성기.choice([0.35, 0.7, 1.0, 1.3], size=(칸[1], 칸[0]), p=[0.2, 0.3, 0.3, 0.2])
    그림 = np.clip(np.asarray(바탕)[None, None, :] * 밝기[..., None] * 255, 0, 255).astype(np.uint8)
    그림 = cv2.resize(그림, (칸[0] * 16, 칸[1] * 16), interpolation=cv2.INTER_NEAREST)
    return cv2.imencode(".png", 그림[:, :, ::-1])[1].tobytes()


def 무늬방() -> tuple[str, dict]:
    """방_XML에 벽·섬·기둥·상자마다 다른 얼룩 무늬와 로봇 카메라를 더한 (XML, 그림 파일들)."""
    xml = 방_XML.replace('ambient="0.3 0.3 0.3" diffuse="0.3 0.3 0.3"', 'ambient="0.55 0.55 0.55" diffuse="0.4 0.4 0.4"')
    파일들, 자산 = {}, []
    줄들 = xml.split("\n")
    k = 0
    for i, 줄 in enumerate(줄들):
        if '<geom type="box"' in 줄 or '<geom type="cylinder"' in 줄:
            if "robot" in "".join(줄들[max(0, i - 2):i]):
                continue
            바탕 = (0.62, 0.66, 0.72) if "cylinder" in 줄 else (0.66, 0.66, 0.62)
            파일들[f"무늬{k}.png"] = _얼룩(k, 바탕)
            자산.append(f'<texture name="t{k}" type="2d" file="무늬{k}.png"/><material name="m{k}" texture="t{k}"/>')
            줄들[i] = 줄.replace("<geom ", f'<geom material="m{k}" ').replace(' rgba="0.45 0.5 0.6 1"', "") \
                .replace(' rgba="0.8 0.45 0.3 1"', "").replace(' rgba="0.6 0.5 0.35 1"', "")
            k += 1
    xml = "\n".join(줄들)
    바닥 = '<texture name="바닥무늬" type="2d" builtin="checker" rgb1="0.9 0.9 0.86" rgb2="0.8 0.8 0.76" width="64" height="64"/>'
    바닥 += '<material name="바닥" texture="바닥무늬" texrepeat="20 16"/>'
    xml = xml.replace("<worldbody>", "<asset>" + "".join(자산) + 바닥 + "</asset>\n  <worldbody>")
    xml = xml.replace('<geom type="plane"', '<geom material="바닥" type="plane"')
    xml = xml.replace('<body name="robot" mocap="true">', '<body name="robot" mocap="true">\n      ' + _카메라)
    return xml, 파일들


class 카메라:
    """무늬 방과 렌더러. 사진(포즈)은 그 포즈의 로봇 카메라로 찍은 RGB 사진(높이×너비×3).

    배율을 주면 방 전체(물체의 위치·크기, 카메라 위치, 조명)를 그만큼 키운다.
    """

    def __init__(self, 배율: float = 1.0):
        xml, 파일들 = 무늬방()
        self.모델 = mujoco.MjModel.from_xml_string(xml, 파일들)
        if 배율 != 1.0:
            self.모델.geom_pos[:] *= 배율
            self.모델.geom_size[:] *= 배율
            self.모델.cam_pos[:] *= 배율
            self.모델.light_pos[:] *= 배율
        self.배율 = 배율
        self.데이터 = mujoco.MjData(self.모델)
        self.그리개 = mujoco.Renderer(self.모델, 높이, 너비)

    def 사진(self, 포즈) -> np.ndarray:
        x, y, 각 = 포즈
        self.데이터.mocap_pos[0] = [x * self.배율, y * self.배율, 0.0]
        self.데이터.mocap_quat[0] = [np.cos(각 / 2), 0.0, 0.0, np.sin(각 / 2)]
        mujoco.mj_forward(self.모델, self.데이터)
        self.그리개.update_scene(self.데이터, camera="앞")
        return self.그리개.render().copy()


def 내부_행렬() -> np.ndarray:
    """핀홀 카메라의 K. 세로 시야각에서 초점 거리(픽셀)를 구한다."""
    f = (높이 / 2) / np.tan(np.deg2rad(시야각) / 2)
    return np.array([[f, 0, 너비 / 2], [0, f, 높이 / 2], [0, 0, 1.0]])


def 카메라_포즈(로봇_포즈) -> tuple[np.ndarray, np.ndarray]:
    """방 기준 점 P를 카메라 기준으로 옮기는 (R, t): P_카 = R @ P + t.

    카메라 기준은 z가 앞(로봇의 x), x가 오른쪽(로봇의 -y), y가 아래(방의 -z).
    """
    x, y, 각 = 로봇_포즈
    c, s = np.cos(각), np.sin(각)
    R_방_로봇 = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    R_로봇_카 = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0.0]])      # 열: 카메라 x·y·z 축을 로봇 기준으로
    R_방_카 = R_방_로봇 @ R_로봇_카
    원점 = np.array([x, y, 0.0]) + R_방_로봇 @ [카메라_앞, 0, 카메라_높이]
    return R_방_카.T, -R_방_카.T @ 원점


def 투영(점들_방: np.ndarray, 로봇_포즈) -> np.ndarray:
    """방 기준 3차원 점들(N×3)이 사진의 어느 픽셀 (u, v)에 찍히나. u = fx·X/Z + cx."""
    R, t = 카메라_포즈(로봇_포즈)
    P = 점들_방 @ R.T + t
    uv = P @ 내부_행렬().T
    return uv[:, :2] / uv[:, 2:3]
