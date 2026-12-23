# 로봇 SLAM 3·4일차 실습판 (13~24교시)

교시마다 실습판 하나(c13~c24)와, 실습판이 함께 쓰는 모듈(한글 이름 파일)이 들어 있습니다.

## 실행

이 폴더에서 (uv가 필요합니다. 처음 한 번은 패키지를 받느라 조금 걸립니다)

    uv run python c13_point_to_line.py

c13부터 c24까지 파일 이름만 바꿔 같은 명령으로 돌립니다.
22~24교시는 MuJoCo로 사진을 찍습니다. 맥은 그대로 되고, 리눅스 서버에서는 앞에 MUJOCO_GL=egl 을 붙입니다.

## 규칙

- 실습판과 모듈은 고치지 않습니다. 바꿔 보고 싶으면 사본을 만들어 고칩니다: cp c19_ekf_slam.py my19.py
- 20·21교시(파티클 필터)와 22~24교시(사진)는 컴퓨터마다 숫자 끝자리가 조금 다를 수 있습니다.

| 교시 | 실습판 | 주제 |
| --- | --- | --- |
| 13 | c13_point_to_line.py | 점-대-점 대 점-대-선 ICP |
| 14 | c14_icp_fail.py | ICP가 깨지는 세 경우 |
| 15 | c15_csm_ndt.py | 상관 스캔 매칭, NDT |
| 16 | c16_scan_context.py | 루프 후보: 거리 대 Scan Context |
| 17 | c17_pose_graph.py | 포즈 그래프를 가우스-뉴턴으로 |
| 18 | c18_false_loop.py | 틀린 루프와 강인 커널 |
| 19 | c19_ekf_slam.py | EKF-SLAM |
| 20 | c20_amcl.py | KLD 샘플링, 길 잃음 감지 |
| 21 | c21_fastslam.py | FastSLAM, 필터 대 그래프 |
| 22 | c22_camera.py | 핀홀 투영, ORB와 RANSAC, 스케일 |
| 23 | c23_tracking.py | 지도점, PnP, 번들 조정 |
| 24 | c24_mono_vo.py | 단안 시각 주행거리, ATE·RPE |
