#!/bin/bash
# SLAM 12교시 · 12교시: 컨테이너 안에서 slam_toolbox와 재생 노드를 띄우고, 다 돌면 지도를 저장한다
# (/src는 호스트의 v3c11/ros 폴더)
set -e
source /opt/ros/lyrical/setup.bash
export RCUTILS_CONSOLE_OUTPUT_FORMAT="[{severity}] [{name}]: {message}"
export PYTHONUNBUFFERED=1
PARAMS=${1:-/src/슬램설정.yaml}

ros2 launch slam_toolbox online_async_launch.py slam_params_file:=$PARAMS use_sim_time:=true > /src/out/슬램로그.txt 2>&1 &
SLAM_PID=$!
python3 /src/재생노드.py /src/out/주행기록.npz          # 54초 주행 + 앞뒤 5초. 끝나면 map → odom을 찍는다
ros2 run nav2_map_server map_saver_cli -f /src/out/방지도 --ros-args -p use_sim_time:=true > /src/out/저장로그.txt 2>&1 \
    || { echo "지도 저장 실패. out/저장로그.txt를 본다"; tail -5 /src/out/저장로그.txt; }
kill -INT $SLAM_PID 2>/dev/null || true
wait $SLAM_PID 2>/dev/null || true
ls /src/out/방지도.* 2>/dev/null
