"""SLAM 12교시 · 12교시: 주행기록.npz를 10Hz로 다시 틀어 /clock, /scan, /odom, tf를 내보내는 노드(컨테이너 안에서 돈다).

slam_toolbox가 진짜 로봇에서 받는 것과 같은 모양으로 준다.
- /scan (sensor_msgs/LaserScan, frame laser): 레이 180개, 0도에서 반시계로 2도 간격. 돌아오지 않은 레이는 inf(REP 117)
- /odom (nav_msgs/Odometry)와 tf odom → base_link: 바퀴로 쌓은 포즈(치우침 때문에 점점 틀어진다)
- 고정 tf base_link → laser: 라이다는 로봇 가운데에 달렸다
끝나면 slam_toolbox가 낸 map → odom을 읽어 이상적인 값과 함께 찍는다.
"""
import math
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.time import Time
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformBroadcaster, TransformListener

기록 = np.load(sys.argv[1] if len(sys.argv) > 1 else "/src/out/주행기록.npz")


def 시각_메시지(초: float):
    return Time(seconds=초).to_msg()


def 회전_쿼터니언(각: float) -> tuple[float, float, float, float]:
    """z축 회전 각(rad)을 (x, y, z, w) 쿼터니언으로."""
    return 0.0, 0.0, math.sin(각 / 2), math.cos(각 / 2)


class 재생(Node):
    def __init__(self) -> None:
        super().__init__("replay")
        self.시계 = self.create_publisher(Clock, "/clock", 10)
        self.스캔 = self.create_publisher(LaserScan, "/scan", 10)
        self.오돔 = self.create_publisher(Odometry, "/odom", 10)
        self.tf = TransformBroadcaster(self)
        self.고정_tf = StaticTransformBroadcaster(self)
        self.버퍼 = Buffer()
        self.듣기 = TransformListener(self.버퍼, self)
        self.k = -20                      # 처음 2초는 시계와 고정 tf만 내며 slam_toolbox가 뜰 시간을 준다
        self.끝 = False
        self.create_timer(0.1, self.한_번)   # 벽시계 0.1초마다 기록 한 줄(실제 속도 그대로)

    def 한_번(self) -> None:
        시각들 = 기록["t"]
        if self.k >= len(시각들) + 30:   # 다 튼 뒤 3초 더 시계를 돌려 마지막 스캔이 처리되게 한다
            self.보고()
            self.끝 = True
            return
        지금 = 시각들[0] - 0.1 + 0.1 * self.k if self.k < len(시각들) else 시각들[-1] + 0.1 * (self.k - len(시각들) + 1)
        지금 = max(지금, 0.1)
        self.시계.publish(Clock(clock=시각_메시지(지금)))
        if self.k == -20:
            self.레이저_고정(지금)
        if 0 <= self.k < len(시각들):
            self.내보내기(self.k, 지금)
        self.k += 1

    def 레이저_고정(self, 지금: float) -> None:
        t = TransformStamped()
        t.header.stamp = 시각_메시지(지금)
        t.header.frame_id, t.child_frame_id = "base_link", "laser"
        t.transform.rotation.w = 1.0
        self.고정_tf.sendTransform(t)

    def 내보내기(self, k: int, 지금: float) -> None:
        x, y, 각 = 기록["odom"][k]
        stamp = 시각_메시지(지금)
        qx, qy, qz, qw = 회전_쿼터니언(float(각))
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id, t.child_frame_id = "odom", "base_link"
        t.transform.translation.x, t.transform.translation.y = float(x), float(y)
        t.transform.rotation.z, t.transform.rotation.w = qz, qw
        self.tf.sendTransform(t)

        오돔 = Odometry()
        오돔.header.stamp = stamp
        오돔.header.frame_id, 오돔.child_frame_id = "odom", "base_link"
        오돔.pose.pose.position.x, 오돔.pose.pose.position.y = float(x), float(y)
        오돔.pose.pose.orientation.z, 오돔.pose.pose.orientation.w = qz, qw
        self.오돔.publish(오돔)

        거리 = 기록["ranges"][k]
        스캔 = LaserScan()
        스캔.header.stamp = stamp
        스캔.header.frame_id = "laser"
        스캔.angle_min = 0.0
        스캔.angle_increment = 2 * math.pi / len(거리)
        스캔.angle_max = 스캔.angle_increment * (len(거리) - 1)
        스캔.scan_time = 0.1
        스캔.range_min, 스캔.range_max = 0.05, 8.0
        스캔.ranges = [float("inf") if math.isnan(r) else float(r) for r in 거리]
        self.스캔.publish(스캔)

    def 보고(self) -> None:
        try:
            변환 = self.버퍼.lookup_transform("map", "odom", Time(), Duration(seconds=1.0))
        except Exception as 오류:      # 루프가 안 닫히거나 slam_toolbox가 죽었으면 여기로 온다
            print(f"map → odom을 읽지 못함: {오류}", flush=True)
            return
        tr, r = 변환.transform.translation, 변환.transform.rotation
        각 = 2 * math.atan2(r.z, r.w)
        이상 = 기록["ideal_map_odom"]
        print(f"slam_toolbox의 map → odom: x {tr.x:.3f}m, y {tr.y:.3f}m, 각 {math.degrees(각):.1f}도", flush=True)
        print(f"이상적인 map → odom    : x {이상[0]:.3f}m, y {이상[1]:.3f}m, 각 {math.degrees(이상[2]):.1f}도", flush=True)


def main() -> None:
    rclpy.init()
    노드 = 재생()
    while rclpy.ok() and not 노드.끝:
        rclpy.spin_once(노드, timeout_sec=0.05)
    노드.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
