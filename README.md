# Ais-project-ROS2

ROS2 Jazzy + Python으로 만든 자율주행 기본 스택입니다. 시뮬레이터가 들어 있어 차량 없이도 바로 돌려볼 수 있습니다.

## 실행

[pixi](https://pixi.sh)를 설치하면 ROS2를 따로 깔지 않아도 됩니다. macOS(Apple Silicon)와 Linux용 설정이 들어 있으며, 실행 확인은 Linux에서만 했습니다.

```bash
curl -fsSL https://pixi.sh/install.sh | sh   # 처음 한 번
pixi run build   # 빌드
pixi run sim     # 시뮬레이터 + RViz (A* 경로 주행)
pixi run lane    # 차선 유지 주행
pixi run test    # 알고리즘 테스트
```

이미 ROS2가 설치된 Ubuntu라면 다음과 같이 실행합니다.

```bash
rosdep install --from-paths src -y --ignore-src
colcon build --symlink-install && source install/setup.bash
ros2 launch ais_autonomous sim.launch.py
```

RViz의 **2D Goal Pose**로 도로 위를 찍으면 순환을 멈추고 그곳으로 갑니다.

YOLO 객체 인식은 다른 터미널에서 `pixi run -e yolo yolo`로 켭니다. 처음 실행할 때 모델을 내려받습니다. (ultralytics는 AGPL-3.0 라이선스)

## 기능

| 분야 | 기능 | 코드 |
|---|---|---|
| 인지 | 차선 인식 (버드아이뷰 + 슬라이딩 윈도우) | `core/vision.py` |
| 인지 | 신호등 색과 거리 인식 (HSV) | `core/vision.py` |
| 인지 | 라이다 군집화, 장애물 추적과 속도 추정 | `core/perception.py` |
| 인지 | YOLO 객체 인식 (선택) | `nodes/yolo_node.py` |
| 위치 | EKF (휠 속도 + IMU + GPS) | `core/localization.py` |
| 계획 | A* 경로 계획, 정지 장애물 회피 | `core/planning.py` |
| 판단 | 상태 기계, 앞차 간격 유지(ACC), 신호 정지, 보행자 감속 | `core/behavior.py` |
| 제어 | Pure Pursuit, Stanley, PID, 커브 감속 | `core/control.py` |
| 안전 | 긴급 제동(AEB), 센서와 명령 끊김 감지 | `nodes/safety_node.py` |

`core/`는 ROS 없이도 쓸 수 있는 순수 알고리즘이고, `nodes/`는 이를 ROS 토픽에 연결합니다.

## 토픽 흐름

```
camera/image_raw -> vision ----> lane/center, traffic_light/*
scan ------------> obstacles --> obstacles
odom, imu, gps/pose -> localization -> localization/odom, TF

map, obstacles, lane/center -> planner    -> plan
plan, obstacles, 신호등      -> behavior   -> behavior/target_speed
plan, target_speed          -> controller -> cmd_vel_raw
cmd_vel_raw, scan           -> safety     -> cmd_vel -> 차량
```

`cmd_vel`은 `linear.x`가 속도(m/s), `angular.z`가 회전 속도(rad/s)입니다.

## 실제 차량에 연결하기

1. 차량 드라이버가 위의 센서 토픽(`scan`, `odom`, `imu`, `gps/pose`, `camera/image_raw`, `map`)을 내보내고 `cmd_vel`을 받게 합니다. `gps/pose`는 위경도가 아닌 `map` 좌표계의 위치(m)입니다.
2. `config/params.yaml`의 차체 크기, 카메라, 라이다, 경유지 값을 차량에 맞게 바꿉니다.
3. `ros2 launch ais_autonomous autonomy.launch.py`로 시뮬레이터 없이 실행합니다.

**주의:** 시뮬레이터에서만 검증했습니다. 처음에는 바퀴를 띄운 상태에서 시험하고, `cruise_speed`를 낮추고, 별도의 비상 정지 장치를 준비하세요.

## 한계

- 후진과 자동 주차는 없습니다. 장애물에 너무 가까이 멈추면 스스로 빠져나오지 못합니다.
- 차선 유지 모드는 장애물을 피하지 않고 그 뒤에 멈춥니다.
- 신호등 인식은 색 기반이라 실제 도로의 후미등이나 간판을 신호로 착각할 수 있습니다.
- 지도 만들기(SLAM)는 없습니다. 필요하면 `slam_toolbox`를 함께 쓰세요.
