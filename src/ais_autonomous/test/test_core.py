"""ROS 없이 핵심 알고리즘만 검사하는 테스트."""
import math

import numpy as np
import pytest

from ais_autonomous.core import behavior, control, perception, planning, vision, world
from ais_autonomous.core.geometry import nearest_index, resample, to_map, to_vehicle
from ais_autonomous.core.localization import EKF


def track_path():
    return np.array([world.on_track(s)[:2] for s in np.arange(0, world.LENGTH, 0.5)])


def test_transform_roundtrip():
    pts = np.array([[1.0, 2.0], [-3.0, 0.5]])
    pose = (4.0, -2.0, 1.1)
    assert np.allclose(to_vehicle(to_map(pts, pose), pose), pts)


@pytest.mark.parametrize('name', ['pure_pursuit', 'stanley'])
@pytest.mark.parametrize('offset', [1.0, -1.0])
def test_steering_follows_track(name, offset):
    path = track_path()
    x, y, yaw = world.on_track(5.0, offset)
    car = world.BicycleModel(x, y, yaw)
    law = getattr(control, name)
    for i in range(1500):
        car.step(5.0, law(path, car.pose, car.v, car.wheelbase), 0.02)
        if i > 400:
            assert abs(world.signed_distance(car.x, car.y)) < 0.5


def test_pid_converges():
    pid, v = control.PID(1.0, 0.2, 0.0, 3.0), 0.0
    for _ in range(1000):
        v += pid.update(5.0 - v, 0.05) * 0.05
    assert v == pytest.approx(5.0, abs=0.05)


def test_speed_limit_stops_at_path_end():
    path = resample([[0, 0], [30, 0]], 0.5)
    assert control.path_speed_limit(path, (0, 0, 0), 6.0) == pytest.approx(6.0)
    assert control.path_speed_limit(path, (29.8, 0, 0), 6.0) == 0.0


def test_astar_avoids_obstacle():
    occ, origin = world.occupancy()
    grid = planning.GridMap(occ, 0.5, origin)
    ox, oy, _ = world.on_track(30)
    blocked = grid.with_obstacles([(ox, oy, 1.0)])
    start, goal = world.on_track(5)[:2], world.on_track(55)[:2]
    path = planning.smooth_path(planning.astar(blocked, start, goal), blocked)
    assert blocked.distance_at(path).min() >= 1.2
    assert math.dist(path[-1], goal) < 1.0


def test_astar_returns_none_when_closed():
    occ = np.zeros((40, 40), bool)
    occ[:, 20] = True
    assert planning.astar(planning.GridMap(occ, 0.5, (0, 0)), (2, 5), (18, 5)) is None


def test_tracker_estimates_velocity():
    tracker = perception.Tracker()
    for i in range(60):
        tracks = tracker.update([(3.0 * i * 0.1, 0.0, 1.0)], i * 0.1)
    assert len(tracks) == 1
    assert tracks[0].vx == pytest.approx(3.0, abs=0.1)


def test_scan_cluster_finds_circle():
    pose = world.on_track(5)
    ox, oy, _ = world.on_track(17)
    ranges = world.raycast(pose, [(ox, oy, 1.0)])
    pts = perception.scan_to_points(ranges, -math.pi, 2 * math.pi / 360, 0.1, 40)
    pts = pts[np.abs(pts[:, 1]) < 3.0]
    found = min(perception.cluster(pts), key=lambda c: abs(c[0] - 12.0))
    assert math.hypot(found[0] - 12.0, found[1]) < 1.0


def test_ekf_corrects_drift():
    rng = np.random.default_rng(0)
    ekf, truth = EKF(1.0, -1.0, 0.2), np.zeros(3)
    for i in range(3000):
        truth += [5 * math.cos(truth[2]) * 0.02, 5 * math.sin(truth[2]) * 0.02, 0.1 * 0.02]
        ekf.predict(5.1, 0.1 + 0.02, 0.02)  # 속도 2% 오차, 자이로 바이어스 0.02
        if i % 10 == 0:
            ekf.update_position(*(truth[:2] + rng.normal(0, 0.3, 2)), 0.3)
    assert math.dist(ekf.pose[:2], truth[:2]) < 0.6
    assert not ekf.update_position(truth[0] + 50, truth[1], 0.3)


@pytest.mark.parametrize('s', [5.0, 70.0, 100.0])
@pytest.mark.parametrize('lateral', [0.0, 0.5, -0.5])
def test_lane_detection(s, lateral):
    cam = vision.CameraModel()
    pose = world.on_track(s, lateral)
    lane, _ = vision.LaneDetector(cam).detect(world.CameraRenderer(cam).render(pose, []))
    assert lane is not None
    path = to_map(lane.path(), pose)[10:20]  # 5~10 m 앞
    assert np.abs(world.signed_distance(path[:, 0], path[:, 1])).max() < 0.35


@pytest.mark.parametrize('state', ['red', 'yellow', 'green'])
@pytest.mark.parametrize('distance', [12.0, 20.0, 35.0])
def test_traffic_light(state, distance):
    cam = vision.CameraModel()
    pose, light = world.on_track(140), world.on_track(140 + distance)
    img = world.CameraRenderer(cam).render(pose, [], (*light, state))
    found, d = vision.detect_traffic_light(img, cam.focal)
    assert found == state
    assert d + cam.mount_x == pytest.approx(distance, rel=0.25)


def test_no_false_traffic_light():
    cam = vision.CameraModel()
    img = world.CameraRenderer(cam).render(world.on_track(5), [(-10, -30, 1.0)])
    assert vision.detect_traffic_light(img, cam.focal)[0] == 'none'


def test_find_lead_ignores_other_lane():
    path = resample([[0, 0], [60, 0]], 0.5)
    lead = behavior.find_lead(path, (0, 0, 0), [(20, 0, 1, 3, 0), (10, 5, 1, 0, 0)])
    assert lead.gap == pytest.approx(15.7, abs=0.5)
    assert lead.speed == pytest.approx(3.0)


def test_behavior_red_light_and_yellow_commit():
    b = behavior.BehaviorPlanner()
    assert b.update(True, 6.0, None, ('green', 20), False, .1, 0)[0] == 'CRUISE'
    assert b.update(True, 6.0, None, ('red', 20), False, .1, .1)[0] == 'STOP_LIGHT'
    assert b.update(True, 0.0, None, ('red', 11), False, .1, .2)[1] == 0.0
    assert b.update(True, 0.0, None, ('green', 11), False, .1, .3)[0] == 'CRUISE'
    late = behavior.BehaviorPlanner()  # 너무 가까우면 급정거하지 않고 통과
    assert late.update(True, 6.0, None, ('yellow', 13), False, .1, 0)[0] == 'CRUISE'


def test_corridor_distance_on_curve():
    r = 15.0
    a = math.radians(40)
    on_arc = (r * math.sin(a), r - r * math.cos(a))
    assert behavior.corridor_distance([on_arc], 1 / r) == pytest.approx(r * a - 3.3, abs=.05)
    mirrored = (on_arc[0], -on_arc[1])
    assert behavior.corridor_distance([mirrored], -1 / r) == pytest.approx(r * a - 3.3, abs=.05)
    assert behavior.corridor_distance([(10, 0)], 1 / r) == math.inf


def test_emergency_brake_latches():
    aeb = behavior.EmergencyBrake()
    assert not aeb.update(20.0, 6.0, 0.0)
    assert aeb.update(4.0, 6.0, 0.1)
    assert aeb.update(20.0, 0.0, 0.2)
    assert not aeb.update(20.0, 0.0, 1.3)
