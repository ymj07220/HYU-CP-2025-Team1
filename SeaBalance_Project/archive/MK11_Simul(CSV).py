import numpy as np
import random as rd
import csv
import os
import time # time 모듈 추가


try:
    import control as ct

    HAS_CONTROL_LIB = True
except ImportError:
    HAS_CONTROL_LIB = False
    print("Warning: 'control' library not found. Performance decreases at short lengths.")


from vpython import *
file_name = "crane_data_log.csv"

print("Initializing Dual Crane Comparison Simulator...")

def save_simulation_log(log_data: list, file_name: str):
    """
    MK10 시뮬레이션 결과를 CSV 파일로 저장합니다.
    
    Args:
        log_data (list): 시뮬레이션 데이터가 담긴 리스트. 각 요소는 한 타임스텝의 데이터를 담고 있어야 합니다.
                         예: [['Time (s)', 'Trolley Force u_x (N)', 'Swing Angle th_x (rad)'], ...]
        file_name (str): 저장할 파일 이름 ("crane_data_log.csv" 등)
    """
    
    # 1. 헤더 정의 (시뮬레이터의 출력 변수 이름과 일치해야 합니다.)
    fieldnames = ['Time (s)', 'Trolley Force u_x (N)', 'Swing Angle th_x (rad)']

    # 2. 파일 저장 로직
    try:
        # 'w' 모드로 열어 기존 내용을 덮어쓰고 새로운 데이터를 기록합니다.
        with open(file_name, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            
            # 헤더(Header) 작성
            writer.writerow(fieldnames)
            
            # 데이터 행 작성
            for row in log_data:
                # 'row'는 [시간, u_x, th_x]와 같은 형태의 리스트여야 합니다.
                writer.writerow(row)
                
        # 파일 저장 성공 메시지
        print(f"\n[INFO] Simulation data successfully saved to: {os.path.abspath(file_name)}")
        print(f"[INFO] Total {len(log_data)} data rows saved.")
        
    except Exception as e:
        print(f"\n[ERROR] Failed to save simulation data: {e}")


# ==========================================
# 1. 공통 물리 파라미터 및 설정
# ==========================================
RAIL_SPAN_X = 60.0
RAIL_LENGTH_Z = 180.0
LEG_WIDTH = 5.0


# 두 크레인의 간격 설정
CRANE_OFFSET_X = 90.0  # 두 크레인 사이의 거리


LIMIT_X = (RAIL_SPAN_X / 2) - LEG_WIDTH - 2.0
LIMIT_Z = (RAIL_LENGTH_Z / 2) - 6.0


M_trolley = 2000.0
M_bridge = 20000.0
m_load = 10000.0
g = 9.81
b_fric = 1.0


# [바람 공통 변수]
current_wind_vx = 0.0
current_wind_vz = 0.0
gust_vx = 0.0
gust_vz = 0.0
WIND_STEP = 5.0
MAX_WIND_SPEED = 50.0
GUST_DECAY = 0.95
TURBULENCE_MAG = 1.0
WIND_FORCE_COEFF = 20.0


# ==========================================
# 2. 물리 모델 함수 정의
# ==========================================


# [모델 A] 속도 무제한 (Unlimited Physics)
def physics_unlimited(state, u, wind_velocity, M_sys, C_drag_load, current_L, dL_dt):
    p, v, th, w = state
    sin_t, cos_t = np.sin(th), np.cos(th)

    # 단순한 바람 모델
    wind_force = WIND_FORCE_COEFF * wind_velocity * abs(wind_velocity)
    drag_torque = -C_drag_load * w
    coriolis_torque = -2 * m_load * current_L * dL_dt * w

    M_mat = np.array([
        [M_sys + m_load, m_load * current_L * cos_t],
        [m_load * current_L * cos_t, m_load * (current_L ** 2)]
    ])

    F_vec = np.array([
        u - b_fric * v + m_load * current_L * sin_t * (w ** 2),
        -m_load * g * current_L * sin_t + wind_force * current_L * cos_t + drag_torque + coriolis_torque
    ])

    try:
        acc = np.linalg.solve(M_mat, F_vec)
    except:
        acc = np.array([0, 0])

    return np.array([v, acc[0], w, acc[1]])


# [모델 B] 속도 제한 및 현실적 마찰 (Realistic/Limited Physics - MK11)
C_AERO_DRAG = 80.0
C_JOINT_FRIC = 10.0


def physics_limited(state, u, wind_velocity, M_sys, current_L, dL_dt, max_velocity):
    p, v, th, w = state
    sin_t, cos_t = np.sin(th), np.cos(th)

    # 접선 속도 기반 공기저항 (회전 억제)
    v_tangential = current_L * w
    tau_aero = -C_AERO_DRAG * v_tangential * abs(v_tangential) * current_L

    # 바람의 토크 효과
    f_wind = WIND_FORCE_COEFF * wind_velocity * abs(wind_velocity)
    tau_wind = f_wind * current_L * cos_t

    drag_torque_joint = -C_JOINT_FRIC * w
    coriolis_torque = -2 * m_load * current_L * dL_dt * w

    # Soft Speed Limit (역기전력 브레이킹)
    BRAKING_GAIN = 10000.0
    effective_u = u
    if v > max_velocity:
        effective_u = -BRAKING_GAIN * (v - max_velocity)
    elif v < -max_velocity:
        effective_u = -BRAKING_GAIN * (v + max_velocity)

    M_mat = np.array([
        [M_sys + m_load, m_load * current_L * cos_t],
        [m_load * current_L * cos_t, m_load * (current_L ** 2)]
    ])

    F_vec = np.array([
        effective_u - b_fric * v + m_load * current_L * sin_t * (w ** 2),
        -m_load * g * current_L * sin_t + tau_aero + tau_wind + drag_torque_joint + coriolis_torque
    ])

    try:
        acc = np.linalg.solve(M_mat, F_vec)
    except:
        acc = np.array([0, 0])

    # For safety, returning the derivatives [v, acc_x, w, acc_theta]
    return np.array([v, acc[0], w, acc[1]])


# [LQR 설계 함수 - 공통 사용]
def design_lqr(M_sys, length_val, dL_dt_val):
    calc_L = max(length_val, 1.0)
    damping_term = -2 * dL_dt_val / calc_L
    A = np.array([
        [0, 1, 0, 0],
        [0, -b_fric / M_sys, (m_load * g) / M_sys, 0],
        [0, 0, 0, 1],
        [0, -b_fric / (M_sys * calc_L), -(M_sys + m_load) * g / (M_sys * calc_L), damping_term]
    ])
    B = np.array([[0], [1 / M_sys], [0], [-1 / (M_sys * calc_L)]])
    Q = np.diag([100.0, 10.0, 2000000.0, 5000.0])
    R = np.array([[0.0001]])

    if HAS_CONTROL_LIB:
        try:
            K, _, _ = ct.lqr(A, B, Q, R)
            return K
        except:
            pass
    base_K = np.array([[-1000.0, -700.0, 40000.0, 12000.0]])
    ratio = 30.0 / calc_L
    scale_factor = np.array([1.0, 1.0, ratio, ratio])
    return base_K * scale_factor


# ==========================================
# 3. 환경 및 시각화 객체 생성
# ==========================================
scene = canvas(
    title='<b> MK10 (파랑색) vs. MK11 (주황)</b><br>왼쪽: 무제한 속도 (MK10) | 오른쪽: 속도제한 & 공기저항 (MK11)<br><b>같은 입력값 가능 (WASD + Arrows)</b>',
    width=1920, height=1080,
    background=vector(0.5, 0.7, 0.9),
    center=vector(0, 10, 0)
)
# 카메라 위치 조정 (두 크레인이 다 보이게)
scene.camera.pos = vector(40, 100, 180)
scene.camera.axis = vector(-40, -100, -180)


ground_level = 0
quay_edge = 60


# 바닥을 넓게 확장 (두 크레인 수용)
ground = box(pos=vector((quay_edge - 250) / 2, ground_level - 1, 0),
             size=vector(250 + quay_edge, 2, RAIL_LENGTH_Z + 40), color=vector(0.3, 0.3, 0.35))
sea_level = ground_level - 3
sea = box(pos=vector(quay_edge + 80, sea_level - 1, 0), size=vector(160, 2, RAIL_LENGTH_Z + 100),
          color=vector(0, 0.2, 0.5), opacity=0.8, shininess=0.8)
quay_wall = box(pos=vector(quay_edge, ground_level - 4, 0), size=vector(2, 8, RAIL_LENGTH_Z + 40),
                color=color.gray(0.4))


# [함수] 크레인 세트 생성기
def create_crane_visuals(offset_pos, color_theme):
    """특정 위치(offset_pos)에 크레인 비주얼 객체들을 생성하여 반환"""
    cx, cy, cz = offset_pos.x, offset_pos.y, offset_pos.z

    # 1. 레일
    rail_y = ground_level + 0.2
    for x_pos in [-RAIL_SPAN_X / 2, RAIL_SPAN_X / 2]:
        box(pos=vector(cx + x_pos, rail_y, cz), size=vector(0.5, 0.4, RAIL_LENGTH_Z), color=color.gray(0.2))
        for z in range(int(-RAIL_LENGTH_Z / 2), int(RAIL_LENGTH_Z / 2), 4):
            box(pos=vector(cx + x_pos, ground_level + 0.05, cz + z), size=vector(2, 0.1, 1), color=color.black)

    # 2. 다리 및 구조물 생성 함수 (내부)
    def make_truss(start, end, w, col):
        parts = []
        vec = end - start
        parts.append(cylinder(pos=start + vector(0, 0, w / 2), axis=vec, radius=0.4, color=col))
        parts.append(cylinder(pos=start + vector(0, 0, -w / 2), axis=vec, radius=0.4, color=col))
        # 간단한 트러스
        steps = 4
        step_vec = vec / steps
        for i in range(steps):
            p1 = start + step_vec * i + vector(0, 0, w / 2)
            p2 = start + step_vec * (i + 1) + vector(0, 0, -w / 2)
            p3 = start + step_vec * i + vector(0, 0, -w / 2)
            p4 = start + step_vec * (i + 1) + vector(0, 0, w / 2)
            parts.append(cylinder(pos=p1, axis=p2 - p1, radius=0.2, color=col * 0.8))
            parts.append(cylinder(pos=p3, axis=p4 - p3, radius=0.2, color=col * 0.8))
        return parts

    parts = []
    leg_h = 30.0 + 8
    top_y = rail_y + leg_h
    leg_spread_z = 8
    off_x = RAIL_SPAN_X / 2

    # 하부 구동부
    for x_side in [-off_x, off_x]:
        parts.append(box(pos=vector(cx + x_side, rail_y + 0.8, cz), size=vector(2, 1.6, 14), color=color.gray(0.3)))

    # 다리 (Truss Legs)
    parts.extend(
        make_truss(vector(cx - off_x, rail_y + 1.6, cz), vector(cx - off_x + 2, top_y, cz), leg_spread_z, color_theme))
    parts.extend(
        make_truss(vector(cx + off_x, rail_y + 1.6, cz), vector(cx + off_x - 2, top_y, cz), leg_spread_z, color_theme))

    # 상부 빔 (Beam)
    beam_len = RAIL_SPAN_X + 25
    beam_h = 2.5
    parts.append(
        box(pos=vector(cx, top_y + beam_h / 2, cz + 1.5), size=vector(beam_len, beam_h, 0.8), color=color_theme))
    parts.append(
        box(pos=vector(cx, top_y + beam_h / 2, cz - 1.5), size=vector(beam_len, beam_h, 0.8), color=color_theme))

    bridge_deck_y = top_y
    bridge = compound(parts)

    # 3. 트롤리
    trolley_y_level = bridge_deck_y + 1.8
    trolley = compound([
        box(pos=vector(0, 0, 0), size=vector(4, 1.0, 3.5), color=vector(0.1, 0.1, 0.4)),
        box(pos=vector(0, 0.8, 0), size=vector(2.5, 1.2, 2.5), color=color.gray(0.7))
    ])
    trolley.pos = vector(cx, trolley_y_level, cz)

    # 4. 화물 (Spreader + Container)
    spreader = box(pos=vector(cx, trolley_y_level - 10, cz), size=vector(3.1, 0.4, 3.1), color=vector(1, 0.8, 0))
    container = box(pos=vector(cx, trolley_y_level - 12, cz), size=vector(3, 3, 6),
                    color=color_theme * 0.7)  # 컨테이너 색을 테마색으로

    wires = [cylinder(radius=0.04, color=color.white) for _ in range(4)]

    # 상태 표시 라벨
    status_label = label(pos=vector(cx, top_y + 15, cz), text="Ready", height=12, box=True, opacity=0.5)

    return {
        "bridge": bridge, "trolley": trolley, "spreader": spreader, "container": container, "wires": wires,
        "base_x": cx, "base_z": cz, "deck_y": bridge_deck_y, "trolley_y": trolley_y_level, "label": status_label
    }


# === 시각화 인스턴스 생성 ===
# 1. Unlimited Crane (왼쪽, 내륙쪽, 파란색 계열) - MK10
crane_ul = create_crane_visuals(vector(-CRANE_OFFSET_X, 0, 0), vector(0.2, 0.4, 0.8))
crane_ul["label"].text = "UNLIMITED SPEED (MK10)"


# 2. Limited Crane (오른쪽, 안벽쪽, 주황색 계열) - MK11
crane_lim = create_crane_visuals(vector(0, 0, 0), vector(0.8, 0.4, 0.2))
crane_lim["label"].text = "REALISTIC LIMITS (MK11)"


# 3. 선박 (기존 위치 유지)
def create_ship():
    parts = []
    hull_len = 140
    hull_w = 30
    hull_h = 12
    ship_x = quay_edge + 25
    parts.append(
        box(pos=vector(ship_x, sea_level + 2, 0), size=vector(hull_w, hull_h, hull_len), color=vector(0.4, 0.1, 0.1)))
    parts.append(box(pos=vector(ship_x, sea_level + hull_h / 2 + 1, 0), size=vector(hull_w + 2, 2, hull_len + 2),
                     color=color.black))
    parts.append(
        box(pos=vector(ship_x, sea_level + 15, -hull_len / 2 + 15), size=vector(25, 15, 20), color=color.white))
    cnt_colors = [color.blue, color.orange, color.red]
    start_z = -hull_len / 2 + 40
    for r in range(3):
        for c in range(5):
            stack = rd.randint(1, 3)
            cx = ship_x - 8 + r * 8
            cz = start_z + c * 14
            for h in range(stack):
                parts.append(box(pos=vector(cx, sea_level + hull_h / 2 + 3.5 + h * 3, cz), size=vector(3, 3, 12),
                                 color=rd.choice(cnt_colors)))
    return compound(parts)


ship = create_ship()


# 타겟 표시 마커 (두 크레인 각각 표시)
target_marker_ul = box(pos=vector(crane_ul["base_x"], 0.2, 0), size=vector(4, 0.2, 4), color=color.cyan, opacity=0.5)
target_marker_lim = box(pos=vector(crane_lim["base_x"], 0.2, 0), size=vector(4, 0.2, 4), color=color.orange,
                        opacity=0.5)


wind_arrow = arrow(pos=vector(0, 40, 0), axis=vector(10, 0, 0), color=color.yellow, visible=False)


# --------------------------------------
# [PLOT] 시뮬레이션 결과 그래프 추가
# --------------------------------------
plot = graph(
    title='<b>MK10 (무제한) 시뮬레이션 결과</b><br>빨강: 트롤리 힘 (u_x) / 10000 | 파랑: 흔들림 각도 (th_x) * 1000',
    xtitle='Time (s)', ytitle='Scaled Value',
    width=600, height=300, 
    align='right'
)

# 1. 트롤리 힘 (u_x)
plot_ux = gcurve(
    graph=plot, 
    color=color.red, 
    label='Trolley Force u_x (10k N)'
)

# 2. 흔들림 각도 (th_x)
plot_thx = gcurve(
    graph=plot, 
    color=color.blue, 
    label='Swing Angle th_x (mrad)'
)
# --------------------------------------


# ==========================================
# 4. 시뮬레이션 상태 변수 초기화
# ==========================================
# 공통 제어 변수
target_local_x = 0.0  # 각 크레인의 base_x 기준 상대 좌표
target_local_z = 0.0
L_current = 30.0
HOIST_SPEED = 1.5
LAST_CALC_L = 30.0
LAST_CALC_DL = 0.0

# [데이터 로깅 변수 초기화]
current_time = 0.0
data_log = [] # 시뮬레이션 데이터를 저장할 통합 리스트
logging_active = False # <<-- 전역 변수 초기화: UnboundLocalError 해결
# ------------------------------------

# [Crane 1: Unlimited] 상태
# State: [pos, vel, theta, omega]
state_ul_x = np.array([0.0, 0.0, 0.0, 0.0])
state_ul_z = np.array([0.0, 0.0, 0.0, 0.0])


# [Crane 2: Limited] 상태
state_lim_x = np.array([0.0, 0.0, 0.0, 0.0])
state_lim_z = np.array([0.0, 0.0, 0.0, 0.0])


# LQR 게인 (초기화)
K_x = design_lqr(M_trolley, L_current, 0.0)
K_z = design_lqr(M_bridge + M_trolley, L_current, 0.0)


# 키보드 입력 처리
keys_down = set()


def on_keydown(evt):
    global current_wind_vx, current_wind_vz, gust_vx, gust_vz, data_log, logging_active # <<-- 전역 변수 선언에 추가
    keys_down.add(evt.key)

    # 바람 제어
    if evt.key == 'left': current_wind_vx -= WIND_STEP
    if evt.key == 'right': current_wind_vx += WIND_STEP
    if evt.key == 'up': current_wind_vz -= WIND_STEP
    if evt.key == 'down': current_wind_vz += WIND_STEP

    current_wind_vx = np.clip(current_wind_vx, -MAX_WIND_SPEED, MAX_WIND_SPEED)
    current_wind_vz = np.clip(current_wind_vz, -MAX_WIND_SPEED, MAX_WIND_SPEED)

    if evt.key == 'r':  # Reset Wind
        current_wind_vx = 0.0;
        current_wind_vz = 0.0;
        gust_vx = 0.0;
        gust_vz = 0.0
    if evt.key == 'g':  # Gust
        gust_vx = rd.uniform(-30, 30);
        gust_vz = rd.uniform(-30, 30)

    # 5. [수정] 로깅 시작/중지 ('l')
    if evt.key == 'l':
        if not logging_active:
            logging_active = True
            data_log.clear() # 새 로깅 시작 시 이전 데이터 삭제
            print(f"\n▶️ Logging started. Data is being collected. Press 'l' again to stop and save CSV.")
        else:
            logging_active = False
            # 로깅이 중지되면 데이터를 저장
            save_simulation_log(data_log, file_name)
            # data_log.clear() # 저장 후 데이터를 유지할 수도 있지만, 새로운 로그를 위해 비워둡니다.
            print(f"\n⏸️ Logging stopped. Data saved to '{file_name}'.")

def on_keyup(evt):
    if evt.key in keys_down: keys_down.remove(evt.key)


scene.bind('keydown', on_keydown)
scene.bind('keyup', on_keyup)


def mix_colors(c1, c2, r):
    return c1 * (1 - r) + c2 * r


# ==========================================
# 5. 메인 루프
# ==========================================
dt = 0.01

while True:
    rate(1 / dt)

    # 1. 입력 처리 (이동 & 호이스트)
    move_spd = 15.0 * dt
    if 'w' in keys_down: target_local_z -= move_spd
    if 's' in keys_down: target_local_z += move_spd
    if 'a' in keys_down: target_local_x -= move_spd
    if 'd' in keys_down: target_local_x += move_spd

    target_local_x = np.clip(target_local_x, -LIMIT_X, LIMIT_X)
    target_local_z = np.clip(target_local_z, -LIMIT_Z, LIMIT_Z)

    dL_dt = 0.0
    if 'shift' in keys_down:
        dL_dt = -HOIST_SPEED
    elif 'ctrl' in keys_down:
        dL_dt = HOIST_SPEED

    # 줄 길이 업데이트 (두 크레인 공통 적용)
    next_L = L_current + dL_dt * dt
    if next_L < 5.0:
        next_L = 5.0; dL_dt = 0
    elif next_L > (crane_ul["trolley_y"] - ground_level - 4):
        next_L = (crane_ul["trolley_y"] - ground_level - 4); dL_dt = 0
    L_current = next_L

    # 타겟 마커 업데이트
    target_marker_ul.pos = vector(crane_ul["base_x"] + target_local_x, ground_level + 0.1, target_local_z)
    target_marker_lim.pos = vector(crane_lim["base_x"] + target_local_x, ground_level + 0.1, target_local_z)

    # 2. LQR 게인 업데이트
    if abs(L_current - LAST_CALC_L) > 0.5 or abs(dL_dt - LAST_CALC_DL) > 0.1:
        K_x = design_lqr(M_trolley, L_current, dL_dt)
        K_z = design_lqr(M_bridge + M_trolley, L_current, dL_dt)
        LAST_CALC_L = L_current;
        LAST_CALC_DL = dL_dt

    # 3. 바람 계산
    gust_vx *= GUST_DECAY;
    gust_vz *= GUST_DECAY
    turb_vx = rd.uniform(-TURBULENCE_MAG, TURBULENCE_MAG)
    turb_vz = rd.uniform(-TURBULENCE_MAG, TURBULENCE_MAG)
    total_vx = np.clip(current_wind_vx + gust_vx + turb_vx, -MAX_WIND_SPEED, MAX_WIND_SPEED)
    total_vz = np.clip(current_wind_vz + gust_vz + turb_vz, -MAX_WIND_SPEED, MAX_WIND_SPEED)
    total_spd = sqrt(total_vx ** 2 + total_vz ** 2)

    # ----------------------------------------------------
    # [CRANE 1: UNLIMITED] 시뮬레이션 (MK10)
    # ----------------------------------------------------
    # 제어 입력 계산 (Unlimited)
    u_ul_x = -np.dot(K_x, state_ul_x - np.array([target_local_x, 0, 0, 0])).item()
    u_ul_z = -np.dot(K_z, state_ul_z - np.array([target_local_z, 0, 0, 0])).item()
    u_ul_x = np.clip(u_ul_x, -300000, 300000)
    u_ul_z = np.clip(u_ul_z, -800000, 800000)
    
    # X축 흔들림 각도 (th_x)
    th_ul_x = state_ul_x[2]


    # *** [수정] 데이터 로깅 및 플롯 업데이트 (logging_active 플래그 사용) ***
    if logging_active: 
        # 1. 로깅 리스트에 추가 (Time, Force, Angle)
        data_log.append([current_time, u_ul_x, th_ul_x])
        
        # 2. VPython 그래프 업데이트 (스케일 조정)
        # 트롤리 힘 (N)을 10k N 단위로 표시 (u_x / 10000)
        plot_ux.plot(current_time, u_ul_x / 10000.0) 
        # 흔들림 각도 (rad)를 mrad 단위로 표시 (th_x * 1000)
        plot_thx.plot(current_time, th_ul_x * 1000.0) 
    
    # 물리 스텝 (Unlimited)
    k_ul_x = physics_unlimited(state_ul_x, u_ul_x, total_vx, M_trolley, 5.0, L_current, dL_dt)
    state_ul_x += dt * k_ul_x
    k_ul_z = physics_unlimited(state_ul_z, u_ul_z, total_vz, M_bridge + M_trolley, 5.0, L_current, dL_dt)
    state_ul_z += dt * k_ul_z

    # 시간 업데이트
    current_time += dt


    # ----------------------------------------------------
    # [CRANE 2: LIMITED] 시뮬레이션 (MK11)
    # ----------------------------------------------------
    # 제어 입력 계산 (Limited) - 동일한 LQR 사용하지만 물리 반응이 다름
    u_lim_x = -np.dot(K_x, state_lim_x - np.array([target_local_x, 0, 0, 0])).item()
    u_lim_z = -np.dot(K_z, state_lim_z - np.array([target_local_z, 0, 0, 0])).item()
    # 입력 힘 클리핑 (모터 파워 제한)
    u_lim_x = np.clip(u_lim_x, -300000, 300000)
    u_lim_z = np.clip(u_lim_z, -800000, 800000)


    # 물리 스텝 (Limited) - MAX Velocity: Trolley=4.0, Bridge=2.0
    # physics_limited 함수는 [v, acc_x, w, acc_theta]를 반환함
    res_lim_x = physics_limited(state_lim_x, u_lim_x, total_vx, M_trolley, L_current, dL_dt, 4.0)
    res_lim_z = physics_limited(state_lim_z, u_lim_z, total_vz, M_bridge + M_trolley, L_current, dL_dt, 2.0)


    # 오일러 적분 (Limited) - derivatives [v, acc_x, w, acc_theta]
    # X축
    state_lim_x[1] += res_lim_x[1] * dt  # dVel/dt (Acc) -> Vel
    state_lim_x[0] += state_lim_x[1] * dt  # Vel -> Pos
    state_lim_x[3] += res_lim_x[3] * dt  # dOmega/dt (AngAcc) -> AngVel
    state_lim_x[2] += state_lim_x[3] * dt  # AngVel -> Angle
    # Z축
    state_lim_z[1] += res_lim_z[1] * dt
    state_lim_z[0] += state_lim_z[1] * dt
    state_lim_z[3] += res_lim_z[3] * dt
    state_lim_z[2] += state_lim_z[3] * dt


    # ----------------------------------------------------
    # 시각화 업데이트 함수
    # ----------------------------------------------------
    def update_visuals(crane_obj, st_x, st_z):
        px, vx, thx, wx = st_x
        pz, vz, thz, wz = st_z
        base_x, base_z = crane_obj["base_x"], crane_obj["base_z"]


        # 브릿지 및 트롤리 이동 (Base 위치 더하기)
        crane_obj["bridge"].pos.z = base_z + pz
        crane_obj["trolley"].pos = vector(base_x + px, crane_obj["trolley_y"], base_z + pz)


        # 화물 위치 계산
        c_x_global = base_x + px + L_current * np.sin(thx)
        c_z_global = base_z + pz + L_current * np.sin(thz)
        c_y_global = crane_obj["trolley_y"] - L_current * np.cos(thx) * np.cos(thz)


        crane_obj["container"].pos = vector(c_x_global, c_y_global - 2.0, c_z_global)
        crane_obj["spreader"].pos = crane_obj["container"].pos + vector(0, 1.7, 0)


        # 줄(Wire) 업데이트
        rope_vec = crane_obj["spreader"].pos - crane_obj["trolley"].pos
        crane_obj["spreader"].up = -rope_vec.norm()
        crane_obj["spreader"].axis = vector(0, 0, 1).cross(crane_obj["spreader"].up).cross(crane_obj["spreader"].up)
        crane_obj["container"].up = crane_obj["spreader"].up
        crane_obj["container"].axis = crane_obj["spreader"].axis


        t_off_x, t_off_z = 1.5, 1.0
        s_off_x, s_off_z = 1.5, 1.5


        # 트롤리 연결점 (Global)
        tr_pts = [
            crane_obj["trolley"].pos + vector(-t_off_x, -0.5, -t_off_z),
            crane_obj["trolley"].pos + vector(t_off_x, -0.5, -t_off_z),
            crane_obj["trolley"].pos + vector(-t_off_x, -0.5, t_off_z),
            crane_obj["trolley"].pos + vector(t_off_x, -0.5, t_off_z)
        ]


        offsets = [vector(-s_off_x, 0, -s_off_z), vector(s_off_x, 0, -s_off_z),
                   vector(-s_off_x, 0, s_off_z), vector(s_off_x, 0, s_off_z)]


        for i in range(4):
            # 스프레더 회전 적용된 연결점
            rot_pt = crane_obj["spreader"].pos + offsets[i].rotate(angle=thx, axis=vector(0, 0, 1)).rotate(angle=-thz,
                                                                                                        axis=vector(
                                                                                                            1, 0,
                                                                                                            0))
            crane_obj["wires"][i].pos = tr_pts[i]
            crane_obj["wires"][i].axis = rot_pt - tr_pts[i]


    # 두 크레인 모두 업데이트
    update_visuals(crane_ul, state_ul_x, state_ul_z)
    update_visuals(crane_lim, state_lim_x, state_lim_z)


    # UI 및 정보창 업데이트
    wind_label = f"풍속: {total_spd:.1f} m/s"
    if abs(gust_vx) > 1 or abs(gust_vz) > 1: wind_label += " [돌풍!!(GUST)]"


    # Unlimited 정보 (MK10)
    crane_ul["label"].text = (f"MK10(무제한)\n"
                              f"화물위치(x,z): {state_ul_x[0]:.1f}, {state_ul_z[0]:.1f}\n"
                              f"풍속(x,z): {current_wind_vx:.1f}, {current_wind_vz:.1f} m/s")


    # Limited 정보 (MK11)
    limit_warn = ""
    # state_lim_x[1]은 속도(v)
    if abs(state_lim_x[1]) > 3.9: limit_warn = "[MAX]"
    crane_lim["label"].text = (f"MK11(제한)\n"
                              f"트롤리 속도(x): {state_lim_x[1]:.1f} m/s {limit_warn}\n"
                              f"화물위치(x,z): {state_lim_x[0]:.1f}, {state_lim_z[0]:.1f}\n"
                              f"{wind_label}") # wind_label은 총합 풍속 (total_spd) 정보를 포함하도록 수정했습니다.


    # 바람 화살표 (Ship 근처에 표시)
    if total_spd > 2.0:
        wind_arrow.visible = True
        wind_arrow.pos = ship.pos + vector(0, 30, 0)
        wind_arrow.axis = vector(total_vx, 0, total_vz).norm() * (10 + total_spd * 0.5)
        # 색상 그라데이션
        if total_spd < 30:
            wind_arrow.color = mix_colors(color.white, color.yellow, total_spd / 30)
        else:
            wind_arrow.color = mix_colors(color.yellow, color.red, (total_spd - 30) / 20)
    else:
        wind_arrow.visible = False
