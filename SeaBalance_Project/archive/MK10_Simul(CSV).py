import numpy as np
import random as rd
import time # 데이터 기록을 위한 시간 모듈 추가
import csv # CSV 파일 저장을 위한 라이브러리 추가


# --- Control Library Check ---
try:
    import control as ct

    HAS_CONTROL_LIB = True
except ImportError:
    HAS_CONTROL_LIB = False
    print("Warning: 'control' library not found. Performance decreases at short lengths.")


from vpython import *


print("Initializing Port Simulator with Realistic Wind Model (m/s)...")


# ==========================================
# 1. 물리 파라미터 & 시스템 설정
# ==========================================
RAIL_SPAN_X = 60.0
RAIL_LENGTH_Z = 180.0
LEG_WIDTH = 5.0


LIMIT_X = (RAIL_SPAN_X / 2) - LEG_WIDTH - 2.0
LIMIT_Z = (RAIL_LENGTH_Z / 2) - 6.0


M_trolley = 2000.0
M_bridge = 20000.0
m_load = 10000.0
g = 9.81
b_fric = 1.0
C_drag_load = 5.0



# [변수] 줄 길이 및 호이스트
INITIAL_L = 30.0
L_current = INITIAL_L
HOIST_SPEED = 1.5
LAST_CALC_L = INITIAL_L
LAST_CALC_DL = 0.0


# [바람 제어 변수 - 단위: m/s]
current_wind_vx = 0.0  # 풍속 X (m/s)
current_wind_vz = 0.0  # 풍속 Z (m/s)
gust_vx = 0.0
gust_vz = 0.0


WIND_STEP = 5.0  # 화살표 한번 누를 때 증가량 (5 m/s)
MAX_WIND_SPEED = 50.0  # 지구 환경 최대 풍속 제한 (100 m/s)
GUST_DECAY = 0.95  # 돌풍 감쇠율
TURBULENCE_MAG = 1.0  # 평상시 난류 (m/s)


# 풍압 계수 (Force Coefficient)
WIND_FORCE_COEFF = 20.0


# [데이터 기록용 변수]
time_log = []
u_x_log = []
th_x_log = [] # 횡방향 스윙 각도(thx) 기록 리스트 추가
start_time = time.time()
LOGGING_DURATION = 10.0 # 데이터 기록 시간 (5초)
logging_active = False # 로깅 활성화 플래그
log_file_name = "crane_data_log.csv"


# ==========================================
# [핵심] LQR 게인 계산 함수
# ==========================================
def design_lqr(M_sys, length_val, dL_dt_val, Q_override=None):
    calc_L = max(length_val, 1.0)
    damping_term = -2 * dL_dt_val / calc_L

    A = np.array([
        [0, 1, 0, 0],
        [0, -b_fric / M_sys, (m_load * g) / M_sys, 0],
        [0, 0, 0, 1],
        [0, -b_fric / (M_sys * calc_L), -(M_sys + m_load) * g / (M_sys * calc_L), damping_term]
    ])

    B = np.array([[0], [1 / M_sys], [0], [-1 / (M_sys * calc_L)]])
    
    # Q_override가 None이 아니면 사용, 아니면 기본값 사용
    if Q_override is not None:
        Q = Q_override
    else:
        Q = np.diag([100.0, 10.0, 200000.0, 5000.0])
        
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


K_x = design_lqr(M_trolley, INITIAL_L, 0.0)
K_z = design_lqr(M_bridge + M_trolley, INITIAL_L, 0.0)


# ==========================================
# 2. 물리 모델 함수 (풍속 -> 힘 변환 추가)
# ==========================================
def physics_step_variable_L(state, u, wind_velocity, M_sys, C_drag_load, current_L, dL_dt):
    p, v, th, w = state
    sin_t, cos_t = np.sin(th), np.cos(th)

    # [바람의 힘 계산] F = Coeff * V * |V| (방향 유지하며 제곱)
    wind_force = WIND_FORCE_COEFF * wind_velocity * abs(wind_velocity)

    drag_torque = -C_drag_load * w
    coriolis_torque = -2 * m_load * current_L * dL_dt * w

    M_mat = np.array([
        [M_sys + m_load, m_load * current_L * cos_t],
        [m_load * current_L * cos_t, m_load * (current_L ** 2)]
    ])

    # 외란 항에 wind_force(N) 적용
    F_vec = np.array([
        u - b_fric * v + m_load * current_L * sin_t * (w ** 2) + wind_force, # 바람의 힘을 x방향에도 적용
        -m_load * g * current_L * sin_t + wind_force * current_L * cos_t + drag_torque + coriolis_torque
    ])

    try:
        acc = np.linalg.solve(M_mat, F_vec)
    except:
        acc = np.array([0, 0])

    return np.array([v, acc[0], w, acc[1]])


# ==========================================
# 3. 환경 구성
# ==========================================
scene = canvas(
    title='<b>Port Crane Simulator: Real-World Wind (m/s)</b><br>WASD: Move | Shift/Ctrl: Hoist<br><b>Arrows: Wind (Max 100m/s) | G: Gust | R: Reset</b>',
    width=1920, height=1080,
    background=vector(0.5, 0.7, 0.9),
    center=vector(0, 10, 0)
)
scene.camera.pos = vector(80, 60, 100)
scene.camera.axis = vector(-80, -60, -100)


ground_level = 0
quay_edge = 60
ground = box(pos=vector((quay_edge - 140) / 2, ground_level - 1, 0),
             size=vector(140 + quay_edge, 2, RAIL_LENGTH_Z + 40), color=vector(0.3, 0.3, 0.35))
sea_level = ground_level - 3
sea = box(pos=vector(quay_edge + 80, sea_level - 1, 0), size=vector(160, 2, RAIL_LENGTH_Z + 100),
          color=vector(0, 0.2, 0.5), opacity=0.8, shininess=0.8)
quay_wall = box(pos=vector(quay_edge, ground_level - 4, 0), size=vector(2, 8, RAIL_LENGTH_Z + 40),
                color=color.gray(0.4))
rail_y = ground_level + 0.2
for x_pos in [-RAIL_SPAN_X / 2, RAIL_SPAN_X / 2]:
    box(pos=vector(x_pos, rail_y, 0), size=vector(0.5, 0.4, RAIL_LENGTH_Z), color=color.gray(0.2))
    for z in range(int(-RAIL_LENGTH_Z / 2), int(RAIL_LENGTH_Z / 2), 4):
        box(pos=vector(x_pos, ground_level + 0.05, z), size=vector(2, 0.1, 1), color=color.black)


def make_truss_leg(start_pos, end_pos, width):
    parts = []
    vec = end_pos - start_pos
    col1 = cylinder(pos=start_pos + vector(0, 0, width / 2), axis=vec, radius=0.4, color=vector(0.8, 0.1, 0.1))
    col2 = cylinder(pos=start_pos + vector(0, 0, -width / 2), axis=vec, radius=0.4, color=vector(0.8, 0.1, 0.1))
    parts.extend([col1, col2])
    steps = 6
    step_vec = vec / steps
    for i in range(steps):
        p1 = start_pos + step_vec * i + vector(0, 0, width / 2)
        p2 = start_pos + step_vec * (i + 1) + vector(0, 0, -width / 2)
        p3 = start_pos + step_vec * i + vector(0, 0, -width / 2)
        p4 = start_pos + step_vec * (i + 1) + vector(0, 0, width / 2)
        parts.append(cylinder(pos=p1, axis=p2 - p1, radius=0.2, color=vector(0.7, 0.1, 0.1)))
        parts.append(cylinder(pos=p3, axis=p4 - p3, radius=0.2, color=vector(0.7, 0.1, 0.1)))
    return parts


def create_detailed_bridge():
    parts = []
    leg_h = INITIAL_L + 8
    top_y = rail_y + leg_h
    leg_spread_z = 8
    off_x = RAIL_SPAN_X / 2
    for x_side in [-off_x, off_x]:
        parts.append(box(pos=vector(x_side, rail_y + 0.8, 0), size=vector(2, 1.6, 14), color=color.gray(0.3)))
        for zw in [-5, -2, 2, 5]:
            parts.append(cylinder(pos=vector(x_side - 0.6, rail_y + 0.4, zw), axis=vector(1.2, 0, 0), radius=0.6,
                                  color=color.black))

    parts.extend(make_truss_leg(vector(-off_x, rail_y + 1.6, 0), vector(-off_x + 2, top_y, 0), leg_spread_z))
    parts.extend(make_truss_leg(vector(off_x, rail_y + 1.6, 0), vector(off_x - 2, top_y, 0), leg_spread_z))

    beam_len = RAIL_SPAN_X + 25
    beam_h = 2.5
    beam_w = 3.0

    parts.append(box(pos=vector(0, top_y + beam_h / 2, beam_w / 2), size=vector(beam_len, beam_h, 0.8),
                     color=vector(0.8, 0.1, 0.1)))
    parts.append(box(pos=vector(0, top_y + beam_h / 2, -beam_w / 2), size=vector(beam_len, beam_h, 0.8),
                     color=vector(0.8, 0.1, 0.1)))
    parts.append(box(pos=vector(0, top_y + 0.2, 0), size=vector(beam_len, 0.4, beam_w), color=color.gray(0.2)))

    cab_pos = vector(-off_x - 2, top_y - 2, 4)
    parts.append(box(pos=cab_pos, size=vector(3, 3.5, 2.5), color=color.white))
    rail_h = top_y + beam_h + 0.5
    parts.append(box(pos=vector(0, rail_h, 0), size=vector(beam_len, 0.1, beam_w), color=color.gray(0.6)))
    return compound(parts), top_y


bridge, bridge_deck_y = create_detailed_bridge()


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


trolley = compound([
    box(pos=vector(0, 0, 0), size=vector(4, 1.0, 3.5), color=vector(0.1, 0.1, 0.4)),
    box(pos=vector(0, 0.8, 0), size=vector(2.5, 1.2, 2.5), color=color.gray(0.7)),
    cylinder(pos=vector(-1.5, -0.6, -1.5), axis=vector(0, 0.4, 0), radius=0.4, color=color.black),
    cylinder(pos=vector(1.5, -0.6, -1.5), axis=vector(0, 0.4, 0), radius=0.4, color=color.black),
    cylinder(pos=vector(-1.5, -0.6, 1.5), axis=vector(0, 0.4, 0), radius=0.4, color=color.black),
    cylinder(pos=vector(1.5, -0.6, 1.5), axis=vector(0, 0.4, 0), radius=0.4, color=color.black)
])
trolley_y_level = bridge_deck_y + 1.8
trolley.pos = vector(0, trolley_y_level, 0)


spreader = box(size=vector(3.1, 0.4, 3.1), color=vector(1, 0.8, 0))
container = box(size=vector(3, 3, 6), color=vector(0.8, 0.3, 0))
wires = [cylinder(radius=0.04, color=color.white) for _ in range(4)]


target_zone = box(pos=vector(0, 0.1, 0), size=vector(4, 0.2, 4), color=color.green, opacity=0.5, emissive=True)
wind_arrow = arrow(color=color.white, shaftwidth=0.6, headwidth=1.2, visible=False)
info_label = label(pos=vector(0, 50, 0), text="System Ready", height=15, box=True, opacity=0.5)


def create_stack(px, pz):
    h = rd.randint(1, 4)
    cols = [vector(0.6, 0, 0), vector(0, 0.2, 0.6), vector(0, 0.4, 0)]
    for i in range(h):
        box(pos=vector(px, ground_level + 1.5 + i * 3, pz), size=vector(3, 3, 6), color=rd.choice(cols))


for z in range(-60, 60, 15):
    create_stack(-RAIL_SPAN_X / 2 - 15, z)
    create_stack(RAIL_SPAN_X / 2 + 15, z)


# ==========================================
# 4. 메인 시뮬레이션 루프
# ==========================================
state_x = np.zeros(4)
state_z = np.zeros(4)
target_x, target_z = 0.0, 0.0
dt = 0.01
keys_down = set()


# [바람 제어 로직 (m/s 단위) 및 R, L 키 추가]
def save_data_to_csv():
    """수집된 데이터를 CSV 파일로 저장하는 함수"""
    with open(log_file_name, 'w', newline='') as f:
        writer = csv.writer(f)
        # 헤더 기록: 시간, 트롤리 힘(u_x), 스윙 각도(th_x)
        writer.writerow(['Time (s)', 'Trolley Force u_x (N)', 'Swing Angle th_x (rad)']) 
        
        # 데이터 기록
        for i in range(len(time_log)):
            writer.writerow([time_log[i], u_x_log[i], th_x_log[i]])
            
    print(f"\n======================================")
    print(f"✅ Data Log Saved: {log_file_name}")
    print(f"======================================")


# [바람 제어 로직 (m/s 단위)]
def on_keydown(evt):
    global current_wind_vx, current_wind_vz, gust_vx, gust_vz, time_log, u_x_log, th_x_log, start_time, logging_active
    keys_down.add(evt.key)

    # 1. 바람 단계 조절 (m/s)
    if evt.key == 'left': current_wind_vx -= WIND_STEP
    if evt.key == 'right': current_wind_vx += WIND_STEP
    if evt.key == 'up': current_wind_vz -= WIND_STEP
    if evt.key == 'down': current_wind_vz += WIND_STEP

    # 2. 최대 풍속 제한 (Clamping) - 순수 바람만 제한
    current_wind_vx = np.clip(current_wind_vx, -MAX_WIND_SPEED, MAX_WIND_SPEED)
    current_wind_vz = np.clip(current_wind_vz, -MAX_WIND_SPEED, MAX_WIND_SPEED)

    # 3. 바람 리셋
    if evt.key == 'r':
        current_wind_vx = 0.0
        current_wind_vz = 0.0
        gust_vx = 0.0
        gust_vz = 0.0

    # 4. 돌풍 (Gust) - m/s 단위 (10~30 m/s의 급격한 바람)
    if evt.key == 'g':
        gust_vx = rd.uniform(-30, 30)
        gust_vz = rd.uniform(-30, 30)

    # 5. [추가] 로깅 시작/중지 ('l')
    if evt.key == 'l' and not logging_active:
        logging_active = True
        start_time = time.time()
        time_log.clear()
        u_x_log.clear()
        th_x_log.clear()
        print(f"\n▶️ Logging started for {LOGGING_DURATION} seconds...")
    elif evt.key == 'l' and logging_active:
        logging_active = False
        save_data_to_csv()

    # 6. [디버깅 추가] 강제 저장 ('k')
    if evt.key == 'k' and logging_active:
        logging_active = False
        save_data_to_csv()
        print("🛑 Forced log save triggered by 'K' key.")


def on_keyup(evt):
    if evt.key in keys_down: keys_down.remove(evt.key)


scene.bind('keydown', on_keydown)
scene.bind('keyup', on_keyup)


MAX_L = trolley_y_level - ground_level - 4.0
MIN_L = 5.0


# [수정] 도우미 함수 정의: 색상 벡터 혼합
# vpython의 vector는 기본 연산(+, *)을 지원하므로 이를 활용합니다.
def mix_colors(color1, color2, ratio):
    """
    두 색상 벡터를 ratio 비율로 섞습니다.
    ratio: 0.0 (color1) ~ 1.0 (color2)
    """
    return color1 * (1 - ratio) + color2 * ratio


while True:
    rate(1 / dt)

    # [입력 처리 - 이동]
    move_spd = 15.0 * dt
    if 'w' in keys_down: target_z -= move_spd
    if 's' in keys_down: target_z += move_spd
    if 'a' in keys_down: target_x -= move_spd
    if 'd' in keys_down: target_x += move_spd
    target_x = np.clip(target_x, -LIMIT_X, LIMIT_X)
    target_z = np.clip(target_z, -LIMIT_Z, LIMIT_Z)

    # [입력 처리 - 호이스트]
    dL_dt = 0.0
    if 'shift' in keys_down:
        dL_dt = -HOIST_SPEED
    elif 'ctrl' in keys_down:
        dL_dt = HOIST_SPEED

    next_L = L_current + dL_dt * dt
    if next_L < MIN_L:
        next_L = MIN_L; dL_dt = 0
    elif next_L > MAX_L:
        next_L = MAX_L; dL_dt = 0
    L_current = next_L

    target_zone.pos = vector(target_x, ground_level + 0.1, target_z)

    # [LQR 게인 업데이트]
    if abs(L_current - LAST_CALC_L) > 0.5 or abs(dL_dt - LAST_CALC_DL) > 0.1:
        K_x = design_lqr(M_trolley, L_current, dL_dt)
        K_z = design_lqr(M_bridge + M_trolley, L_current, dL_dt)
        LAST_CALC_L = L_current
        LAST_CALC_DL = dL_dt

    # [바람 계산 로직 (m/s)]
    gust_vx *= GUST_DECAY
    gust_vz *= GUST_DECAY

    turb_vx = rd.uniform(-TURBULENCE_MAG, TURBULENCE_MAG)
    turb_vz = rd.uniform(-TURBULENCE_MAG, TURBULENCE_MAG)

    total_vx = current_wind_vx + gust_vx + turb_vx
    total_vz = current_wind_vz + gust_vz + turb_vz

    # [최종 안전 장치] 지구 환경 최대 풍속 제한 (전체 합산값도 제한)
    total_vx = np.clip(total_vx, -MAX_WIND_SPEED, MAX_WIND_SPEED)
    total_vz = np.clip(total_vz, -MAX_WIND_SPEED, MAX_WIND_SPEED)

    total_wind_speed = sqrt(total_vx ** 2 + total_vz ** 2)

    # [제어 입력]
    u_x = -np.dot(K_x, state_x - np.array([target_x, 0, 0, 0])).item()
    u_z = -np.dot(K_z, state_z - np.array([target_z, 0, 0, 0])).item()
    u_x = np.clip(u_x, -300000, 300000)
    u_z = np.clip(u_z, -800000, 800000)

    # [물리 연산 (속도 전달)]
    k1x = physics_step_variable_L(state_x, u_x, total_vx, M_trolley, C_drag_load, L_current, dL_dt)
    state_x += dt * k1x
    k1z = physics_step_variable_L(state_z, u_z, total_vz, M_bridge + M_trolley, C_drag_load, L_current, dL_dt)
    state_z += dt * k1z

    # [데이터 기록 로직]
    if logging_active:
        current_time = time.time() - start_time
        
        # 5초 기록 시간 초과 시 자동 중지 및 저장
        if current_time >= LOGGING_DURATION:
            logging_active = False
            save_data_to_csv()
        else:
            time_log.append(current_time)
            u_x_log.append(u_x)
            th_x_log.append(state_x[2]) # state_x[2]는 thx (횡방향 스윙 각도)

    # [렌더링]
    px, _, thx, _ = state_x
    pz, _, thz, _ = state_z

    bridge.pos.z = pz
    trolley.pos = vector(px, trolley_y_level, pz)

    c_x = px + L_current * np.sin(thx)
    c_z = pz + L_current * np.sin(thz)
    c_y = trolley_y_level - L_current * np.cos(thx) * np.cos(thz)

    container.pos = vector(c_x, c_y - 2.0, c_z)
    spreader.pos = container.pos + vector(0, 1.7, 0)

    rope_vec = spreader.pos - trolley.pos
    spreader.up = -rope_vec.norm()
    spreader.axis = vector(0, 0, 1).cross(spreader.up).cross(spreader.up)
    container.up = spreader.up
    container.axis = spreader.axis

    t_off_x, t_off_z = 1.5, 1.0
    tr_pts = [
        trolley.pos + vector(-t_off_x, -0.5, -t_off_z), trolley.pos + vector(t_off_x, -0.5, -t_off_z),
        trolley.pos + vector(-t_off_x, -0.5, t_off_z), trolley.pos + vector(t_off_x, -0.5, t_off_z)
    ]
    s_off_x, s_off_z = 1.5, 1.5
    offsets = [vector(-s_off_x, 0, -s_off_z), vector(s_off_x, 0, -s_off_z),
               vector(-s_off_x, 0, s_off_z), vector(s_off_x, 0, s_off_z)]

    for i in range(4):
        rot_pt = spreader.pos + offsets[i].rotate(angle=thx, axis=vector(0, 0, 1)).rotate(angle=-thz,
                                                                                           axis=vector(1, 0, 0))
        wires[i].pos = tr_pts[i]
        wires[i].axis = rot_pt - tr_pts[i]

    # [UI 업데이트]
    if total_wind_speed > 2.0:
        wind_arrow.visible = True
        wind_arrow.pos = container.pos
        wind_arrow.axis = vector(total_vx, 0, total_vz).norm() * (5 + total_wind_speed * 0.3)

        # 색상: 0~30m/s(흰->노), 30~100m/s(노->빨)
        if total_wind_speed < 30:
            ratio = total_wind_speed / 30.0
            # [수정] mix_colors 함수 사용
            wind_arrow.color = mix_colors(color.white, color.yellow, ratio)
        else:
            clamped_speed = np.clip(total_wind_speed, 30.0, MAX_WIND_SPEED)
            ratio = (clamped_speed - 30.0) / (MAX_WIND_SPEED - 30.0)
            # [수정] mix_colors 함수 사용
            wind_arrow.color = mix_colors(color.yellow, color.red, ratio)
    else:
        wind_arrow.visible = False

    gust_status = ""
    if abs(gust_vx) + abs(gust_vz) > 5.0: gust_status = "!! GUST !!"

    # 로깅 상태 표시 업데이트
    log_status = ""
    if logging_active:
        remaining = LOGGING_DURATION - (time.time() - start_time)
        log_status = f" | LOGGING... ({remaining:.1f}s left)"

    info_label.text = (f"System Active\n"
                      f"L: {L_current:.1f}m\n"
                      f"Wind: {total_wind_speed:.1f} m/s {gust_status}{log_status}\n"
                      f"Pos: [{px:.1f}, {pz:.1f}]")

