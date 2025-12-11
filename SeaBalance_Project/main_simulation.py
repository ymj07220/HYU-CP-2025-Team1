

import numpy as np
import random as rd
#이 코드는 Vpython/control/numpy/matplotlib 패키지가 있어야 실행이 가능한 코드입니다!!!


#반드시 해당 패키지들을 실행환경에 꼭 설치해주세요
try:
   import control as ct


   HAS_CONTROL_LIB = True
except ImportError:
   HAS_CONTROL_LIB = False
   print("Warning: 'control' library not found.")


from vpython import *


print("Initializing Port Simulator with Realistic Aerodynamics (Fixed Physics)...")


# 1. 물리 파라미터 & 시스템 설정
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


# [수정됨] 공기 저항 및 마찰 파라미터 튜닝
# 360도 회전을 막기 위해 현실적인 감쇠력을 조금 더 강화
C_AERO_DRAG = 80.0  # 공기 저항 계수 (회전 억제용)
C_JOINT_FRIC = 10.0  # 베어링/줄의 내부 마찰 (줄이 뻣뻣한 막대가 아님을 모사)


# [변수] 줄 길이 및 호이스트
INITIAL_L = 30.0
L_current = INITIAL_L
HOIST_SPEED = 1.5
LAST_CALC_L = INITIAL_L
LAST_CALC_DL = 0.0


# [모터 속도 제한]
MAX_VEL_TROLLEY = 4.0 #m/s
MAX_VEL_BRIDGE = 2.0 #m/s


# [바람 변수]
current_wind_vx = 0.0
current_wind_vz = 0.0
gust_vx = 0.0
gust_vz = 0.0
WIND_STEP = 5.0
MAX_WIND_SPEED = 50.0
GUST_DECAY = 0.95
TURBULENCE_MAG = 1.0
WIND_FORCE_COEFF = 20.0




# [LQR 게인 계산]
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




# 2. [핵심 수정] 물리 모델 함수 (Soft Limit & Tangential Drag 적용)
def physics_step_realistic(state, u, wind_velocity, M_sys, current_L, dL_dt, max_velocity):
   p, v, th, w = state  # p:위치, v:속도, th:각도, w:각속도
   sin_t, cos_t = np.sin(th), np.cos(th)


   # [A] 공기 저항 개선
   # 문제 해결 2: 수직/회전 저항 부재 해결
   # 화물의 '접선 속도(Tangential Velocity)' = 반경(L) * 각속도(w)
   # 화물이 그네처럼 움직일 때 공기를 가르는 속도입니다.
   v_tangential = current_L * w


   # 공기 저항 토크 = (저항력) * (거리 L)
   # 저항력 F = -C * v * |v|
   # 방향은 항상 회전 반대 방향
   tau_aero = -C_AERO_DRAG * v_tangential * abs(v_tangential) * current_L


   # [B] 바람의 외력 (Wind Force) 
   # 바람은 수평으로 불어오므로 각도에 따라 토크 영향력이 다름.
   # 토크 = (바람의 힘) * (수직 거리 L * cos(th))
   f_wind = WIND_FORCE_COEFF * wind_velocity * abs(wind_velocity)
   tau_wind = f_wind * current_L * cos_t


   # [C] 마찰 및 코리올리
   drag_torque_joint = -C_JOINT_FRIC * w
   coriolis_torque = -2 * m_load * current_L * dL_dt * w


   # [D] Soft Speed Limit (채찍 효과 방지) 
   # 문제 해결 1: 강제 속도 할당(acc=0) 대신 역기전력(Braking Force) 사용
   # 속도가 제한을 넘으면 입력 힘(u)을 무시하고 강력한 브레이크를 겁니다.
   BRAKING_GAIN = 10000.0  # 속도 위반 시 작용하는 제동 계수
   effective_u = u


   if v > max_velocity:
       # 제한 속도보다 빠르면 뒤로 당김 (Soft Wall)
       effective_u = -BRAKING_GAIN * (v - max_velocity)
   elif v < -max_velocity:
       # 제한 속도보다 빠르면(음수) 앞으로 밈
       effective_u = -BRAKING_GAIN * (v + max_velocity)


   # 운동 방정식 (Equation of Motion)
   # M(q) * acc = F(q, v, u)
   M_mat = np.array([
       [M_sys + m_load, m_load * current_L * cos_t],
       [m_load * current_L * cos_t, m_load * (current_L ** 2)]
   ])


   # 우변 벡터 계산
   # effective_u 사용, tau_aero(전방향 공기저항) 추가
   F_vec = np.array([
       effective_u - b_fric * v + m_load * current_L * sin_t * (w ** 2),
       -m_load * g * current_L * sin_t + tau_aero + tau_wind + drag_torque_joint + coriolis_torque
   ])


   try:
       acc = np.linalg.solve(M_mat, F_vec)
   except:
       acc = np.array([0, 0])


   # 반환 값: 강제 속도 제한(clamping) 로직을 제거했습니다.
   # 위에서 effective_u로 물리적인 제동을 걸었으므로 자연스럽게 속도가 줄어듭니다.
   return np.array([acc[0], acc[0], w, acc[1]])
   # 주의: 여기서 첫번째 요소는 '가속도'가 아니라 적분을 위한 미분항이어야 하는데,
   # 기존 코드 구조상 physics_step의 리턴값 처리 방식에 맞춰서 아래 loop에서 적분하도록 수정합니다.
   # 기존 리턴 포맷: [next_v, acc[0], w, acc[1]] 이었으나
   # 적분(Euler)은 Loop에서 하므로 여기서는 [가속도_x, 가속도_x, 각속도, 각가속도] 등의 미분값만 넘기는게 맞으나
   # 기존 구조 유지를 위해 아래 Loop의 적분 방식에 맞춰 값을 리턴합니다.


   # 수정된 리턴: [가속도, 가속도, 각속도, 각가속도] -> 외부 Loop에서 적분
   return np.array([acc[0], acc[0], w, acc[1]])




# 3. 환경 구성 (오브젝트 유지 - 건드리지 않음)
scene = canvas(
   title='<b>Port Crane: Realistic Physics Fixed</b><br>No more loops! Soft Limits & 3D Drag applied.<br><b>Use Arrow Keys for Wind, W/A/S/D to Move</b>',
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


# 4. 메인 시뮬레이션 루프
state_x = np.zeros(4)
state_z = np.zeros(4)
target_x, target_z = 0.0, 0.0
dt = 0.01
keys_down = set()




def on_keydown(evt):
   global current_wind_vx, current_wind_vz, gust_vx, gust_vz
   keys_down.add(evt.key)
   if evt.key == 'left': current_wind_vx -= WIND_STEP
   if evt.key == 'right': current_wind_vx += WIND_STEP
   if evt.key == 'up': current_wind_vz -= WIND_STEP
   if evt.key == 'down': current_wind_vz += WIND_STEP
   current_wind_vx = np.clip(current_wind_vx, -MAX_WIND_SPEED, MAX_WIND_SPEED)
   current_wind_vz = np.clip(current_wind_vz, -MAX_WIND_SPEED, MAX_WIND_SPEED)
   if evt.key == 'r':
       current_wind_vx = 0.0;
       current_wind_vz = 0.0;
       gust_vx = 0.0;
       gust_vz = 0.0
   if evt.key == 'g':
       gust_vx = rd.uniform(-30, 30);
       gust_vz = rd.uniform(-30, 30)




def on_keyup(evt):
   if evt.key in keys_down: keys_down.remove(evt.key)




scene.bind('keydown', on_keydown)
scene.bind('keyup', on_keyup)


MAX_L = trolley_y_level - ground_level - 4.0
MIN_L = 5.0




def mix_colors(color1, color2, ratio):
   return color1 * (1 - ratio) + color2 * ratio




while True:
   rate(1 / dt)


   move_spd = 15.0 * dt
   if 'w' in keys_down: target_z -= move_spd
   if 's' in keys_down: target_z += move_spd
   if 'a' in keys_down: target_x -= move_spd
   if 'd' in keys_down: target_x += move_spd
   target_x = np.clip(target_x, -LIMIT_X, LIMIT_X)
   target_z = np.clip(target_z, -LIMIT_Z, LIMIT_Z)


   dL_dt = 0.0
   if 'shift' in keys_down:
       dL_dt = -HOIST_SPEED
   elif 'ctrl' in keys_down:
       dL_dt = HOIST_SPEED
   next_L = L_current + dL_dt * dt
   if next_L < MIN_L:
       next_L = MIN_L;
       dL_dt = 0
   elif next_L > MAX_L:
       next_L = MAX_L;
       dL_dt = 0
   L_current = next_L


   target_zone.pos = vector(target_x, ground_level + 0.1, target_z)


   if abs(L_current - LAST_CALC_L) > 0.5 or abs(dL_dt - LAST_CALC_DL) > 0.1:
       K_x = design_lqr(M_trolley, L_current, dL_dt)
       K_z = design_lqr(M_bridge + M_trolley, L_current, dL_dt)
       LAST_CALC_L = L_current
       LAST_CALC_DL = dL_dt


   gust_vx *= GUST_DECAY;
   gust_vz *= GUST_DECAY
   turb_vx = rd.uniform(-TURBULENCE_MAG, TURBULENCE_MAG)
   turb_vz = rd.uniform(-TURBULENCE_MAG, TURBULENCE_MAG)
   total_vx = np.clip(current_wind_vx + gust_vx + turb_vx, -MAX_WIND_SPEED, MAX_WIND_SPEED)
   total_vz = np.clip(current_wind_vz + gust_vz + turb_vz, -MAX_WIND_SPEED, MAX_WIND_SPEED)
   total_wind_speed = sqrt(total_vx ** 2 + total_vz ** 2)


   u_x = -np.dot(K_x, state_x - np.array([target_x, 0, 0, 0])).item()
   u_z = -np.dot(K_z, state_z - np.array([target_z, 0, 0, 0])).item()
   u_x = np.clip(u_x, -300000, 300000)
   u_z = np.clip(u_z, -800000, 800000)


   # [수정] physics_step_realistic 호출
   res_x = physics_step_realistic(state_x, u_x, total_vx, M_trolley, L_current, dL_dt, MAX_VEL_TROLLEY)
   res_z = physics_step_realistic(state_z, u_z, total_vz, M_bridge + M_trolley, L_current, dL_dt, MAX_VEL_BRIDGE)


   # [수정] 오일러 적분 (Euler Integration)
   # res 배열: [0: accel_pos(not used here), 1: accel, 2: ang_vel, 3: ang_accel]


   # X축 (Trolley)
   acc_x = res_x[1]
   acc_th_x = res_x[3]
   state_x[1] += acc_x * dt  # 속도 적분
   state_x[0] += state_x[1] * dt  # 위치 적분
   state_x[3] += acc_th_x * dt  # 각속도 적분
   state_x[2] += state_x[3] * dt  # 각도 적분


   # Z축 (Bridge)
   acc_z = res_z[1]
   acc_th_z = res_z[3]
   state_z[1] += acc_z * dt
   state_z[0] += state_z[1] * dt
   state_z[3] += acc_th_z * dt
   state_z[2] += state_z[3] * dt


   px, vx_curr, thx, wx = state_x
   pz, vz_curr, thz, wz = state_z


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


   if total_wind_speed > 2.0:
       wind_arrow.visible = True
       wind_arrow.pos = container.pos
       wind_arrow.axis = vector(total_vx, 0, total_vz).norm() * (5 + total_wind_speed * 0.3)
       if total_wind_speed < 30:
           wind_arrow.color = mix_colors(color.white, color.yellow, total_wind_speed / 30.0)
       else:
           clamped_speed = np.clip(total_wind_speed, 30.0, MAX_WIND_SPEED)
           wind_arrow.color = mix_colors(color.yellow, color.red, (clamped_speed - 30.0) / (MAX_WIND_SPEED - 30.0))
   else:
       wind_arrow.visible = False


   gust_status = ""
   if abs(gust_vx) + abs(gust_vz) > 5.0: gust_status = "!! GUST !!"


   limit_msg = ""
   # Soft Limit이 작동하면 실제 속도는 MAX_VEL을 약간 넘을 수 있으므로 경고 기준을 0.9로
   if abs(vx_curr) >= MAX_VEL_TROLLEY * 0.9: limit_msg += "[X-SOFT-LIMIT] "
   if abs(vz_curr) >= MAX_VEL_BRIDGE * 0.9: limit_msg += "[Z-SOFT-LIMIT]"


   # 속도 계산: 화물의 절대속도 모니터링
   load_vx = vx_curr + L_current * wx * np.cos(thx)


   info_label.text = (f"System Active {limit_msg}\n"
                      f"L: {L_current:.1f}m\n"
                      f"Trolley V: {vx_curr:.1f} (Limit {MAX_VEL_TROLLEY})\n"
                      f"Load V_x: {load_vx:.1f} m/s\n")
