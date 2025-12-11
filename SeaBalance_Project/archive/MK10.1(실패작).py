import numpy as np
import random as rd


try:
   import control as ct


   HAS_CONTROL_LIB = True
except ImportError:
   HAS_CONTROL_LIB = False
   print("Warning: 'control' library not found. Performance decreases at short lengths.")


from vpython import *


print("Initializing Port Simulator with Speed Limits...")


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
C_drag_load = 5.0


# [변수] 줄 길이 및 호이스트
INITIAL_L = 30.0
L_current = INITIAL_L
HOIST_SPEED = 1.5
LAST_CALC_L = INITIAL_L
LAST_CALC_DL = 0.0


# [NEW] 현실적인 모터 속도 제한 (m/s)
# 일반적인 안벽 크레인(STS) 속도: 트롤리 3~4 m/s, 브릿지(갠트리) 0.8~1.5 m/s
# LQR이 아무리 큰 힘을 줘도 이 속도를 넘을 수 없음 -> 제어 성능 저하 발생
MAX_VEL_TROLLEY = 4.0
MAX_VEL_BRIDGE = 2.0


# [바람 제어 변수 - 단위: m/s]
current_wind_vx = 0.0
current_wind_vz = 0.0
gust_vx = 0.0
gust_vz = 0.0


WIND_STEP = 5.0
MAX_WIND_SPEED = 50.0
GUST_DECAY = 0.95
TURBULENCE_MAG = 1.0
WIND_FORCE_COEFF = 20.0




# [LQR 게인 계산 함수]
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


   # 가중치(Q)를 높여서 빠른 반응을 유도해도, 속도 제한에 걸리면 소용없음을 확인 가능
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




# 2. 물리 모델 함수 (속도 제한 추가)
def physics_step_variable_L(state, u, wind_velocity, M_sys, C_drag_load, current_L, dL_dt, max_velocity):
   p, v, th, w = state
   sin_t, cos_t = np.sin(th), np.cos(th)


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


   # [수정됨] 물리적 속도 한계 적용 (Velocity Saturation)
   # 가속도에 의해 계산된 다음 속도가 한계를 넘으면 잘라버림
   next_v = v + acc[0] * 0.01  # dt를 여기서 임시로 곱해 예측 (메인루프 dt와 일치해야 함)


   # 속도 제한 로직 (Hard Stop)
   if next_v > max_velocity:
       next_v = max_velocity
       # 속도가 제한되면 가속도는 0이 됨 (더 이상 빨라지지 못함)
       acc[0] = 0
   elif next_v < -max_velocity:
       next_v = -max_velocity
       acc[0] = 0


   # LQR은 가속도가 있을 거라 예상하지만, 실제론 0이 되는 상황 -> 제어 오차 누적


   return np.array([next_v, acc[0], w, acc[1]])  # next_v를 직접 반환하므로 메인루프 적분 방식 약간 수정 필요




# 3. 환경 구성 (기존 코드 유지)
scene = canvas(
   title='<b>항만 크레인 시뮬레이터: 바람 (m/s)</b><br>WASD: 목표지점 이동 | Shift/Ctrl: 호이스트(올림/내림)<br><b>Arrows: 바람 (최대 100m/s) | G: 돌풍 | R: 바람 초기화</b>',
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
       next_L = MIN_L; dL_dt = 0
   elif next_L > MAX_L:
       next_L = MAX_L; dL_dt = 0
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


   # [수정됨] 물리 연산 호출 시 각각의 MAX Speed 전달
   # physics_step에서 이미 next_v(다음 속도)를 반환하도록 수정했으므로,
   # 기존 Euler 적분 (state += dt * k1) 방식 대신, 속도/위치 업데이트 로직을 조정해야 함.
   # 함수에서 반환하는 값: [v_clamped, acc_clamped, w, alpha]


   # 1. 가속도/속도 계산 (속도 제한 적용됨)
   res_x = physics_step_variable_L(state_x, u_x, total_vx, M_trolley, C_drag_load, L_current, dL_dt, MAX_VEL_TROLLEY)
   res_z = physics_step_variable_L(state_z, u_z, total_vz, M_bridge + M_trolley, C_drag_load, L_current, dL_dt,
                                   MAX_VEL_BRIDGE)


   # 2. 상태 업데이트 (수동 적분)
   # 위치 = 이전 위치 + (제한된 속도) * dt
   state_x[0] += res_x[0] * dt  # Pos += Vel * dt
   state_x[1] = res_x[0]  # Vel = Clamped Vel
   state_x[2] += res_x[2] * dt  # Theta += Omega * dt
   state_x[3] += res_x[3] * dt  # Omega += Alpha * dt


   state_z[0] += res_z[0] * dt
   state_z[1] = res_z[0]
   state_z[2] += res_z[2] * dt
   state_z[3] += res_z[3] * dt


   px, vx_curr, thx, _ = state_x
   pz, vz_curr, thz, _ = state_z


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
   if abs(gust_vx) + abs(gust_vz) > 5.0: gust_status = "!! 돌풍 !!"


   # [UI] 속도 제한 경고 표시
   limit_msg = ""
   if abs(vx_curr) >= MAX_VEL_TROLLEY * 0.99: limit_msg += "[트롤리 제한 속도 도달] "
   if abs(vz_curr) >= MAX_VEL_BRIDGE * 0.99: limit_msg += "[크레인 제한 속도 도달]"


   info_label.text = (f"MK10.1 작동 {limit_msg}\n"
                      f"줄 길이: {L_current:.1f}m\n"
                      f"풍속: {total_wind_speed:.1f} m/s {gust_status}\n"
                      f"트롤리 속도: {vx_curr:.1f}/{MAX_VEL_TROLLEY} m/s\n"
                      f"크레인 속도: {vz_curr:.1f}/{MAX_VEL_BRIDGE} m/s")
