import numpy as np
import random as rd


# --- Control Library Check ---
try:
   import control as ct


   HAS_CONTROL_LIB = True
except ImportError:
   HAS_CONTROL_LIB = False
   print("Warning: 'control' library not found. Using default gains.")


from vpython import *


print("Initializing Port Simulator with Air Resistance...")


# ==========================================
# 1. 물리 파라미터 & 시스템 설정
# ==========================================
# 크레인 제원 (Constraints)
RAIL_SPAN_X = 40.0  # 좌우 레일 간격 (m)
RAIL_LENGTH_Z = 180.0  # 레일 전체 길이 (m)
LEG_WIDTH = 3.0  # 다리 두께 여유분


# 이동 가능 범위 (Safety Margins)
LIMIT_X = (RAIL_SPAN_X / 2) - LEG_WIDTH - 2.0
LIMIT_Z = (RAIL_LENGTH_Z / 2) - 6.0


# 물리 상수
M_trolley = 2000.0
M_bridge = 20000.0
m_load = 10000.0
L = 30.0
g = 9.81
b_fric = 1.0


# [추가] 화물의 공기 저항 계수 (0이면 저항 없음, 값이 클수록 빠르게 감쇠)
C_drag_load = 5.0




# LQR 게인 계산 (변동 없음)
def design_lqr(M_sys):
   A = np.array([
       [0, 1, 0, 0],
       [0, -b_fric / M_sys, (m_load * g) / M_sys, 0],
       [0, 0, 0, 1],
       [0, -b_fric / (M_sys * L), -(M_sys + m_load) * g / (M_sys * L), 0]
   ])
   B = np.array([[0], [1 / M_sys], [0], [-1 / (M_sys * L)]])
   Q = np.diag([100.0, 1.0, 1000000.0, 100.0])
   R = np.array([[0.01]])


   if HAS_CONTROL_LIB:
       try:
           K, _, _ = ct.lqr(A, B, Q, R)
           return K
       except:
           pass
   return np.array([[-100.0, -70.0, 4000.0, 1200.0]])




K_x = design_lqr(M_trolley)
K_z = design_lqr(M_bridge + M_trolley)




# ==========================================
# 2. 물리 모델 함수 (공기 저항 추가)
# ==========================================
def physics_step(state, u, wind, M_sys, C_drag_load):
   p, v, th, w = state
   sin_t, cos_t = np.sin(th), np.cos(th)


   # 화물 공기 저항 (각속도 w에 비례하는 감쇠 토크)
   # C_drag_load가 클수록 흔들림이 빨리 멈춥니다.
   drag_torque = -C_drag_load * w


   M_mat = np.array([[M_sys + m_load, m_load * L * cos_t],
                     [m_load * L * cos_t, m_load * L ** 2]])


   F_vec = np.array([u - b_fric * v + m_load * L * sin_t * w ** 2,
                     -m_load * g * L * sin_t + wind * L * cos_t + drag_torque])  # <--- drag_torque 적용


   try:
       acc = np.linalg.solve(M_mat, F_vec)
   except:
       acc = np.array([0, 0])


   return np.array([v, acc[0], w, acc[1]])




# ==========================================
# 3. 환경 구성 및 모델링 (변동 없음)
# ==========================================


scene = canvas(
   title='<b>Pro-Grade Port Crane Simulator</b><br>WASD: Move Target (Restricted Zone) | Arrows: Wind',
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
   length = vec.mag
   axis_norm = vec.norm()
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
   leg_h = L + 8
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
   parts.append(box(pos=cab_pos + vector(0, 0.5, 1.3), size=vector(2.5, 1.5, 0.1), color=color.cyan))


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


   # 선박 위 컨테이너
   cnt_colors = [color.blue, color.orange, color.red]
   start_z = -hull_len / 2 + 40
   for r in range(3):
       for c in range(5):
           stack = rd.randint(1, 3)  # [수정 4] rd 사용
           cx = ship_x - 8 + r * 8
           cz = start_z + c * 14
           for h in range(stack):
               parts.append(box(pos=vector(cx, sea_level + hull_h / 2 + 3.5 + h * 3, cz),
                                size=vector(3, 3, 12), color=rd.choice(cnt_colors)))  # [수정 5] rd 사용


   return compound(parts)




ship = create_ship()
def create_detailed_trolley():
   parts = []
   parts.append(box(pos=vector(0, 0, 0), size=vector(4, 1.0, 3.5), color=vector(0.1, 0.1, 0.4)))
   parts.append(box(pos=vector(0, 0.8, 0), size=vector(2.5, 1.2, 2.5), color=color.gray(0.7)))
   for x in [-1.5, 1.5]:
       for z in [-1.5, 1.5]:
           parts.append(cylinder(pos=vector(x, -0.6, z), axis=vector(0, 0.4, 0), radius=0.4, color=color.black))
   return compound(parts)




trolley = create_detailed_trolley()
trolley_y_level = bridge_deck_y + 1.8
trolley.pos = vector(0, trolley_y_level, 0)


spreader = box(size=vector(3.1, 0.4, 3.1), color=vector(1, 0.8, 0))
container = box(size=vector(3, 3, 6), color=vector(0.8, 0.3, 0))
box(pos=vector(0, 0, 3.01), size=vector(2.8, 2.8, 0.02), color=color.gray(0.3), parent=container)
wires = [cylinder(radius=0.04, color=color.white) for _ in range(4)]


target_x, target_z = 0.0, 0.0
target_zone = box(pos=vector(0, 0.1, 0), size=vector(4, 0.2, 4), color=color.green, opacity=0.5, emissive=True)
target_spotlight = local_light(pos=vector(0, 10, 0), color=color.green)
wind_arrow = arrow(color=color.red, shaftwidth=0.6, headwidth=1.2, visible=False)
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
dt = 0.01
keys_down = set()




def on_keydown(evt): keys_down.add(evt.key)




def on_keyup(evt):
   if evt.key in keys_down: keys_down.remove(evt.key)




scene.bind('keydown', on_keydown)
scene.bind('keyup', on_keyup)


while True:
   rate(1 / dt)


   # 1. 입력 및 타겟 이동
   move_spd = 15.0 * dt
   if 'w' in keys_down: target_z -= move_spd
   if 's' in keys_down: target_z += move_spd
   if 'a' in keys_down: target_x -= move_spd
   if 'd' in keys_down: target_x += move_spd


   target_x = np.clip(target_x, -LIMIT_X, LIMIT_X)
   target_z = np.clip(target_z, -LIMIT_Z, LIMIT_Z)


   target_zone.pos = vector(target_x, ground_level + 0.1, target_z)
   target_spotlight.pos = target_zone.pos + vector(0, 5, 0)


   wx, wz = 0.0, 0.0
   w_mag = 250.0
   if 'left' in keys_down: wx -= w_mag
   if 'right' in keys_down: wx += w_mag
   if 'up' in keys_down: wz -= w_mag
   if 'down' in keys_down: wz += w_mag


   # 2. LQR 제어
   u_x = -np.dot(K_x, state_x - np.array([target_x, 0, 0, 0])).item()
   u_z = -np.dot(K_z, state_z - np.array([target_z, 0, 0, 0])).item()


   u_x = np.clip(u_x, -3000, 300000)#트롤리 모터의 최대 힘(N)
   u_z = np.clip(u_z, -8000, 800000) #크레인 모터의 최대 힘(N)


   # 3. 물리 엔진 (공기 저항 변수 전달)
   k1x = physics_step(state_x, u_x, wx, M_trolley, C_drag_load)
   state_x += dt * k1x


   k1z = physics_step(state_z, u_z, wz, M_bridge + M_trolley, C_drag_load)
   state_z += dt * k1z


   # 4. 렌더링 업데이트
   px, _, thx, _ = state_x
   pz, _, thz, _ = state_z


   bridge.pos.z = pz
   trolley.pos = vector(px, trolley_y_level, pz)


   c_x = px + L * np.sin(thx)
   c_z = pz + L * np.sin(thz)
   c_y = trolley_y_level - L * np.cos(thx) * np.cos(thz)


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


   # UI
   if abs(wx) + abs(wz) > 10:
       wind_arrow.visible = True
       wind_arrow.pos = container.pos
       wind_arrow.axis = vector(wx, 0, wz).norm() * 20
   else:
       wind_arrow.visible = False


   info_label.text = f"Target Zone: [{target_x:.1f}, {target_z:.1f}]\nCrane Pos: [{px:.1f}, {pz:.1f}]"
