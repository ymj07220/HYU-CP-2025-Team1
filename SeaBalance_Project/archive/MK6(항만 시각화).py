import numpy as np
import random as rd  # [수정 1] random 모듈 이름을 rd로 변경하여 충돌 방지


# 제어 라이브러리 확인
try:
   import control as ct


   HAS_CONTROL_LIB = True
except ImportError:
   HAS_CONTROL_LIB = False
   print("Warning: 'control' library not found. Using default gains.")


from vpython import *


print("Simulation Initializing...")  # 디버깅용: 시작 확인


# ==========================================
# 1. 물리 파라미터 & LQR
# ==========================================
M_trolley = 20.0
M_bridge = 150.0
m_load = 100.0
L = 30.0
g = 9.81
b_fric = 1.0




def design_lqr(M_sys):
   A = np.array([
       [0, 1, 0, 0],
       [0, -b_fric / M_sys, (m_load * g) / M_sys, 0],
       [0, 0, 0, 1],
       [0, -b_fric / (M_sys * L), -(M_sys + m_load) * g / (M_sys * L), 0]
   ])
   B = np.array([[0], [1 / M_sys], [0], [-1 / (M_sys * L)]])
   Q = np.diag([100.0, 1.0, 100000.0, 100.0])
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
# 2. 안전 모드 환경 구성 (Safe Mode Scene)
# ==========================================
scene = canvas(
   title='<b>Port Crane Simulator (Fixed)</b><br>Textures Removed & Name Conflict Solved',
   width=1280, height=720,
   background=vector(0.6, 0.8, 1.0)
)


# 카메라 강제 설정 (쿼터뷰)
scene.camera.pos = vector(100, 80, 120)
scene.camera.axis = vector(-100, -80, -120)
scene.range = 80


# 2-1. 지형 (Ground & Sea)
ground_level = 0
quay_edge = 60


# 콘크리트 바닥 (회색)
ground = box(pos=vector((quay_edge - 140) / 2, ground_level - 1, 0),
            size=vector(140 + quay_edge, 2, 200),
            color=color.gray(0.7))


# 안벽 (Quay Wall)
quay_wall = box(pos=vector(quay_edge, ground_level - 4, 0),
               size=vector(2, 8, 200), color=color.gray(0.4))


# 바다 (Sea) - 반투명 파란색
sea_level = ground_level - 3
sea = box(pos=vector(quay_edge + 60, sea_level - 1, 0),
         size=vector(120, 2, 200),
         color=vector(0, 0.2, 0.6), opacity=0.8)


# 2-2. 레일 시스템
rail_spacing = 40
rail_height = 0.4
rail_y = ground_level + rail_height / 2


rail_L = box(pos=vector(-rail_spacing / 2, rail_y, 0), size=vector(1, rail_height, 180), color=color.gray(0.3))
rail_R = box(pos=vector(rail_spacing / 2, rail_y, 0), size=vector(1, rail_height, 180), color=color.gray(0.3))




# ==========================================
# 3. 오브젝트 배치
# ==========================================


# 3-1. 야적장 컨테이너 (랜덤 색상)
def create_container_stack(x_pos, z_pos, height_stack):
   colors = [color.red, color.blue, color.green, color.orange]
   for i in range(height_stack):
       # [수정 2] random.choice -> rd.choice
       box(pos=vector(x_pos, ground_level + 1.5 + i * 3, z_pos),
           size=vector(3, 3, 6),
           color=rd.choice(colors))




for z in range(-80, 80, 20):
   # [수정 3] random.random, random.randint -> rd.random, rd.randint
   if rd.random() > 0.3:
       create_container_stack(-rail_spacing / 2 - 10, z, rd.randint(1, 4))




# 3-2. 선박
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




# ==========================================
# 4. 크레인 모델링 (Safe Mode)
# ==========================================


# 4-1. 브릿지
def create_gantry_model():
   parts = []
   leg_h = L + 5
   w_bridge = rail_spacing + 4
   wheel_r = 0.6
   wheel_y = rail_y + rail_height / 2 + wheel_r
   leg_color = vector(0.8, 0.1, 0.1)
   offset_x = rail_spacing / 2


   # 보기 & 바퀴
   parts.append(box(pos=vector(-offset_x, wheel_y + 0.5, 0), size=vector(1.5, 1.5, 12), color=color.gray(0.2)))
   parts.append(box(pos=vector(offset_x, wheel_y + 0.5, 0), size=vector(1.5, 1.5, 12), color=color.gray(0.2)))


   for z_w in [-4, -1.5, 1.5, 4]:
       parts.append(cylinder(pos=vector(-offset_x - 0.5, wheel_y, z_w), axis=vector(1, 0, 0), radius=wheel_r,
                             color=color.black))
       parts.append(
           cylinder(pos=vector(offset_x - 0.5, wheel_y, z_w), axis=vector(1, 0, 0), radius=wheel_r, color=color.black))


   # 다리
   top_y = wheel_y + leg_h
   leg_spread = 5
   parts.append(
       cylinder(pos=vector(-offset_x, wheel_y + 1, -leg_spread), axis=vector(0, leg_h, leg_spread), radius=0.7,
                color=leg_color))
   parts.append(
       cylinder(pos=vector(-offset_x, wheel_y + 1, leg_spread), axis=vector(0, leg_h, -leg_spread), radius=0.7,
                color=leg_color))
   parts.append(cylinder(pos=vector(offset_x, wheel_y + 1, -leg_spread), axis=vector(0, leg_h, leg_spread), radius=0.7,
                         color=leg_color))
   parts.append(cylinder(pos=vector(offset_x, wheel_y + 1, leg_spread), axis=vector(0, leg_h, -leg_spread), radius=0.7,
                         color=leg_color))


   # 상부 빔
   parts.append(box(pos=vector(0, top_y, 0), size=vector(w_bridge + 15, 2, 4), color=leg_color))


   return compound(parts)




bridge = create_gantry_model()




# 4-2. 트롤리
def create_trolley_model():
   parts = []
   parts.append(box(pos=vector(0, 0, 0), size=vector(4, 1.2, 4), color=vector(0, 0.5, 0.8)))
   parts.append(cylinder(pos=vector(-1, 0.6, -1), axis=vector(2, 0, 0), radius=0.6, color=color.gray(0.5)))
   return compound(parts)




trolley = create_trolley_model()
trolley_y_level = (ground_level + 0.4 / 2 + 0.6 + L + 5) + 1.5
trolley.pos = vector(0, trolley_y_level, 0)


# 4-3. 화물
spreader = box(size=vector(3.2, 0.5, 3.2), color=color.yellow)
container = box(size=vector(3, 3, 3), color=color.orange)
wires = [cylinder(radius=0.05, color=color.white) for _ in range(4)]


# 4-4. 타겟 및 UI
target_x, target_z = 0.0, 0.0
target_marker = ring(radius=4, thickness=1, axis=vector(0, 1, 0), color=color.green, emissive=True)
wind_arrow = arrow(color=color.red, shaftwidth=0.5, visible=False)
info_text = label(pos=vector(0, 50, 0), text="Simulation Ready", height=15, box=False, color=color.black)


print("Objects Created. Starting Loop...")


# ==========================================
# 5. 시뮬레이션 루프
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




def physics_step(state, u, wind, M_sys):
   p, v, th, w = state
   sin_t, cos_t = np.sin(th), np.cos(th)
   M_mat = np.array([[M_sys + m_load, m_load * L * cos_t], [m_load * L * cos_t, m_load * L ** 2]])
   F_vec = np.array([u - b_fric * v + m_load * L * sin_t * w ** 2, -m_load * g * L * sin_t + wind * L * cos_t])
   try:
       acc = np.linalg.solve(M_mat, F_vec)
   except:
       acc = np.array([0, 0])
   return np.array([v, acc[0], w, acc[1]])




while True:
   rate(1 / dt)


   # 입력
   move_spd = 20.0 * dt
   if 'w' in keys_down: target_z -= move_spd
   if 's' in keys_down: target_z += move_spd
   if 'a' in keys_down: target_x -= move_spd
   if 'd' in keys_down: target_x += move_spd


   target_x = np.clip(target_x, -rail_spacing / 2 + 2, quay_edge + 40)
   target_z = np.clip(target_z, -90, 90)


   t_y = sea_level if target_x > quay_edge else ground_level
   target_marker.pos = vector(target_x, t_y + 0.5, target_z)


   wx, wz = 0.0, 0.0
   w_mag = 200.0
   if 'left' in keys_down: wx -= w_mag
   if 'right' in keys_down: wx += w_mag
   if 'up' in keys_down: wz -= w_mag
   if 'down' in keys_down: wz += w_mag


   # LQR 제어
   u_x = np.clip(-np.dot(K_x, state_x - np.array([target_x, 0, 0, 0])).item(), -3000, 3000)
   u_z = np.clip(-np.dot(K_z, state_z - np.array([target_z, 0, 0, 0])).item(), -8000, 8000)


   # 물리
   state_x += dt * physics_step(state_x, u_x, wx, M_trolley)
   state_z += dt * physics_step(state_z, u_z, wz, M_bridge + M_trolley)


   # 렌더링
   px, _, thx, _ = state_x
   pz, _, thz, _ = state_z


   bridge.pos.z = pz
   trolley.pos = vector(px, trolley_y_level, pz)


   c_x = px + L * np.sin(thx)
   c_z = pz + L * np.sin(thz)
   c_y = trolley_y_level - L * np.cos(thx) * np.cos(thz)


   container.pos = vector(c_x, c_y - 1.8, c_z)
   spreader.pos = container.pos + vector(0, 1.8, 0)


   rope_vec = spreader.pos - trolley.pos
   spreader.up = -rope_vec.norm()
   spreader.axis = vector(1, 0, 0).cross(spreader.up).cross(spreader.up)
   container.up = spreader.up
   container.axis = spreader.axis


   # 와이어
   t_w, t_d = 1.5, 1.5
   tr_points = [
       trolley.pos + vector(-t_w, -0.6, -t_d), trolley.pos + vector(t_w, -0.6, -t_d),
       trolley.pos + vector(-t_w, -0.6, t_d), trolley.pos + vector(t_w, -0.6, t_d)
   ]
   s_w, s_d = 1.5, 1.5
   offsets = [vector(-s_w, 0, -s_d), vector(s_w, 0, -s_d), vector(-s_w, 0, s_d), vector(s_w, 0, s_d)]


   for i in range(4):
       s_point = spreader.pos + offsets[i].rotate(angle=thx, axis=vector(0, 0, 1)).rotate(angle=-thz,
                                                                                          axis=vector(1, 0, 0))
       wires[i].pos = tr_points[i]
       wires[i].axis = s_point - tr_points[i]


   # UI
   if abs(wx) + abs(wz) > 10:
       wind_arrow.visible = True
       wind_arrow.pos = container.pos
       wind_arrow.axis = vector(wx, 0, wz).norm() * 15
   else:
       wind_arrow.visible = False


   info_text.text = f"Pos: {px:.1f}, {pz:.1f}"
