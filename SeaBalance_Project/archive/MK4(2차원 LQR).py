import numpy as np
import time


try:
   import control as ct


   HAS_CONTROL_LIB = True
except ImportError:
   HAS_CONTROL_LIB = False
   print("Warning: 'control' library not found. Using default gains.")


from vpython import *


# --- 1. 물리 파라미터 ---
M_trolley = 20.0
M_bridge = 100.0 #트롤리+레일 질량
m_load = 100.0 #화물의 질량
L = 30.0
g = 9.81
b_fric = 1.0




# --- 2. LQR 제어기 설계 ---
def design_lqr(M_sys, label="Axis"):
   # A, B 행렬 (선형화 모델)
   A = np.array([
       [0, 1, 0, 0],
       [0, -b_fric / M_sys, (m_load * g) / M_sys, 0],
       [0, 0, 0, 1],
       [0, -b_fric / (M_sys * L), -(M_sys + m_load) * g / (M_sys * L), 0]
   ])
   B = np.array([[0], [1 / M_sys], [0], [-1 / (M_sys * L)]])


   # 가중치 튜닝: 위치 추종(Q[0,0])과 흔들림 억제(Q[2,2])의 균형
   Q = np.diag([100.0, 1.0, 80000.0, 100.0])
   R = np.array([[0.01]])


   if HAS_CONTROL_LIB:
       try:
           K, _, _ = ct.lqr(A, B, Q, R)
           print(f"Gain ({label}):", K)
           return K
       except:
           pass
   return np.array([[-100.0, -70.0, 4000.0, 1200.0]])




K_x = design_lqr(M_trolley, "X-Axis")
K_z = design_lqr(M_bridge + M_trolley, "Z-Axis")


# --- 3. VPython 씬 설정 ---
scene = canvas(
   title='<b>Interactive Gantry Crane Operator</b><br>WASD: Move Target | Arrows: Apply Wind',
   width=1200, height=700,
   background=color.gray(0.1),
   center=vector(10, -L / 2, 10)
)
scene.camera.pos = vector(60, 50, 90)
scene.camera.axis = vector(-50, -50, -80)


# 바닥 및 프레임
ground = box(pos=vector(0, -L - 10, 0), size=vector(120, 1, 120), color=color.gray(0.2))
# 프레임 다리
leg_h = L + 15
fw, fd = 60, 80
for x in [-fw / 2, fw / 2]:
   for z in [-fd / 2, fd / 2]:
       box(pos=vector(x, -leg_h / 2 + 2, z), size=vector(2, leg_h, 2), color=color.red)


# 레일
box(pos=vector(-fw / 2, 2, 0), size=vector(1, 1, fd), color=color.gray(0.4))
box(pos=vector(fw / 2, 2, 0), size=vector(1, 1, fd), color=color.gray(0.4))


# 움직이는 객체들
bridge = box(pos=vector(0, 3, 0), size=vector(fw + 2, 2, 4), color=color.yellow)
trolley = box(pos=vector(0, 4.5, 0), size=vector(4, 1.5, 4), color=color.cyan, emissive=True)
container = box(pos=vector(0, 3 - L, 0), size=vector(3, 3, 3), color=color.orange, texture=textures.wood)
wire = cylinder(radius=0.08, color=color.white)


# --- 시각적 피드백 요소 ---
# 1. 타겟 마커 (움직이는 목표)
target_x = 0.0
target_z = 0.0
target_marker = ring(pos=vector(target_x, -L - 9, target_z), axis=vector(0, 1, 0), radius=4, thickness=1,
                    color=color.green, emissive=True)
target_pole = cylinder(pos=vector(target_x, -L - 9, target_z), axis=vector(0, L, 0), radius=0.1, color=color.green,
                      opacity=0.3)


# 2. 바람 화살표
wind_arrow = arrow(pos=container.pos, axis=vector(0, 0, 0), color=color.white, visible=False)


# 3. UI 정보
info_text = label(pos=vector(-40, 30, 0), text="", height=15, color=color.white, box=False, align='left')
ctrl_text = label(pos=vector(-40, 25, 0), text="[WASD]: Move Target Zone\n[Arrows]: Wind Disturbance", height=12,
                 color=color.yellow, box=False, align='left')


# --- 4. 시뮬레이션 루프 ---
state_x = np.zeros(4)  # [x, x_dot, th, th_dot]
state_z = np.zeros(4)
dt = 0.01
sim_time = 0.0
keys_down = set()




def on_keydown(evt): keys_down.add(evt.key)




def on_keyup(evt):
   if evt.key in keys_down: keys_down.remove(evt.key)




scene.bind('keydown', on_keydown)
scene.bind('keyup', on_keyup)




def dynamics(state, u, wind, M_sys):
   # 비선형 동역학 (Non-linear Dynamics)
   p, v, th, w = state
   sin_t, cos_t = np.sin(th), np.cos(th)


   M_mat = np.array([[M_sys + m_load, m_load * L * cos_t], [m_load * L * cos_t, m_load * L ** 2]])
   F_vec = np.array([
       u - b_fric * v + m_load * L * sin_t * w ** 2,
       -m_load * g * L * sin_t + wind * L * cos_t
   ])


   try:
       acc = np.linalg.solve(M_mat, F_vec)
   except:
       acc = np.array([0, 0])
   return np.array([v, acc[0], w, acc[1]])




while True:
   rate(1 / dt)


   # --- 입력 처리 ---
   # 1. 타겟 이동 (WASD) -> 목표값(Reference) 변경
   move_speed = 15.0 * dt  # 타겟 이동 속도
   if 'w' in keys_down: target_z -= move_speed
   if 's' in keys_down: target_z += move_speed
   if 'a' in keys_down: target_x -= move_speed
   if 'd' in keys_down: target_x += move_speed


   # 타겟 범위 제한 (프레임 밖으로 안 나가게)
   target_x = np.clip(target_x, -25, 25)
   target_z = np.clip(target_z, -35, 35)


   # 타겟 마커 업데이트
   target_marker.pos = vector(target_x, -L - 9, target_z)
   target_pole.pos = vector(target_x, -L - 9, target_z)


   # 2. 바람 외력 (화살표) -> Disturbance
   wx, wz = 0.0, 0.0
   w_mag = 150.0
   if 'left' in keys_down: wx -= w_mag
   if 'right' in keys_down: wx += w_mag
   if 'up' in keys_down: wz -= w_mag
   if 'down' in keys_down: wz += w_mag


   # --- LQR 제어 ---
   # 목표 상태 벡터 (속도와 각도는 0이어야 함)
   des_x = np.array([target_x, 0, 0, 0])
   des_z = np.array([target_z, 0, 0, 0])


   # 에러 계산 (e = x - r)
   err_x = state_x - des_x
   err_z = state_z - des_z


   # 제어 입력 (u = -K * error)
   u_x = -np.dot(K_x, err_x).item()
   u_z = -np.dot(K_z, err_z).item()


   # 액추에이터 한계 (Saturation)
   u_x = np.clip(u_x, -2500, 2500)
   u_z = np.clip(u_z, -6000, 6000)


   # --- 물리 업데이트 (RK4) ---
   # X축
   k1x = dynamics(state_x, u_x, wx, M_trolley)
   k2x = dynamics(state_x + 0.5 * dt * k1x, u_x, wx, M_trolley)
   k3x = dynamics(state_x + 0.5 * dt * k2x, u_x, wx, M_trolley)
   k4x = dynamics(state_x + dt * k3x, u_x, wx, M_trolley)
   state_x += (dt / 6) * (k1x + 2 * k2x + 2 * k3x + k4x)


   # Z축
   k1z = dynamics(state_z, u_z, wz, M_bridge + M_trolley)
   k2z = dynamics(state_z + 0.5 * dt * k1z, u_z, wz, M_bridge + M_trolley)
   k3z = dynamics(state_z + 0.5 * dt * k2z, u_z, wz, M_bridge + M_trolley)
   k4z = dynamics(state_z + dt * k3z, u_z, wz, M_bridge + M_trolley)
   state_z += (dt / 6) * (k1z + 2 * k2z + 2 * k3z + k4z)


   sim_time += dt


   # --- 렌더링 ---
   px, _, thx, _ = state_x
   pz, _, thz, _ = state_z


   bridge.pos.z = pz
   trolley.pos = vector(px, 4.5, pz)


   # 컨테이너 위치 계산 (3D 기하학)
   c_x = px + L * np.sin(thx)
   c_z = pz + L * np.sin(thz)
   c_y = 3 - L * np.cos(thx) * np.cos(thz)
   container.pos = vector(c_x, c_y, c_z)


   wire.pos = trolley.pos
   wire.axis = container.pos - trolley.pos
   container.up = -wire.axis.norm()
   container.axis = vector(1, 0, 0).cross(container.up).cross(container.up)


   if abs(wx) + abs(wz) > 0:
       wind_arrow.visible = True
       wind_arrow.pos = container.pos
       wind_arrow.axis = vector(wx, 0, wz).norm() * 10
   else:
       wind_arrow.visible = False


   info_text.text = f"Target: ({target_x:.1f}, {target_z:.1f})\nCrane: ({px:.1f}, {pz:.1f})\nError: ({px - target_x:.1f}, {pz - target_z:.1f})"
