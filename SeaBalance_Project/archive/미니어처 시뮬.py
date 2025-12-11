import numpy as np
from vpython import *
import time


# control 라이브러리 확인
try:
   import control as ct


   HAS_CONTROL_LIB = True
except ImportError:
   HAS_CONTROL_LIB = False
   print("Warning: 'control' library not found. Using approximate default gains.")


# --- 1. 물리 및 LQR 설정 (실험실 스케일) ---
M = 3.8
m = 0.200
L = 0.3
g = 9.81
b_cart = 0.8
b_pendulum = 0.001
cont_len_x = 0.03


# LQR 제어기 설계
A = np.array([
   [0, 1, 0, 0],
   [0, -b_cart / M, (m * g) / M, 0],
   [0, 0, 0, 1],
   [0, -b_cart / (M * L), -(M + m) * g / (M * L), -b_pendulum / (M * L)]
])
B = np.array([[0], [1 / M], [0], [-1 / (M * L)]])


Q = np.diag([0.08, 0.02, 0.2, 0.07])
R = np.array([[0.7]])


if HAS_CONTROL_LIB:
   try:
       K, _, _ = ct.lqr(A, B, Q, R)
       print("Computed Lab-Scale LQR Gain:", K)
   except Exception as e:
       print("LQR Calculation Error:", e)
       K = np.array([[-2.0, -1.0, 3.0, 1.0]])
else:
   K = np.array([[-0.1, -0.3, 0.7, 0.5]])


# 목표 상태
target_distance = 0.10
desired_state_x = np.array([target_distance, 0.0, 0.0, 0.0])


# 2. VPython 3D 씬 설정
scene = canvas(
   title='<b> 크레인 모형 시뮬레이터</b><br>5초 대기 후 90도 낙하 시작',
   width=1400,
   height=800,
   background=color.gray(0.9),
   resizable=True
)


scene.camera.pos = vector(0.1, -0.25, 0.6)
scene.camera.axis = vector(0, -0.1, -0.6)
scene.range = 0.65


distant_light(direction=vector(0.5, 1, 1), color=color.white)


ground = box(pos=vector(0.1, -L - 0.1, 0), size=vector(1.0, 0.02, 0.6), color=color.gray(0.3))
rail = box(pos=vector(0.1, 0.01, 0), size=vector(0.8, 0.01, 0.04), color=color.gray(0.7))
support_h = L + 0.05
rail_support1 = box(pos=vector(-0.3, -L / 2, 0), size=vector(0.02, support_h, 0.05), color=color.gray(0.5))
rail_support2 = box(pos=vector(0.5, -L / 2, 0), size=vector(0.02, support_h, 0.05), color=color.gray(0.5))


cart_w, cart_h, cart_d = 0.06, 0.03, 0.05
cart = box(pos=vector(0, 0.03, 0), size=vector(cart_w, cart_h, cart_d), color=color.cyan, emissive=False)


load_size = 0.03
container = box(pos=vector(0, 1, 0), size=vector(0.02, 0.01, 0.01), color=color.orange)
wire = cylinder(radius=0.001, color=color.black)


target_marker = box(pos=vector(desired_state_x[0], -L / 2, 0), size=vector(0.002, L, 0.1),
                   color=color.green, opacity=0.15)
target_text_pos = vector(desired_state_x[0], -L - 0.05, 0)
target_label = label(pos=target_text_pos, text="목표 (10cm)", color=color.green, height=12, box=False, opacity=0)


wind_arrow = arrow(pos=container.pos, axis=vector(0, 0, 0), color=color.red, shaftwidth=0.005, headwidth=0.01)
info_text = label(pos=vector(0.1, 0.2, 0), text='', height=15, box=False, color=color.black)


# 3. 시뮬레이션 상태 변수 (초기값: 목표위치, 각도 90도)
state_full = np.array([target_distance, 0.0, np.pi / 2, 0.0, 0.0, 0.0])


dt = 0.01
sim_time = 0.0
wind_force = vector(0, 0, 0)
keys_down = set()




def on_keydown(evt): keys_down.add(evt.key)




def on_keyup(evt):
   if evt.key in keys_down: keys_down.remove(evt.key)




scene.bind('keydown', on_keydown)
scene.bind('keyup', on_keyup)




def update_wind_force():
   global wind_force
   fx, fz = 0.0, 0.0
   force_mag = 0.5
   if 'left' in keys_down:  fx -= force_mag
   if 'right' in keys_down: fx += force_mag
   if 'up' in keys_down:    fz -= force_mag
   if 'down' in keys_down:  fz += force_mag
   wind_force = vector(fx, 0, fz)




def dynamics_3d(state, u, wind_vec):
   x, x_dot, th_x, th_x_dot, th_z, th_z_dot = state
   Sy = np.sin(th_x)
   Cy = np.cos(th_x)
   M_mat = np.array([[M + m, m * L * Cy], [m * L * Cy, m * L ** 2]])
   wind_torque_x = wind_vec.x * L * Cy
   f_vec = np.array(
       [u - b_cart * x_dot + m * L * Sy * th_x_dot ** 2, -m * g * L * Sy - b_pendulum * th_x_dot + wind_torque_x])


   try:
       accels_x = np.linalg.solve(M_mat, f_vec)
       x_ddot, th_x_ddot = accels_x[0], accels_x[1]
   except:
       x_ddot, th_x_ddot = 0, 0


   Cz = np.cos(th_z)
   wind_torque_z = wind_vec.z * L * Cz
   numerator_z = wind_torque_z - m * g * L * np.sin(th_z) - b_pendulum * th_z_dot
   th_z_ddot = numerator_z / (m * L ** 2)
   return np.array([x_dot, x_ddot, th_x_dot, th_x_ddot, th_z_dot, th_z_ddot])




print("Simulation Ready. Waiting 3 seconds...")


# ----------------------------------------------------
# [추가됨] 대기 시간을 위한 변수
# ----------------------------------------------------
start_wait_time = 5.0  # 3초 대기
elapsed_wait = 0.0
# ----------------------------------------------------


while True:
   rate(1 / dt)
   update_wind_force()


   # ----------------------------------------------------
   # [수정됨] 3초 대기 로직 (물리 연산만 건너뜀)
   # ----------------------------------------------------
   if elapsed_wait < start_wait_time:
       elapsed_wait += dt
       u_lqr = 0.0  # 대기 중 모터 힘 0


       # 3. 시각화 업데이트 (물리는 멈췄지만 화면은 계속 그려서 렉 해소 확인)
       # 아래 시각화 코드는 공통으로 실행됨


       # 화면에 카운트다운 표시
       display_text = f"시뮬레이션 대기 중... {start_wait_time - elapsed_wait:.1f}초 후 시작!"


   else:
       # 3초가 지나면 실제 물리 연산 시작


       # 1. LQR 제어
       current_x_state = np.array([state_full[0], state_full[1], state_full[2], state_full[3]])
       error_x = current_x_state - desired_state_x


       if K.ndim == 1:
           u_lqr = -np.dot(K, error_x)
       else:
           u_lqr = -np.dot(K, error_x).item()


       u_lqr = np.clip(u_lqr, -5.0, 5.0)


       # 2. RK4 적분
       k1 = dynamics_3d(state_full, u_lqr, wind_force)
       k2 = dynamics_3d(state_full + 0.5 * dt * k1, u_lqr, wind_force)
       k3 = dynamics_3d(state_full + 0.5 * dt * k2, u_lqr, wind_force)
       k4 = dynamics_3d(state_full + dt * k3, u_lqr, wind_force)
       state_full += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
       sim_time += dt


       display_text = (
           f"트롤리 위치: {state_full[0] * 100:.1f} cm (목표: {target_distance * 100:.1f}cm)\n"
           f"X축 진동: {np.degrees(state_full[2]):.2f} (도)\n"
           f"모터 출력: {u_lqr:.2f} N"
       )
   # ----------------------------------------------------


   # 3. 시각화 업데이트 (매 프레임 실행됨)
   cart_pos_x = state_full[0]
   theta_x = state_full[2]
   theta_z = state_full[4]


   cart.pos.x = cart_pos_x
   cont_x = cart_pos_x + L * np.sin(theta_x)
   cont_z = L * np.sin(theta_z)
   cont_y = - L * np.cos(theta_x) * np.cos(theta_z)
   container.pos = vector(cont_x, cart.pos.y + cont_y, cont_z)


   rope_vec = container.pos - cart.pos
   wire.pos = cart.pos
   wire.axis = rope_vec
   container.up = -rope_vec.norm()
   axis_direction = vector(0, 0, 1).cross(container.up).cross(container.up).norm()
   container.axis = axis_direction * cont_len_x


   if wind_force.mag > 0:
       wind_arrow.visible = True
       wind_arrow.pos = container.pos
       wind_arrow.axis = wind_force.norm() * (0.05 + wind_force.mag * 0.05)
   else:
       wind_arrow.visible = False


   info_text.text = display_text


