import numpy as np
import time


# control 라이브러리 확인
try:
   import control as ct


   HAS_CONTROL_LIB = True
except ImportError:
   HAS_CONTROL_LIB = False
   print("Warning: 'control' library not found. Using default gains.")


from vpython import *


# --- 1. 물리 및 LQR 설정 ---
# 물리 파라미터
M = 20.0  # 트롤리 질량 (kg)
m = 100.0  # 화물 질량 (kg)
L = 30.0  # 로프 길이 (m)
g = 9.81  # 중력 가속도
b_cart = 0.7  # 트롤리 마찰 계수
b_pendulum = 0.7  # 진자 공기저항 (X축, Z축 공통 적용)


# --- LQR 제어기 설계 (X축 방향 운동에 대해서만 적용) ---
# 상태 변수: [x, x_dot, theta_x, theta_x_dot]
# 트롤리는 X축으로만 움직이므로 Z축(횡방향) 흔들림은 제어 불가능(Uncontrollable)입니다.
A = np.array([
   [0, 1, 0, 0],
   [0, -b_cart / M, (m * g) / M, 0],
   [0, 0, 0, 1],
   [0, -b_cart / (M * L), -(M + m) * g / (M * L), -b_pendulum / (M * L)]
])
B = np.array([[0], [1 / M], [0], [-1 / (M * L)]])


# 가중치 설정
Q = np.diag([100.0, 1.0, 50000.0, 100.0])  # 각도 오차에 매우 큰 가중치
R = np.array([[0.01]])


# 게인 계산
if HAS_CONTROL_LIB:
   try:
       K, _, _ = ct.lqr(A, B, Q, R)
       print("LQR Gain computed:", K)
   except Exception as e:
       print("LQR Error:", e)
       K = np.array([[-100.0, -60.0, 3500.0, 1200.0]])
else:
   # 미리 계산된 안정적인 게인 값
   K = np.array([[-100.0, -60.0, 3500.0, 1200.0]])


# 목표 상태 (X축 15m 지점으로 이동)
desired_state_x = np.array([15.0, 0.0, 0.0, 0.0])


# --- 2. VPython 3D 씬 설정 ---
scene = canvas(
   title='<b>3D Gantry Crane Simulator with 3D Wind Force</b><br>Trolley controls X-axis sway only. Z-axis sway is natural damping.',
   width=1200,
   height=700,
   background=color.gray(0.1),
   resizable=True
)


# 카메라 초기 설정 (3차원감을 위해 대각선 위에서 바라봄)
scene.camera.pos = vector(40, 20, 50)
scene.camera.axis = vector(-25, -20, -50)
scene.range = 35


# 바닥 및 레일
ground = box(pos=vector(15, -L - 10, 0), size=vector(100, 1, 60), color=color.gray(0.2))
rail = box(pos=vector(15, 0.5, 0), size=vector(80, 0.5, 2), color=color.gray(0.6))  # 레일은 X축으로 뻗음
rail_support1 = box(pos=vector(-25, -L / 2, 0), size=vector(2, L + 2, 2), color=color.gray(0.4))
rail_support2 = box(pos=vector(55, -L / 2, 0), size=vector(2, L + 2, 2), color=color.gray(0.4))


# 트롤리 (X축 이동)
cart = box(pos=vector(0, 1, 0), size=vector(4, 1.5, 3), color=color.cyan, emissive=True)


# 화물 (컨테이너)
container = box(pos=vector(0, 1 - L, 0), size=vector(3, 2.5, 3), color=color.orange)


# 와이어
wire = cylinder(radius=0.08, color=color.white)


# 목표 지점 표시
target_marker = box(pos=vector(desired_state_x[0], -L - 10, 0), size=vector(1, 0.5, 60), color=color.green,
                   emissive=True)
target_label = label(pos=vector(desired_state_x[0], -L - 5, 0), text="TARGET LINE", color=color.green, height=15,
                    box=False)


# 외력(바람) 시각화 화살표
wind_arrow = arrow(pos=container.pos, axis=vector(0, 0, 0), color=color.yellow, shaftwidth=0.5, headwidth=1)
force_label = label(pos=vector(0, 0, 0), text="", height=15, box=False, color=color.yellow, opacity=0, border=0)


# UI 텍스트
info_text = label(pos=vector(15, 15, 0), text='', height=15, box=False, color=color.white)
control_guide = label(pos=vector(5, 5, 0),
                     text='[Arrow Keys]: Apply Wind (Left/Right: X-axis, Up/Down: Z-axis)',
                     height=12, box=False, color=color.yellow)


# --- 3. 시뮬레이션 상태 변수 ---
# 전체 상태: [x, x_dot, theta_x, theta_x_dot, theta_z, theta_z_dot]
# theta_x: 레일 방향 흔들림
# theta_z: 레일 수직(깊이) 방향 흔들림
state_full = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])


dt = 0.01
sim_time = 0.0


# 외력 벡터 (Fx, Fz) - Fy는 무시 (로프 장력 방향이므로)
wind_force = vector(0, 0, 0)


# 키보드 입력 처리
keys_down = set()




def on_keydown(evt):
   keys_down.add(evt.key)




def on_keyup(evt):
   if evt.key in keys_down:
       keys_down.remove(evt.key)




scene.bind('keydown', on_keydown)
scene.bind('keyup', on_keyup)




def update_wind_force():
   global wind_force
   fx = 0.0
   fz = 0.0
   force_mag = 100.0  # 바람의 세기 (N)


   if 'left' in keys_down:  fx -= force_mag
   if 'right' in keys_down: fx += force_mag
   if 'up' in keys_down:    fz -= force_mag  # 화면 안쪽으로
   if 'down' in keys_down:  fz += force_mag  # 화면 바깥쪽으로


   wind_force = vector(fx, 0, fz)




# --- 4. 동역학 함수 (3D 분리 모델) ---
def dynamics_3d(state, u, wind_vec):
   # 상태 언패킹
   x, x_dot, th_x, th_x_dot, th_z, th_z_dot = state


   # 1) X-Y 평면 운동 (LQR 제어 대상)
   # 기존의 비선형 dynamics 식 사용
   Sy = np.sin(th_x)
   Cy = np.cos(th_x)


   # 질량 행렬
   M_mat = np.array([
       [M + m, m * L * Cy],
       [m * L * Cy, m * L ** 2]
   ])


   # 코리올리, 중력, 마찰, 외력(바람 X 성분)
   wind_torque_x = wind_vec.x * L * Cy  # 토크 = 힘 * 거리 * cos(theta)


   f_vec = np.array([
       u - b_cart * x_dot + m * L * Sy * th_x_dot ** 2,
       -m * g * L * Sy - b_pendulum * th_x_dot + wind_torque_x
   ])


   try:
       accels_x = np.linalg.solve(M_mat, f_vec)
       x_ddot = accels_x[0]
       th_x_ddot = accels_x[1]
   except:
       x_ddot, th_x_ddot = 0, 0


   # 2) Z-Y 평면 운동 (비제어, 자연 감쇠)
   # 단순 진자 운동 방정식 (근사치: small angle approximation)
   # L * theta_z_ddot + g * sin(theta_z) + damping = Wind_Force_Z / m
   # 정확히는 토크 평형: I * alpha = tau
   # (m*L^2) * th_z_ddot = -m*g*L*sin(th_z) - b*th_z_dot + Wind_Z * L * cos(th_z)


   Cz = np.cos(th_z)
   wind_torque_z = wind_vec.z * L * Cz


   numerator_z = wind_torque_z - m * g * L * np.sin(th_z) - b_pendulum * th_z_dot
   th_z_ddot = numerator_z / (m * L ** 2)


   return np.array([x_dot, x_ddot, th_x_dot, th_x_ddot, th_z_dot, th_z_ddot])




# --- 5. 메인 루프 ---
print("3D Crane Simulation Started.")


while True:
   rate(1 / dt)


   update_wind_force()


   # 1. LQR 제어 입력 계산 (X축 방향만 고려)
   # 현재 X축 상태
   current_x_state = np.array([state_full[0], state_full[1], state_full[2], state_full[3]])
   error_x = current_x_state - desired_state_x


   # 제어 입력 u = -K * x
   if K.ndim == 1:
       u_lqr = -np.dot(K, error_x)
   else:
       u_lqr = -np.dot(K, error_x).item()


   u_lqr = np.clip(u_lqr, -1200, 1200)  # 모터 힘 제한


   # 2. 3D 동역학 업데이트 (RK4)
   k1 = dynamics_3d(state_full, u_lqr, wind_force)
   k2 = dynamics_3d(state_full + 0.5 * dt * k1, u_lqr, wind_force)
   k3 = dynamics_3d(state_full + 0.5 * dt * k2, u_lqr, wind_force)
   k4 = dynamics_3d(state_full + dt * k3, u_lqr, wind_force)


   state_full += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
   sim_time += dt


   # 3. 시각화 업데이트


   # 좌표 변환 (Spherical -> Cartesian)
   # VPython 좌표계: X(좌우), Y(위아래), Z(깊이)
   cart_pos_x = state_full[0]
   theta_x = state_full[2]  # X축 상의 각도
   theta_z = state_full[4]  # Z축 상의 각도 (Lateral Sway)


   # 트롤리 위치
   cart.pos.x = cart_pos_x


   # 컨테이너 위치 계산 (3D 공간)
   # Y축이 높이이므로, 로프 길이에 따른 위치는 다음과 같습니다.
   # small angle 근사 없이 삼각함수 적용
   # container_x = cart_x + L * sin(th_x)
   # container_z = L * sin(th_z)
   # container_y = 1 - L * cos(th_x) * cos(th_z) (높이 보정)


   cont_x = cart_pos_x + L * np.sin(theta_x)
   cont_z = L * np.sin(theta_z)
   # Y좌표는 두 각도의 코사인 성분의 곱으로 근사 (피타고라스)
   # 완벽한 구면 좌표계는 아니지만, 크레인 거동 시각화에 적합
   cont_y = 1 - L * np.cos(theta_x) * np.cos(theta_z)


   container.pos = vector(cont_x, cont_y, cont_z)


   # 컨테이너 회전 (줄에 매달린 느낌)
   # Up 벡터를 로프 방향으로 설정하는 것이 가장 자연스러움
   rope_vec = container.pos - cart.pos
   wire.pos = cart.pos
   wire.axis = rope_vec


   # 컨테이너 자체의 기울기 업데이트 (로프 방향과 일치)
   container.up = -rope_vec.norm()
   container.axis = vector(0, 0, 1).cross(container.up).cross(container.up)  # 축 정렬 보정


   # 4. 바람 화살표 업데이트
   if wind_force.mag > 0:
       wind_arrow.visible = True
       wind_arrow.pos = container.pos
       # 힘의 방향으로 화살표가 뻗어나가도록 (시각적 과장 포함)
       wind_arrow.axis = wind_force.norm() * 10
       force_label.visible = True
       force_label.pos = container.pos + vector(0, -3, 0)
       force_label.text = f"Wind: {wind_force.mag:.0f} N"
   else:
       wind_arrow.visible = False
       force_label.visible = False


   # 5. 상태 텍스트
   info_text.text = (
       f"Time: {sim_time:.1f}s\n"
       f"Cart Pos X: {cart_pos_x:.2f}m (Goal: 15m)\n"
       f"Sway X (Controlled): {np.degrees(theta_x):.2f} deg\n"
       f"Sway Z (Natural): {np.degrees(theta_z):.2f} deg\n"
       f"Control Force: {u_lqr:.1f} N")
