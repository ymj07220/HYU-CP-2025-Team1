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


print("Initializing High-Fidelity Port Simulator...")


# ==========================================
# 1. 물리 파라미터 & 시스템 설정
# ==========================================
# 크레인 제원 (Constraints)
RAIL_SPAN_X = 60.0  # 좌우 레일 간격 (m)
RAIL_LENGTH_Z = 180.0  # 레일 전체 길이 (m)
LEG_WIDTH = 5.0  # 다리 두께 여유분


# 이동 가능 범위 (Safety Margins)
# 트롤리는 다리 사이(Span) 안쪽으로만 다닐 수 있음
LIMIT_X = (RAIL_SPAN_X / 2) - LEG_WIDTH - 2.0
# 브릿지는 레일 길이 안쪽으로만 다닐 수 있음
LIMIT_Z = (RAIL_LENGTH_Z / 2) - 6.0


# 물리 상수
M_trolley = 20.0 #트롤리 질량
M_bridge = 200.0  # 브릿지 질량 트러스 구조로 인해 더 무거워짐
m_load = 10.0 #화물 질량
L = 30.0
g = 9.81
b_fric = 1.0 #트롤리 마찰계수




# LQR 게인 계산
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
# 2. 시뮬레이션 환경 (Scene Setup)
# ==========================================
scene = canvas(
   title='<b>Pro-Grade Port Crane Simulator</b><br>WASD: Move Target (Restricted Zone) | Arrows: Wind',
   width=1920, height=1080,
   background=vector(0.5, 0.7, 0.9),  # 하늘색
   center=vector(0, 10, 0)
)


# 카메라 뷰 설정
scene.camera.pos = vector(80, 60, 100)
scene.camera.axis = vector(-80, -60, -100)


# 바닥 및 레일
ground_level = 0
quay_edge = 60


# 1) 바닥 (에이프런)
ground = box(pos=vector((quay_edge - 140) / 2, ground_level - 1, 0),
            size=vector(140 + quay_edge, 2, RAIL_LENGTH_Z + 40),
            color=vector(0.3, 0.3, 0.35))  # 진한 콘크리트 색


# 2) 바다
sea_level = ground_level - 3
sea = box(pos=vector(quay_edge + 80, sea_level - 1, 0),
         size=vector(160, 2, RAIL_LENGTH_Z + 100),
         color=vector(0, 0.2, 0.5), opacity=0.8, shininess=0.8)


# 3) 안벽 (Quay Wall)
quay_wall = box(pos=vector(quay_edge, ground_level - 4, 0),
               size=vector(2, 8, RAIL_LENGTH_Z + 40), color=color.gray(0.4))


# 4) 레일 (X축 기준 좌우 배치)
rail_y = ground_level + 0.2
for x_pos in [-RAIL_SPAN_X / 2, RAIL_SPAN_X / 2]:
   # 레일 본체
   box(pos=vector(x_pos, rail_y, 0), size=vector(0.5, 0.4, RAIL_LENGTH_Z), color=color.gray(0.2))
   # 침목 (디테일)
   for z in range(int(-RAIL_LENGTH_Z / 2), int(RAIL_LENGTH_Z / 2), 4):
       box(pos=vector(x_pos, ground_level + 0.05, z), size=vector(2, 0.1, 1), color=color.black)


# 5) 이동 한계 표시 (바닥에 붉은 선)
limit_frame = curve(pos=[
   vector(-LIMIT_X, 0.1, -LIMIT_Z), vector(LIMIT_X, 0.1, -LIMIT_Z),
   vector(LIMIT_X, 0.1, LIMIT_Z), vector(-LIMIT_X, 0.1, LIMIT_Z),
   vector(-LIMIT_X, 0.1, -LIMIT_Z)
], color=color.red, radius=0.2, visible=False)  # 디버깅용 (평소엔 안보임)




# ==========================================
# 3. 고정밀 크레인 모델링 (Detailed Structure)
# ==========================================


# 헬퍼 함수: 트러스(Truss) 구조 만들기 (X자 교차 빔)
def make_truss_leg(start_pos, end_pos, width):
   parts = []
   vec = end_pos - start_pos
   length = vec.mag
   axis_norm = vec.norm()


   # 메인 기둥 2개
   col1 = cylinder(pos=start_pos + vector(0, 0, width / 2), axis=vec, radius=0.4, color=vector(0.8, 0.1, 0.1))
   col2 = cylinder(pos=start_pos + vector(0, 0, -width / 2), axis=vec, radius=0.4, color=vector(0.8, 0.1, 0.1))
   parts.extend([col1, col2])


   # 지그재그 브레이싱 (X자)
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


def create_detailed_bridge():
   parts = []


   # 치수 설정
   leg_h = L + 8  # 다리 높이
   top_y = rail_y + leg_h  # 상판 Y 위치 (빈틈 없이 계산)
   leg_spread_z = 8  # 다리 하부 폭 (Z축)
   leg_top_width = 4  # 다리 상부 폭 (좁아짐)


   off_x = RAIL_SPAN_X / 2


   # 1. 하부 보기 (Bogie System)
   for x_side in [-off_x, off_x]:
       # 보기 프레임
       parts.append(box(pos=vector(x_side, rail_y + 0.8, 0), size=vector(2, 1.6, 14), color=color.gray(0.3)))
       # 바퀴 4쌍
       for zw in [-5, -2, 2, 5]:
           parts.append(cylinder(pos=vector(x_side - 0.6, rail_y + 0.4, zw), axis=vector(1.2, 0, 0), radius=0.6,
                                 color=color.black))


   # 2. A-Frame 트러스 다리 (좌우)
   # 왼쪽 다리 (기울어짐)
   leg_L_start = vector(-off_x, rail_y + 1.6, 0)
   leg_L_end = vector(-off_x + 3, top_y, 0)  # 약간 안쪽으로 모임


   # 트러스 생성 함수 호출 (복잡한 지오메트리 생성)
   parts.extend(make_truss_leg(vector(-off_x, rail_y + 1.6, 0), vector(-off_x + 2, top_y, 0), leg_spread_z))
   parts.extend(make_truss_leg(vector(off_x, rail_y + 1.6, 0), vector(off_x - 2, top_y, 0), leg_spread_z))


   # 3. 상부 거더 (Top Girder) - 더블 빔 구조
   beam_len = RAIL_SPAN_X + 25  # 캔틸레버 포함
   beam_h = 2.5
   beam_w = 3.0


   # 메인 빔 2개 (평행)
   parts.append(box(pos=vector(0, top_y + beam_h / 2, beam_w / 2), size=vector(beam_len, beam_h, 0.8),
                    color=vector(0.8, 0.1, 0.1)))
   parts.append(box(pos=vector(0, top_y + beam_h / 2, -beam_w / 2), size=vector(beam_len, beam_h, 0.8),
                    color=vector(0.8, 0.1, 0.1)))


   # 빔 연결 부재 (바닥판 느낌)
   parts.append(box(pos=vector(0, top_y + 0.2, 0), size=vector(beam_len, 0.4, beam_w), color=color.gray(0.2)))


   # 4. 제어실 (Cabin) - 흰색 박스 + 창문
   cab_pos = vector(-off_x - 2, top_y - 2, 4)
   parts.append(box(pos=cab_pos, size=vector(3, 3.5, 2.5), color=color.white))  # 본체
   parts.append(box(pos=cab_pos + vector(0, 0.5, 1.3), size=vector(2.5, 1.5, 0.1), color=color.cyan))  # 창문


   # 상단 안전 난간 (디테일)
   rail_h = top_y + beam_h + 0.5
   parts.append(box(pos=vector(0, rail_h, 0), size=vector(beam_len, 0.1, beam_w), color=color.gray(0.6)))


   return compound(parts), top_y




bridge, bridge_deck_y = create_detailed_bridge()




# 4. 트롤리 (Trolley) - 상세 모델
def create_detailed_trolley():
   parts = []
   # 본체 프레임
   parts.append(box(pos=vector(0, 0, 0), size=vector(4, 1.0, 3.5), color=vector(0.1, 0.1, 0.4)))  # 남색
   # 모터/권상기 커버
   parts.append(box(pos=vector(0, 0.8, 0), size=vector(2.5, 1.2, 2.5), color=color.gray(0.7)))
   # 바퀴 (4개)
   for x in [-1.5, 1.5]:
       for z in [-1.5, 1.5]:
           parts.append(
               cylinder(pos=vector(x, -0.6, z), axis=vector(0, 0.4, 0), radius=0.4, color=color.black))  # 수직 롤러 가이드 느낌
   return compound(parts)




trolley = create_detailed_trolley()
# 트롤리 위치 설정 (상판 바로 위)
trolley_y_level = bridge_deck_y + 1.8  # 빔 높이 고려
trolley.pos = vector(0, trolley_y_level, 0)


# 5. 화물 (Container & Spreader)
spreader = box(size=vector(3.1, 0.4, 3.1), color=vector(1, 0.8, 0))  # 노란색
container = box(size=vector(3, 3, 6), color=vector(0.8, 0.3, 0))  # 오렌지색 (z축으로 긴 컨테이너)
# 컨테이너 디테일 (문짝 라인)
box(pos=vector(0, 0, 3.01), size=vector(2.8, 2.8, 0.02), color=color.gray(0.3), parent=container)


wires = [cylinder(radius=0.04, color=color.white) for _ in range(4)]


# 6. 타겟 및 UI
target_x, target_z = 0.0, 0.0
# 타겟 마커 (바닥에 붙는 사각형 영역 표시)
target_zone = box(pos=vector(0, 0.1, 0), size=vector(4, 0.2, 4), color=color.green, opacity=0.5, emissive=True)
target_spotlight = local_light(pos=vector(0, 10, 0), color=color.green)


wind_arrow = arrow(color=color.red, shaftwidth=0.6, headwidth=1.2, visible=False)
info_label = label(pos=vector(0, 50, 0), text="System Ready", height=15, box=True, opacity=0.5)




# 7. 장식용 객체 (야적장)
def create_stack(px, pz):
   h = rd.randint(1, 4)
   cols = [vector(0.6, 0, 0), vector(0, 0.2, 0.6), vector(0, 0.4, 0)]
   for i in range(h):
       box(pos=vector(px, ground_level + 1.5 + i * 3, pz), size=vector(3, 3, 6), color=rd.choice(cols))




# 레일 바깥쪽에 컨테이너 쌓기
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


   # 1. 입력 및 타겟 이동
   move_spd = 15.0 * dt
   if 'w' in keys_down: target_z -= move_spd
   if 's' in keys_down: target_z += move_spd
   if 'a' in keys_down: target_x -= move_spd
   if 'd' in keys_down: target_x += move_spd


   # *** 핵심 수정: 이동 범위 제한 (Clamping) ***
   # 타겟이 물리적으로 불가능한 곳으로 가지 않도록 막습니다.
   target_x = np.clip(target_x, -LIMIT_X, LIMIT_X)
   target_z = np.clip(target_z, -LIMIT_Z, LIMIT_Z)


   # 타겟 마커 업데이트
   target_zone.pos = vector(target_x, ground_level + 0.1, target_z)
   target_spotlight.pos = target_zone.pos + vector(0, 5, 0)


   # 바람
   wx, wz = 0.0, 0.0
   w_mag = 250.0
   if 'left' in keys_down: wx -= w_mag
   if 'right' in keys_down: wx += w_mag
   if 'up' in keys_down: wz -= w_mag
   if 'down' in keys_down: wz += w_mag


   # 2. LQR 제어
   u_x = -np.dot(K_x, state_x - np.array([target_x, 0, 0, 0])).item()
   u_z = -np.dot(K_z, state_z - np.array([target_z, 0, 0, 0])).item()


   u_x = np.clip(u_x, -3000, 3000)
   u_z = np.clip(u_z, -8000, 8000)


   # 3. 물리 엔진
   state_x += dt * physics_step(state_x, u_x, wx, M_trolley)
   state_z += dt * physics_step(state_z, u_z, wz, M_bridge + M_trolley)


   # 4. 렌더링 업데이트
   px, _, thx, _ = state_x
   pz, _, thz, _ = state_z


   # 브릿지 이동 (Z축)
   bridge.pos.z = pz


   # 트롤리 이동 (X축 relative + Z축 follow)
   trolley.pos = vector(px, trolley_y_level, pz)


   # 화물 위치 (Single Pendulum Geometry)
   c_x = px + L * np.sin(thx)
   c_z = pz + L * np.sin(thz)
   c_y = trolley_y_level - L * np.cos(thx) * np.cos(thz)


   container.pos = vector(c_x, c_y - 2.0, c_z)
   spreader.pos = container.pos + vector(0, 1.7, 0)


   # 회전 매칭
   rope_vec = spreader.pos - trolley.pos
   spreader.up = -rope_vec.norm()
   # Z축으로 긴 컨테이너에 맞게 축 정렬 (Y축 회전 방지)
   spreader.axis = vector(0, 0, 1).cross(spreader.up).cross(spreader.up)
   container.up = spreader.up
   container.axis = spreader.axis  # 컨테이너도 Z축 방향


   # 와이어 4줄 (Visual)
   # 트롤리 연결점 (X방향으로 넓게)
   t_off_x, t_off_z = 1.5, 1.0
   tr_pts = [
       trolley.pos + vector(-t_off_x, -0.5, -t_off_z), trolley.pos + vector(t_off_x, -0.5, -t_off_z),
       trolley.pos + vector(-t_off_x, -0.5, t_off_z), trolley.pos + vector(t_off_x, -0.5, t_off_z)
   ]
   # 스프레더 연결점 (회전 적용)
   s_off_x, s_off_z = 1.5, 1.5
   offsets = [vector(-s_off_x, 0, -s_off_z), vector(s_off_x, 0, -s_off_z),
              vector(-s_off_x, 0, s_off_z), vector(s_off_x, 0, s_off_z)]


   for i in range(4):
       # 회전 행렬 근사 (Visual only)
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
