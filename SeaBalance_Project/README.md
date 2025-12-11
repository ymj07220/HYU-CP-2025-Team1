# 🏗️ Sea Balance: 스마트 항만 크레인 자동화 시스템 (Smart Port Crane Automation)

**한양대학교 ERICA 지능정보양자공학과 전산물리 1조 (Sea Balance)**

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![VPython](https://img.shields.io/badge/Library-VPython-orange)
![Control](https://img.shields.io/badge/Control-LQR-green)

## 📖 프로젝트 개요 (Overview)
본 프로젝트는 항만 크레인(Gantry Crane) 운용 시 발생하는 화물의 흔들림(Sway)을 최소화하기 위한 **지능형 자동 제어 시뮬레이션**입니다.
단순 PID 제어를 넘어, **LQR (Linear Quadratic Regulator) 최적 제어** 기법을 적용하여 다음과 같은 극한 환경에서도 안정적인 운송을 구현했습니다.

* **🌪️ 외란 극복:** 돌풍(Gust), 난류(Turbulence) 등 불규칙한 바람
* **⚙️ 현실적 물리:** 호이스팅(Hoisting) 시 발생하는 **코리올리 힘(Coriolis Force)** 및 공기 저항 반영
* **🛑 하드웨어 제약:** 현실적인 모터 속도 제한(Speed Limit) 및 역기전력 브레이킹 구현

## 🎯 핵심 기능 (Key Features)
1. **Realistic Physics Engine (VPython)**
   - 줄 길이 변화(Hoisting)에 따른 비선형 동역학 구현
   - 컨테이너의 공기 저항(Drag) 및 트롤리 마찰 계수 반영
2. **Advanced LQR Control**
   - 상태 공간 방정식(State-Space Equation) 기반의 최적 제어기 설계
   - 가중치 행렬(Q, R) 튜닝을 통한 에너지 효율 vs 성능 최적화
3. **Simulation Scenarios (MK10 vs MK11)**
   - **MK10 (Unlimited):** 이상적인 환경에서의 고속 제어
   - **MK11 (Realistic):** 속도 제한 및 공기 저항이 적용된 현실적 제어 비교

## 🛠️ 기술 스택 (Tech Stack)
* **Simulation:** Python, VPython, NumPy, SciPy
* **Control Theory:** Python Control Library (`control`)
* **Hardware Verification:** Arduino (Encoder Test)
* **Data Analysis:** Matplotlib, Pandas (CSV Logging)

## 🚀 실행 방법 (How to Run)
필요한 라이브러리를 설치한 후 메인 시뮬레이션을 실행합니다.

```bash
# 1. 라이브러리 설치
pip install vpython numpy control matplotlib scipy pandas

# 2. 메인 시뮬레이션 실행 (MK10 vs MK11 비교)
python src/main_simulation.py