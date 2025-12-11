#include <Arduino.h>
#include <avr/interrupt.h>

// ================================================================
// ✅ 하드웨어 설정 (너 환경)
// ================================================================
#define ENCODER_A_PIN 9   // 검정(OUT A)
#define ENCODER_B_PIN 10  // 흰색(OUT B)

#define STEP_PIN 2
#define DIR_PIN  5
#define EN_PIN   8

// 너가 쓰는 마이크로스텝: 1/16 (X축 M0/M1/M2 점퍼 전부)
const int MICROSTEP_DIV = 16;

// 엔코더: E40S6-360 (각도 표시용)
static const long PPR = 360;              // A상 기준 pulses/rev
static const long COUNTS_PER_REV = PPR;   // 여기서는 "D9/D10 기반 /4 처리 후"를 1카운트로 씀

// ================================================================
// 🛠️ 튜닝(여기만 만지면 됨)
// ================================================================

// 모터 방향 반전
bool INVERT_DIR = false;
// 엔코더 A/B 반전(방향이 반대로 읽히면 true)
bool SWAP_ENC_AB = false;

// 0점 보정(각도 카운트)
long calibration = 0;

// ---------- [각도 PID] (흔들림 잡는 메인) ----------
double Kp_th = 2.0;      // 각도 P
double Ki_th = 0.0;      // 각도 I (처음엔 0 추천)
double Kd_th = 0.25;     // 각도 D (브레이크)

// ---------- [위치 PD] (원점 복귀/드리프트 방지) ----------
double Kp_x  = 0.003;    // 위치 P (너무 키우면 오히려 흔들림 커짐)
double Kd_x  = 0.02;     // 위치 D (브레이크)

// 적분 바람(윈드업) 제한
double I_LIMIT = 300.0;

// ===== 모터 속도/가속(너가 달그락 싫어하니 안정형) =====
double MAX_STEP_RATE  = 9000.0;    // steps/s (너무 높이면 스텝 유실/소음↑)
double ACCEL_UP       = 25000.0;   // 가속
double ACCEL_DOWN     = 60000.0;   // 감속(브레이크)

// 아주 작은 명령은 떨림 방지로 0 처리
double U_DEADBAND = 1.5;

// u -> speed 변환 세기 (작을수록 작은 u에도 빨라짐)
double U_SCALE = 25.0;

// 미분 필터(0~1): 클수록 반응 빠름, 작을수록 부드러움
double DERIV_ALPHA = 0.25;

// ================================================================
// ✅ 엔코더: PCINT + x4 디코딩(노이즈 전이 무시)
// ================================================================
volatile long encX4 = 0;         // x4 누적
volatile uint8_t lastState = 0;  // 2-bit

static inline uint8_t readAB_2bit_from_PINB() {
  // D9=PB1, D10=PB2
  uint8_t pinb = PINB;
  uint8_t a = (pinb >> 1) & 0x01;
  uint8_t b = (pinb >> 2) & 0x01;
  if (SWAP_ENC_AB) { uint8_t t=a; a=b; b=t; }
  return (a << 1) | b;
}

ISR(PCINT0_vect) {
  uint8_t state = readAB_2bit_from_PINB();
  uint8_t idx = (lastState << 2) | state;

  static const int8_t table[16] = {
     0, -1,  1,  0,
     1,  0,  0, -1,
    -1,  0,  0,  1,
     0,  1, -1,  0
  };

  encX4 += table[idx];
  lastState = state;
}

void setupEncoderPCINT() {
  pinMode(ENCODER_A_PIN, INPUT);
  pinMode(ENCODER_B_PIN, INPUT);

  lastState = readAB_2bit_from_PINB();

  PCICR |= (1 << PCIE0);                       // PortB PCINT enable
  PCMSK0 |= (1 << PCINT1) | (1 << PCINT2);     // D9, D10
}

// ================================================================
// 스텝모터 구동(속도 기반)
// ================================================================
long stepperPos = 0;           // "스텝 펄스 누적" (1/16 기준이면 그냥 한 펄스=1로 둬도 됨)
double currentRate = 0.0;      // steps/s
bool dirRight = true;
unsigned long lastStepUs = 0;

static inline double clampd(double v, double lo, double hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

// u(제어명령 크기) -> 목표 속도(steps/s)
double uToTargetRate(double uAbs) {
  if (uAbs <= U_DEADBAND) return 0.0;
  double z = uAbs - U_DEADBAND;

  // 완만한 포화: z/(z+U_SCALE)
  double ratio = z / (z + U_SCALE);   // 0~1
  return MAX_STEP_RATE * ratio;
}

void runStepper(unsigned long nowUs) {
  if (currentRate < 1.0) return;

  digitalWrite(DIR_PIN, dirRight ? HIGH : LOW);

  unsigned long periodUs = (unsigned long)(1000000.0 / currentRate);
  if (periodUs < 60) periodUs = 60; // 너무 작으면 UNO가 버벅일 수 있어 안전장치

  if ((unsigned long)(nowUs - lastStepUs) >= periodUs) {
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(2);
    digitalWrite(STEP_PIN, LOW);
    lastStepUs = nowUs;

    if (dirRight) stepperPos++;
    else stepperPos--;
  }
}

// ================================================================
// 메인
// ================================================================
unsigned long lastControlUs = 0;
unsigned long lastPrintMs = 0;

long lastTheta = 0;
long lastX = 0;

double thetaDotF = 0.0;
double xDotF = 0.0;

double thetaI = 0.0;

void setup() {
  Serial.begin(115200);

  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  pinMode(EN_PIN, OUTPUT);
  digitalWrite(EN_PIN, LOW);

  setupEncoderPCINT();

  Serial.println("=== PID Control (Angle PID + Position PD) ===");
  Serial.println("X axis microstep: 1/16 (M0/M1/M2 all ON)");
}

void loop() {
  unsigned long nowUs = micros();
  unsigned long nowMs = millis();

  // ---- 제어 루프 주기(1kHz) ----
  const unsigned long CONTROL_PERIOD_US = 1000;
  if (lastControlUs == 0) lastControlUs = nowUs;

  if ((unsigned long)(nowUs - lastControlUs) >= CONTROL_PERIOD_US) {
    double dt = (nowUs - lastControlUs) * 1e-6;
    lastControlUs = nowUs;

    // 엔코더 원자적 읽기
    long localEncX4;
    noInterrupts();
    localEncX4 = encX4;
    interrupts();

    // x4 -> /4 해서 "기존 감각" 유지
    long encoderPos = localEncX4 / 4;
    long theta = encoderPos + calibration;   // 목표: 0
    long x = stepperPos;                     // 목표: 0

    // 미분(속도) + 필터
    double thetaDot = (theta - lastTheta) / dt;  // counts/s
    double xDot     = (x - lastX) / dt;          // steps/s

    thetaDotF = thetaDotF * (1.0 - DERIV_ALPHA) + thetaDot * DERIV_ALPHA;
    xDotF     = xDotF     * (1.0 - DERIV_ALPHA) + xDot     * DERIV_ALPHA;

    lastTheta = theta;
    lastX = x;

    // ---- PID 계산 ----
    // 에러(목표 0)
    double e_th = - (double)theta;
    double e_x  = - (double)x;

    // 각도 적분(윈드업 방지)
    thetaI += e_th * dt;
    thetaI = clampd(thetaI, -I_LIMIT, I_LIMIT);

    double u_angle = (Kp_th * e_th) + (Ki_th * thetaI) - (Kd_th * thetaDotF);
    double u_pos   = (Kp_x  * e_x)  - (Kd_x  * xDotF);

    double u = u_angle + u_pos; // 합산

    // 방향
    bool wantRight = (u > 0);
    bool d = wantRight;
    if (INVERT_DIR) d = !d;
    dirRight = d;

    // 목표 속도(steps/s)
    double targetRate = uToTargetRate(fabs(u));

    // 속도 램프(가속/감속)
    double a = (targetRate > currentRate) ? ACCEL_UP : ACCEL_DOWN;
    double delta = a * dt;

    if (targetRate > currentRate) currentRate = min(targetRate, currentRate + delta);
    else                          currentRate = max(targetRate, currentRate - delta);

    currentRate = clampd(currentRate, 0.0, MAX_STEP_RATE);

    // 모니터
    if (nowMs - lastPrintMs >= 200) {
      double angleDeg = (double)theta * 360.0 / (double)PPR;
      Serial.print("theta="); Serial.print(theta);
      Serial.print(" ("); Serial.print(angleDeg, 2); Serial.print("deg)");
      Serial.print("\t u="); Serial.print(u, 2);
      Serial.print("\t rate="); Serial.print(currentRate, 0); Serial.print(" st/s");
      Serial.print("\t x="); Serial.print(x);
      Serial.print("\t thI="); Serial.println(thetaI, 2);
      lastPrintMs = nowMs;
    }
  }

  // 스텝 실행
  runStepper(nowUs);
}
