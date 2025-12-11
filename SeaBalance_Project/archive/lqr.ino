#include <Arduino.h>
#include <avr/interrupt.h>

// ================================================================
// 🛠️ 사용자가 만지는 곳
// ================================================================
bool INVERT_DIR = false;
bool SWAP_ENC_AB = false;
long calibration = 0;

// 💡 마이크로스텝 분주 설정 (점퍼 설정과 맞춰야 함)
// - 점퍼 3개(1,1,1) = 보통 1/16  -> MICROSTEP_DIV=16
// - 1/8로 바꾸면 MICROSTEP_DIV=8
// - 1/4로 바꾸면 MICROSTEP_DIV=4
// - 1/2면 2, 풀스텝이면 1
const int MICROSTEP_DIV = 16;

// 사실상 “속도 한계”를 결정하는 값들
double MAX_STEP_RATE   = 20000.0;   // steps/s (더 빠르게: 25000~30000까지 시도 가능)
double ACCEL_UP        = 120000.0;  // 가속 (빠르게 속도 올라감)
double ACCEL_DOWN      = 250000.0;  // 감속(브레이크) (빨리 멈춤)

// 출력->속도 변환에 쓰는 값 (작을수록 더 쉽게 고속 나옴)
double OUT_DEADBAND = 40.0;
double OUT_SCALE    = 120.0;

// 제어 게인(“빠르게 잡고, 빨리 멈춤” 스타트)
double k1 = 90.0;   // theta
double k2 = 45.0;   // theta_dot (브레이크)
double k3 = 0.6;    // x
double k4 = 4.0;    // x_dot (브레이크)

// ================================================================
// 핀맵 (UNO + A4988/CNC shield 흔한 설정)
// ================================================================
#define ENCODER_A_PIN 9
#define ENCODER_B_PIN 10
#define STEP_PIN 2
#define DIR_PIN  5
#define EN_PIN   8

// 엔코더: E40S6-360 (각도 표시용)
static const long PPR = 360;

// ================================================================
// ✅ 엔코더: PCINT + x4 디코딩(노이즈 전이 무시)
// ================================================================
volatile long encX4 = 0;
volatile uint8_t lastState = 0;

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

  PCICR |= (1 << PCIE0);
  PCMSK0 |= (1 << PCINT1) | (1 << PCINT2); // D9, D10
}

// ================================================================
// 시스템 상태
// ================================================================
// "1/16 기준 단위"로 위치를 유지하기 위해, 마이크로스텝이 바뀌면 1펄스당 증가량을 조정
// 예: 1/16이면 1, 1/8이면 2, 1/4면 4 ...
static const int STEP_UNIT = 16 / MICROSTEP_DIV;

long stepperPos = 0;            // (1/16 기준 단위로 누적)
double currentStepRate = 0.0;   // steps/s
bool currentDirRight = true;

unsigned long lastStepUs = 0;
unsigned long lastPrintMs = 0;

unsigned long lastControlUs = 0;
long lastTheta = 0;
long lastX = 0;

double thetaDotFilt = 0.0;
double xDotFilt = 0.0;

static inline double clampd(double v, double lo, double hi) {
  if (v < lo) return lo;
  if (v > hi) return hi;
  return v;
}

double outputToTargetRate(double outAbs) {
  if (outAbs <= OUT_DEADBAND) return 0.0;
  double z = outAbs - OUT_DEADBAND;

  // 완만한 포화: z/(z+OUT_SCALE) -> 0~1
  double ratio = z / (z + OUT_SCALE);
  return MAX_STEP_RATE * ratio;
}

void runStepper(unsigned long nowUs) {
  if (currentStepRate < 1.0) return;

  digitalWrite(DIR_PIN, currentDirRight ? HIGH : LOW);

  unsigned long periodUs = (unsigned long)(1000000.0 / currentStepRate);

  // 너무 작으면(너무 빠르면) 아두이노가 감당 못 해서 오히려 느려짐/불안정해질 수 있음
  if (periodUs < 25) periodUs = 25; // 25us => 40k steps/s 상한 느낌

  if ((unsigned long)(nowUs - lastStepUs) >= periodUs) {
    digitalWrite(STEP_PIN, HIGH);
    delayMicroseconds(2); // A4988 min pulse width 충분
    digitalWrite(STEP_PIN, LOW);
    lastStepUs = nowUs;

    if (currentDirRight) stepperPos += STEP_UNIT;
    else stepperPos -= STEP_UNIT;
  }
}

void setup() {
  Serial.begin(115200);

  pinMode(STEP_PIN, OUTPUT);
  pinMode(DIR_PIN, OUTPUT);
  pinMode(EN_PIN, OUTPUT);
  digitalWrite(EN_PIN, LOW);

  setupEncoderPCINT();

  Serial.println("=== FAST control (rate-based) ===");
  Serial.print("MICROSTEP_DIV = "); Serial.println(MICROSTEP_DIV);
  Serial.print("STEP_UNIT (in 1/16 units) = "); Serial.println(STEP_UNIT);
}

void loop() {
  unsigned long nowUs = micros();
  unsigned long nowMs = millis();

  // 제어 루프 (1kHz)
  const unsigned long CONTROL_PERIOD_US = 1000;
  if (lastControlUs == 0) lastControlUs = nowUs;

  if ((unsigned long)(nowUs - lastControlUs) >= CONTROL_PERIOD_US) {
    double dt = (nowUs - lastControlUs) * 1e-6;
    lastControlUs = nowUs;

    long localEncX4;
    noInterrupts();
    localEncX4 = encX4;
    interrupts();

    long encoderPos = localEncX4 / 4;
    long theta = encoderPos + calibration;
    long x = stepperPos;

    double thetaDot = (double)(theta - lastTheta);
    double xDot     = (double)(x - lastX);

    const double alpha = 0.35; // 필터(너무 튀면 낮추고, 반응 느리면 올리기)
    thetaDotFilt = thetaDotFilt * (1.0 - alpha) + thetaDot * alpha;
    xDotFilt     = xDotFilt     * (1.0 - alpha) + xDot     * alpha;

    lastTheta = theta;
    lastX = x;

    // u = -(k1*theta + k2*thetaDot + k3*x + k4*xDot)
    double u = - (k1 * (double)theta
                + k2 * thetaDotFilt
                + k3 * (double)x
                + k4 * xDotFilt);

    bool wantRight = (u > 0);
    bool dirSignal = wantRight;
    if (INVERT_DIR) dirSignal = !dirSignal;
    currentDirRight = dirSignal;

    double targetRate = outputToTargetRate(fabs(u));

    // 가속/감속 램프
    double a = (targetRate > currentStepRate) ? ACCEL_UP : ACCEL_DOWN;
    double delta = a * dt;

    if (targetRate > currentStepRate)
      currentStepRate = min(targetRate, currentStepRate + delta);
    else
      currentStepRate = max(targetRate, currentStepRate - delta);

    currentStepRate = clampd(currentStepRate, 0.0, MAX_STEP_RATE);

    if (nowMs - lastPrintMs >= 200) {
      double angleDeg = (double)theta * 360.0 / (double)PPR;
      Serial.print("theta="); Serial.print(theta);
      Serial.print(" ("); Serial.print(angleDeg, 2); Serial.print("deg)");
      Serial.print("\t u="); Serial.print(u, 1);
      Serial.print("\t rate="); Serial.print(currentStepRate, 0);
      Serial.print(" steps/s");
      Serial.print("\t x="); Serial.println(x);
      lastPrintMs = nowMs;
    }
  }

  runStepper(nowUs);
}
