import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 시뮬레이터가 저장한 CSV 파일 이름
LOG_FILE_NAME = "crane_data_log.csv"

def plot_analysis_from_csv(file_name):
    """
    CSV 파일에서 데이터를 읽어 Trolley Force(u_x)와 Swing Angle(th_x) 그래프를 출력합니다.
    """
    try:
        # 1. 데이터 로드 (pandas 사용)
        df = pd.read_csv(file_name)
    except FileNotFoundError:
        print(f"Error: Log file '{file_name}' not found.")
        print("Please run the VPython simulator ('crane_simulator.py') and press 'L' to generate the data file first.")
        return
    except pd.errors.EmptyDataError:
        print("Error: The CSV file is empty. Please ensure the simulator logged data correctly by pressing 'L'.")
        return

    time_s = df['Time (s)']
    u_x_force = df['Trolley Force u_x (N)']
    th_x_angle = df['Swing Angle th_x (rad)']
    
    # 2. 데이터 변환 및 준비
    th_x_degrees = np.degrees(th_x_angle) # 라디안을 각도로 변환
    u_x_kN = u_x_force / 1000 # 뉴턴을 킬로뉴턴(kN)으로 변환

    print(f"\n--- Data Analysis from {file_name} ---")
    print(f"Total data points: {len(df)}")
    
    plt.figure(figsize=(12, 8))

    # =======================================================
    # Subplot 1: Trolley Control Force (u_x)
    # =======================================================
    plt.subplot(2, 1, 1)
    # LQR 제어력의 현실적 제한(300kN)을 시각적으로 표시 (점선)
    plt.axhline(300, color='gray', linestyle='--', linewidth=1, label='Max Force Limit (300 kN)')
    plt.axhline(-300, color='gray', linestyle='--', linewidth=1)
    
    plt.plot(time_s, u_x_kN, label='Trolley Control Force $u_x$', color='blue', linewidth=2)
    plt.title('Trolley Control Force $u_x$ Over Time (User Scenario)', fontsize=14, fontweight='bold')
    plt.xlabel('Time (s)', fontsize=12)
    plt.ylabel('Force (kN)', fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10)

    # =======================================================
    # Subplot 2: Swing Angle (th_x)
    # =======================================================
    plt.subplot(2, 1, 2)
    plt.plot(time_s, th_x_degrees, label='Swing Angle $\\theta_x$', color='red', linewidth=2)
    plt.title('Horizontal Swing Angle $\\theta_x$ Over Time', fontsize=14, fontweight='bold')
    plt.xlabel('Time (s)', fontsize=12)
    plt.ylabel('Angle (Degrees)', fontsize=12)
    
    # 목표값(0도) 표시
    plt.axhline(0, color='black', linestyle='-', linewidth=0.5) 
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=10)
    
    plt.tight_layout() # 그래프 간격 조정
    plt.show()

if __name__ == '__main__':
    plot_analysis_from_csv(LOG_FILE_NAME)

