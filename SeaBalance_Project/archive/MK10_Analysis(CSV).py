import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 저장된 CSV 파일 이름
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
        print("Please run the VPython simulator and press 'L' to generate the data file first.")
        return
    except pd.errors.EmptyDataError:
        print("Error: The CSV file is empty. Please ensure the simulator logged data correctly.")
        return

    time_s = df['Time (s)']
    u_x_force = df['Trolley Force u_x (N)']
    th_x_angle = df['Swing Angle th_x (rad)']
    th_x_degrees = np.degrees(th_x_angle) # 라디안을 각도로 변환

    print(f"\n--- Data Analysis from {file_name} ---")
    print(f"Total data points: {len(df)}")
    
    plt.figure(figsize=(12, 8))

    # =======================================================
    # Subplot 1: Trolley Control Force (u_x)
    # =======================================================
    plt.subplot(2, 1, 1)
    plt.plot(time_s, u_x_force, label='Trolley Control Force $u_x$', color='blue')
    plt.title('Trolley Control Force $u_x$ Over Time (User Scenario)')
    plt.xlabel('Time (s)')
    plt.ylabel('Force (N)')
    plt.grid(True)
    plt.legend()

    # =======================================================
    # Subplot 2: Swing Angle (th_x)
    # =======================================================
    plt.subplot(2, 1, 2)
    plt.plot(time_s, th_x_degrees, label='Swing Angle $\\theta_x$', color='red')
    plt.title('Horizontal Swing Angle $\\theta_x$ Over Time')
    plt.xlabel('Time (s)')
    plt.ylabel('Angle (Degrees)')
    plt.grid(True)
    plt.legend()
    
    plt.tight_layout() # 그래프 간격 조정
    plt.show()

if __name__ == '__main__':
    plot_analysis_from_csv(LOG_FILE_NAME)

