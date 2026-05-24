import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress
import os

def main():
    csv_file = "qdkca_sim_p1_0.645_p2_0.874_L_128_chi_32.csv"
    
    if not os.path.exists(csv_file):
        print(f"Error: Could not find {csv_file}. Please ensure it is in the same directory.")
        return

    df = pd.read_csv(csv_file)
    plt.figure(figsize=(10, 6))
    plt.plot(df['Time'], df['S2_Entanglement'], label='S2_Entanglement', color='blue')
    plt.plot(df['Time'], df['C2_Coherence'], label='C2_Coherence', color='red')
    plt.xlabel('Time')
    plt.ylabel('Value')
    plt.title('Entanglement and Coherence over Time (Linear Scale)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    
    linear_plot_file = 'linear_plot.png'
    plt.savefig(linear_plot_file)
    plt.close()
    print(f"Saved linear plot as '{linear_plot_file}'")
    plt.figure(figsize=(10, 6))
    valid_df = df[(df['S2_Entanglement'] > 0) & (df['C2_Coherence'] > 0)]
    
    plt.loglog(valid_df['Time'], valid_df['S2_Entanglement'], label='S2_Entanglement', color='blue')
    plt.loglog(valid_df['Time'], valid_df['C2_Coherence'], label='C2_Coherence', color='red')
    plt.xlabel('Time (log scale)')
    plt.ylabel('Value (log scale)')
    plt.title('Entanglement and Coherence over Time (Log-Log Scale)')
    plt.legend()
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.tight_layout()
    
    loglog_plot_file = 'loglog_plot.png'
    plt.savefig(loglog_plot_file)
    plt.close()
    print(f"Saved log-log plot as '{loglog_plot_file}'")

    fit_df = valid_df[valid_df['Time'] >= 100]

    log_t = np.log10(fit_df['Time'])
    log_s2 = np.log10(fit_df['S2_Entanglement'])
    log_c2 = np.log10(fit_df['C2_Coherence'])

    slope_s2, intercept_s2, r_value_s2, p_value_s2, std_err_s2 = linregress(log_t, log_s2)
    q_ent = -slope_s2

    slope_c2, intercept_c2, r_value_c2, p_value_c2, std_err_c2 = linregress(log_t, log_c2)
    q_coh = -slope_c2

    print("\n--- Critical Exponents Extracted ---")
    print(f"Time window used for fit: t = {fit_df['Time'].min()} to {fit_df['Time'].max()}")
    print(f"S2_Entanglement Exponent (q_ent): {q_ent:.5f}  (Fit R^2 = {r_value_s2**2:.4f})")
    print(f"C2_Coherence Exponent (q_coh): {q_coh:.5f}  (Fit R^2 = {r_value_c2**2:.4f})")

if __name__ == "__main__":
    main()