import matplotlib.pyplot as plt
import pandas as pd
import os
from datetime import datetime

# Helper function to load CSV safely
def load_csv(file_path, required_columns):
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return None
    data = pd.read_csv(file_path)
    for column in required_columns:
        if column not in data.columns:
            print(f"Error: Missing required column '{column}' in {file_path}.")
            return None
    if data.empty:
        print(f"Error: {file_path} is empty.")
        return None
    return data

# Helper function to save plot with timestamp
def save_plot(fig, plot_name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = "images"
    os.makedirs(folder, exist_ok=True)
    file_path = os.path.join(folder, f"{plot_name}_{timestamp}.png")
    fig.savefig(file_path)
    print(f"Plot saved as: {file_path}")

# Load data
rewards_data = load_csv("rewards.csv", ["Step", "Reward"])
task_allocation_data = load_csv("task_allocation.csv", [])  # Assuming no specific columns required
q_values_data = load_csv("q_values.csv", [])  # Assuming no specific columns required

# Check if all data is loaded
if rewards_data is None or task_allocation_data is None or q_values_data is None:
    print("One or more required files are missing, empty, or invalid. Exiting.")
    exit()

# Plot 1: Reward over time with enhancements
if not rewards_data.empty:
    fig1 = plt.figure(figsize=(10, 6))
    
    # Plot raw rewards
    plt.plot(rewards_data["Step"], rewards_data["Reward"], label="Reward", color="blue", alpha=0.6)
    
    # Calculate and plot moving average
    window_size = 50  # Adjust window size as needed
    rewards_data["Moving_Avg"] = rewards_data["Reward"].rolling(window=window_size).mean()
    #plt.plot(rewards_data["Step"], rewards_data["Moving_Avg"], label=f"{window_size}-Step Moving Average", color="red", linewidth=2)
    
    # Highlight maximum reward
    max_reward = rewards_data["Reward"].max()
    max_step = rewards_data.loc[rewards_data["Reward"].idxmax(), "Step"]
    plt.scatter(max_step, max_reward, color="green", label=f"Max Reward: {max_reward:.2f} at Step {max_step}", zorder=5)
    plt.annotate(f"Max Reward\n{max_reward:.2f}", (max_step, max_reward), textcoords="offset points", xytext=(-50, 10), arrowprops=dict(arrowstyle="->", color="green"))

    # Add labels, title, and legend
    plt.xlabel("Step", fontsize=12)
    plt.ylabel("Reward", fontsize=12)
    plt.title("Reward Over Time with Moving Average", fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    
    # Display and save the plot
    plt.show()
    save_plot(fig1, "Reward_Over_Time_Enhanced")
else:
    print("No data available for 'Reward Over Time' plot.")

# Plot 2: Task allocation histogram
if not task_allocation_data.empty:
    fig2 = plt.figure(figsize=(6, 4))
    task_allocation_data.sum().plot(kind="bar", color="orange")
    plt.xlabel("Fog Nodes")
    plt.ylabel("Number of Tasks Allocated")
    plt.title("Task Allocation Histogram")
    plt.grid(axis="y")
    plt.show()  # Display the plot
    save_plot(fig2, "Task_Allocation_Histogram")
else:
    print("No data available for 'Task Allocation Histogram' plot.")

# Plot 3: Q-value distribution
if not q_values_data.empty:
    fig3 = plt.figure(figsize=(6, 4))
    q_values_data.boxplot()
    plt.xlabel("Fog Nodes")
    plt.ylabel("Q-Values")
    plt.title("Q-Value Distribution")
    plt.grid(True)
    plt.show()  # Display the plot
    save_plot(fig3, "Q_Value_Distribution")
else:
    print("No data available for 'Q-Value Distribution' plot.")

# Plot 4: Reward after step 100
if not rewards_data.empty:
    rewards_after_100 = rewards_data[rewards_data["Step"] > 100]
    if not rewards_after_100.empty:
        fig4 = plt.figure(figsize=(10, 6))
        plt.plot(rewards_after_100["Step"], rewards_after_100["Reward"], label="Reward (Step > 100)", color="purple", alpha=0.8)
        plt.xlabel("Step", fontsize=12)
        plt.ylabel("Reward", fontsize=12)
        plt.title("Reward Over Time (After Step 100)", fontsize=14)
        plt.legend(fontsize=10)
        plt.grid(True, linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.show()  # Display the plot
        save_plot(fig4, "Reward_After_Step_100")
    else:
        print("No data available for steps greater than 100.")
else:
    print("No data available for 'Reward After Step 100' plot.")
