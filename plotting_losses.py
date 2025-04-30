import pandas as pd
import matplotlib.pyplot as plt

# Read the CSV file
data = pd.read_csv('losses.csv')

# Extract columns
task_id = data['Task_ID']
loss = data['Loss']

# Plotting
plt.figure(figsize=(8, 5))
plt.plot(task_id, loss, marker='o', linestyle='-', color='b')
plt.title('Task ID vs Loss')
plt.xlabel('Task ID')
plt.ylabel('Loss')
plt.grid(True)
plt.savefig('loss_plot119.png')  # Saves the plot as a PNG file

plt.show()
