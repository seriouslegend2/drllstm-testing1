from fog_head.fog_head import FogHead
from fog_node.fog_node import FogNode
from utils.task import Task
from utils.logger import log  # Import the log function
import random

def main():
    # Initialize fog head
    fog_head = FogHead()

    # Hardcoded 10 fog nodes with unique attributes
    fog_nodes = [
        FogNode(node_id=0, fog_cpu_clock_speed=2.5e9, distance=150, queue_length=5, link_failure_rate=0.01, node_failure_rate=0.005, bandwidth=1e9),
        FogNode(node_id=1, fog_cpu_clock_speed=2.8e9, distance=150, queue_length=3, link_failure_rate=0.02, node_failure_rate=0.006, bandwidth=1e9),
        FogNode(node_id=2, fog_cpu_clock_speed=2.2e9, distance=200, queue_length=7, link_failure_rate=0.015, node_failure_rate=0.007, bandwidth=1e9),
        FogNode(node_id=3, fog_cpu_clock_speed=3.0e9, distance=250, queue_length=2, link_failure_rate=0.01, node_failure_rate=0.004, bandwidth=1e9),
        FogNode(node_id=4, fog_cpu_clock_speed=1.8e9, distance=300, queue_length=6, link_failure_rate=0.02, node_failure_rate=0.008, bandwidth=1e9),
        FogNode(node_id=5, fog_cpu_clock_speed=2.6e9, distance=350, queue_length=4, link_failure_rate=0.012, node_failure_rate=0.005, bandwidth=1e9),
        FogNode(node_id=6, fog_cpu_clock_speed=2.4e9, distance=400, queue_length=8, link_failure_rate=0.018, node_failure_rate=0.009, bandwidth=1e9),
        FogNode(node_id=7, fog_cpu_clock_speed=2.7e9, distance=450, queue_length=1, link_failure_rate=0.01, node_failure_rate=0.006, bandwidth=1e9),
        FogNode(node_id=8, fog_cpu_clock_speed=2.3e9, distance=500, queue_length=9, link_failure_rate=0.02, node_failure_rate=0.007, bandwidth=1e9),
        FogNode(node_id=9, fog_cpu_clock_speed=2.9e9, distance=550, queue_length=0, link_failure_rate=0.015, node_failure_rate=0.005, bandwidth=1e9),
    ]

    # Generate 10 random tasks with random attributes
    tasks = [
        Task(
            task_id=i,
            critical=random.choice([True, False]),
            size=random.uniform(1e5, 1e7),  # Random size between 100 KB and 10 MB
            cycles=random.uniform(1e8, 1e10),  # Random cycles between 100 million and 10 billion
            arrival_time=random.uniform(0, 10),  # Random arrival time between 0 and 100 ms
        )
        for i in range(10,5000)
    ]

    # Simulate task processing
    for task in tasks:
        log(f"Processing Task ID: {task.task_id}")  # Log task processing
        fog_head.process_task(task, fog_nodes)

if __name__ == "__main__":
    main()
