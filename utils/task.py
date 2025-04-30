import random

class Task:
    def __init__(self, task_id, critical, size, cycles, arrival_time):
        self.task_id = task_id
        self.critical = critical
        self.size = size  # Task size in bits
        self.cycles = cycles  # Number of cycles required to process the task
        self.arrival_time = arrival_time  # Arrival time of the task
        self.fog_cpu_clock_speed = 0  # To be set dynamically
        self.distance = 0  # To be set dynamically
        self.queue_length = 0  # To be set dynamically
        self.transmission_time = 0  # To be calculated
        self.propagation_time = 0  # To be calculated
        self.queueing_time = 0  # To be calculated
        self.processing_time = 0  # To be calculated
        self.waiting_time = 0  # To be calculated
        self.mu = 0.01  # Failure rate for reliability calculations
        self.lambda_ = 0.01  # Failure rate for fog node reliability
        self.bitrate = 1e6  # Example: 1 Mbps, to be calculated dynamically
        self.processing_time_at_fog_node = 0  # To be calculated dynamically
        self.processing_time_at_fog_head = 0  # To be calculated dynamically
