from models.delay_model import calculate_total_delay
from models.reliability_model import calculate_total_reliability

class TaskProcessor:
    def process_queue(self, queue):
        while task := queue.get_next_task():
            delay = calculate_total_delay(task)
            reliability = calculate_total_reliability(task)
            if reliability < 0.9:  # Example threshold
                queue.add_task(task)  # Retry or move to backup
