from fog_node.queues import CriticalQueue, NonCriticalQueue, BackupQueue
from fog_node.task_processor import TaskProcessor


class FogNode:
    def __init__(
        self,
        node_id,
        fog_cpu_clock_speed,
        distance,
        queue_length,
        link_failure_rate,
        node_failure_rate,
        bandwidth,
    ):
        self.node_id = node_id
        self.fog_cpu_clock_speed = fog_cpu_clock_speed
        self.distance = distance
        self.queue_length = queue_length
        self.link_failure_rate = link_failure_rate  # Failure rate of the link (mu)
        self.node_failure_rate = (
            node_failure_rate  # Failure rate of the fog node (lambda_)
        )
        self.bandwidth = bandwidth  # Bandwidth of the fog node (in bits per second)
        self.critical_queue = CriticalQueue()
        self.non_critical_queue = NonCriticalQueue()
        self.backup_queue = BackupQueue()
        self.processor = TaskProcessor()

    def add_task(self, task):
        if task.critical:
            self.critical_queue.add_task(task)
        else:
            self.non_critical_queue.add_task(task)

    def process_tasks(self):
        self.processor.process_queue(self.critical_queue, self)
        self.processor.process_queue(self.non_critical_queue, self)
        self.processor.process_queue(self.backup_queue, self)
