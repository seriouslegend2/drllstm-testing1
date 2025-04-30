class Queue:
    def __init__(self):
        self.tasks = []

    def add_task(self, task):
        self.tasks.append(task)

    def get_next_task(self):
        return self.tasks.pop(0) if self.tasks else None

class CriticalQueue(Queue):
    pass  # FCFS

class NonCriticalQueue(Queue):
    def get_next_task(self):
        self.tasks.sort(key=lambda t: t.deadline)  # Shortest deadline first
        return super().get_next_task()

class BackupQueue(Queue):
    pass  # FCFS
