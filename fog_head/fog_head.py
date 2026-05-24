from utils.task import Task
from fog_head.lstm_drl_agent import DRLAgent
from models.delay_model import calculate_total_delay
from models.reliability_model import calculate_total_reliability
from models.workload_model import calculate_workload
from models.priority_model import calculate_deadline
from utils.logger import log


class FogHead:
    def __init__(self, run_dir: str | None = None):
        self.drl_agent = DRLAgent(run_dir=run_dir)  # DRLAgent handles CUDA internally

    def receive_tasks(self, fog_nodes, tasks):
        for task in tasks:
            self.process_task(task, fog_nodes)

    def process_task(self, task, fog_nodes):
        # P2: Populate task.deadline before scheduling so downstream consumers
        # (simulator's deadline-miss metric, DRLAgent._is_task_complete) see
        # a real value. We use the **median-speed** node as the reference so
        # the deadline is not set artificially tight / loose by the fastest
        # or slowest hardware in the topology.
        if getattr(task, "deadline", None) is None and fog_nodes:
            ref_node = sorted(fog_nodes, key=lambda n: n.fog_cpu_clock_speed)[
                len(fog_nodes) // 2
            ]
            task.deadline = calculate_deadline(
                task,
                ref_node,
                task.critical,
                arrival_time_in_head=task.arrival_time,
                waiting_time_in_head=0,
            )

        # Calculate state space for the task
        state_space = self.calculate_state_space(task, fog_nodes)
        log(f"State space for Task ID {task.task_id}: {state_space}")  # Log state space

        # Use DRL agent to schedule the task
        assigned_node = self.drl_agent.schedule_task(state_space, fog_nodes, task)
        assigned_node.add_task(task)

        # Log task details
        self.log_task_details(task, assigned_node)

    def calculate_state_space(self, task, fog_nodes):
        state_space = []
        log(f"Calculating state space for Task ID: {task.task_id}")
        for node in fog_nodes:
            # Update task attributes dynamically based on the fog node
            task.fog_cpu_clock_speed = node.fog_cpu_clock_speed
            task.distance = node.distance
            task.queue_length = node.queue_length
            task.link_failure_rate = node.link_failure_rate  # Set mu dynamically
            task.node_failure_rate = node.node_failure_rate  # Set lambda_ dynamically

            # Calculate metrics for the state space
            total_delay = calculate_total_delay(
                task, node
            )  # Pass both task and fog_node
            reliability = calculate_total_reliability(
                task, node
            )  # Pass both task and fog_node
            workload = calculate_workload(task, node)  # Pass both task and fog_node
            state_space.append((total_delay, reliability, workload))

            # Log state space for debugging
            log(
                f"Task ID: {task.task_id} - Fog Node {node.node_id} -> Total Delay: {total_delay}, Reliability: {reliability}, Workload: {workload}"
            )
        return state_space

    def log_task_details(self, task, assigned_node):
        # Calculate all required metrics
        total_delay = calculate_total_delay(
            task, assigned_node
        )  # Pass assigned_node as fog_node
        reliability = calculate_total_reliability(
            task, assigned_node
        )  # Pass assigned_node as fog_node
        workload = calculate_workload(
            task, assigned_node
        )  # Pass assigned_node as fog_node
        arrival_time_in_head = (
            task.arrival_time
        )  # Use task's arrival time as arrival_time_in_head
        waiting_time_in_head = (
            0  # Default waiting time in the fog head (adjust if needed)
        )

        # Calculate the deadline
        deadline = calculate_deadline(
            task,
            assigned_node,
            task.critical,
            arrival_time_in_head,
            waiting_time_in_head,
        )

        # Log task details
        log(f"Task ID: {task.task_id}")
        log(f"Task Type: {'Critical' if task.critical else 'Non-Critical'}")
        log(f"Total Delay: {total_delay}")
        log(f"Reliability: {reliability}")
        log(f"Workload: {workload}")
        log(f"Deadline: {deadline}")
        log(f"Scheduled to Fog Node: {assigned_node.node_id}")
        log("-" * 50)
