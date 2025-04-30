from models.delay_model import calculate_transmission_time, calculate_processing_time, calculate_total_delay, calculate_service_rate
from config import SPEED_OF_LIGHT  # Import SPEED_OF_LIGHT

def calculate_deadline(task, fog_node, is_critical, arrival_time_in_head, waiting_time_in_head=0):
    """
    Calculate the deadline for a task based on its criticality and attributes.
    """
    # Calculate transmission time to the fog head
    transmission_time_head = calculate_transmission_time(task, fog_node)

    # Calculate propagation time from head to fog node
    propagation_time = fog_node.distance / SPEED_OF_LIGHT

    # Calculate queueing time at the fog node
    queueing_time = fog_node.queue_length / calculate_service_rate(task, fog_node)

    # Calculate processing time at the fog node
    processing_time_node = calculate_processing_time(task, fog_node)

    # Calculate processing time at the fog head
    processing_time_head = task.cycles / fog_node.fog_cpu_clock_speed  # Assuming similar processing at head

    if is_critical:
        # Deadline for critical tasks
        return (
            arrival_time_in_head
            + transmission_time_head
            + propagation_time
            + queueing_time
            + processing_time_node
            + processing_time_head
        )
    else:
        # Deadline for non-critical tasks
        return (
            arrival_time_in_head
            + transmission_time_head
            + propagation_time
            + queueing_time
            + processing_time_node
            + processing_time_head
            + waiting_time_in_head
        )
