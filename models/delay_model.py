import math
from config import *

def calculate_total_delay(task, fog_node):
    # Calculate bitrate
    bitrate = fog_node.bandwidth * math.log2(1 + (TRANSMISSION_POWER * CHANNEL_GAIN) / NOISE)

    # Calculate transmission delay
    transmission_delay = task.size / bitrate

    # Calculate processing time
    processing_time = task.cycles / fog_node.fog_cpu_clock_speed

    # Calculate queueing time
    queueing_time = fog_node.queue_length / calculate_service_rate(task, fog_node)

    # Calculate propagation time
    propagation_time = fog_node.distance / SPEED_OF_LIGHT

    # Combine all delay components
    return transmission_delay + processing_time + queueing_time + propagation_time

def calculate_service_rate(task, fog_node):
    # Calculate service rate based on fog node's CPU and task cycles
    return (fog_node.fog_cpu_clock_speed * IPC * NUM_CORES) / (task.cycles + OVERHEAD)

def calculate_processing_time(task, fog_node):
    """
    Calculate the processing time for a task on a fog node.
    """
    return task.cycles / fog_node.fog_cpu_clock_speed

def calculate_transmission_time(task, fog_node):
    """
    Calculate the transmission time for a task on a fog node.
    """
    # Calculate bitrate
    bitrate = fog_node.bandwidth * math.log2(1 + (TRANSMISSION_POWER * CHANNEL_GAIN) / NOISE)
    # Calculate transmission delay
    return task.size / bitrate
