import math
from config import *

def calculate_total_reliability(task, fog_node):
    """
    Calculate the total reliability of a fog node for a given task, including link, node, and network reliability.
    """
    # Calculate reliability of the link
    reliability_link = math.exp(-fog_node.link_failure_rate * (task.size / fog_node.bandwidth))

    # Calculate reliability of the fog node
    reliability_node = math.exp(-fog_node.node_failure_rate * (task.cycles / fog_node.fog_cpu_clock_speed))

    # Calculate propagation time
    propagation_time = fog_node.distance / SPEED_OF_LIGHT

    # Calculate network reliability
    THETA = 0.01  # Example value for theta, adjust as needed
    reliability_network = math.exp(-THETA * propagation_time)

    # Combine all reliability components
    return reliability_link * reliability_node * reliability_network
