import math
from config import UNIT_ENERGY, BANDWIDTH, TRANSMISSION_POWER, CHANNEL_GAIN, NOISE
from models.delay_model import calculate_processing_time, calculate_transmission_time

def calculate_workload(task, fog_node):
    """
    Calculate the workload for a fog node based on processing time, transmission time, and energy consumption.
    """
    # Constants for energy consumption (example values, adjust as needed)
    UNIT_ENERGY_PROCESSING = 0.5  # Energy per unit processing time
    UNIT_ENERGY_TRANSMISSION = 0.2  # Energy per unit transmission time

    # Calculate processing time and transmission time
    processing_time = calculate_processing_time(task, fog_node)
    transmission_time = calculate_transmission_time(task, fog_node)
    print(f"Processing Time: {processing_time}, Transmission Time: {transmission_time}")

    # Calculate workload as energy consumption
    workload = (processing_time * UNIT_ENERGY_PROCESSING) + (transmission_time * UNIT_ENERGY_TRANSMISSION)
    return workload

def calculate_average_energy(tasks, fog_node):
    """
    Calculate the average energy consumption for tasks assigned to a specific fog node.
    """
    if not tasks:
        return 0  # Avoid division by zero if no tasks are assigned
    total_energy = sum(calculate_workload(task, fog_node) for task in tasks)
    return total_energy / len(tasks)

def calculate_ewl(tasks_by_node):
    """
    Calculate the Energy Workload Level (EWL) for all fog nodes.
    tasks_by_node: A dictionary where keys are fog nodes and values are lists of tasks assigned to each fog node.
    """
    ewl = 0
    for fog_node, tasks in tasks_by_node.items():
        avg_energy = calculate_average_energy(tasks, fog_node)
        ewl += sum(abs(calculate_workload(task, fog_node) - avg_energy) for task in tasks)
    return ewl
