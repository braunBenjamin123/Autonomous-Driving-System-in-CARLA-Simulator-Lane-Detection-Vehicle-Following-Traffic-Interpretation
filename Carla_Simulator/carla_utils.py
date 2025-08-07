#!/usr/bin/env python

"""
Utility functions for CARLA Autonomous Vehicle Following System
Common helper functions used across multiple modules
"""

import carla
import math
import glob
import os
import logging

def cleanup_files(pattern):
    """
    Clean up files matching the given pattern.
    
    Args:
        pattern (str): File pattern to match (e.g., 'RGB_Cam/*')
    """
    try:
        files = glob.glob(pattern)
        for file_path in files:
            os.remove(file_path)
        if files:
            logging.info(f"Cleaned up {len(files)} files matching pattern: {pattern}")
    except Exception as e:
        logging.warning(f"Failed to cleanup files: {e}")

def get_distance_2d(location1, location2):
    """
    Calculate 2D distance between two locations (ignoring Z coordinate).
    
    Args:
        location1 (carla.Location): First location
        location2 (carla.Location): Second location
        
    Returns:
        float: Distance in meters
    """
    dx = location1.x - location2.x
    dy = location1.y - location2.y
    return math.sqrt(dx * dx + dy * dy)

def get_speed_kmh(velocity):
    """
    Convert CARLA velocity vector to speed in km/h.
    
    Args:
        velocity (carla.Vector3D): Velocity vector
        
    Returns:
        float: Speed in km/h
    """
    return 3.6 * math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)

def get_angle_between_vectors(vector1, vector2):
    """
    Calculate angle between two 2D vectors.
    
    Args:
        vector1 (carla.Vector3D): First vector
        vector2 (carla.Vector3D): Second vector
        
    Returns:
        float: Angle in degrees (-180 to 180)
    """
    try:
        # Calculate dot product and magnitudes
        dot_product = vector1.x * vector2.x + vector1.y * vector2.y
        mag1 = math.sqrt(vector1.x**2 + vector1.y**2)
        mag2 = math.sqrt(vector2.x**2 + vector2.y**2)
        
        if mag1 == 0 or mag2 == 0:
            return 0.0
            
        # Calculate angle
        angle = math.acos(max(-1.0, min(1.0, dot_product / (mag1 * mag2))))
        
        # Determine sign using cross product
        cross_product = vector1.x * vector2.y - vector1.y * vector2.x
        if cross_product < 0:
            angle = -angle
            
        return math.degrees(angle)
        
    except Exception as e:
        logging.warning(f"Error calculating angle between vectors: {e}")
        return 0.0

def is_location_close(location1, location2, tolerance=2.0):
    """
    Check if two locations are close to each other.
    
    Args:
        location1 (carla.Location): First location
        location2 (carla.Location): Second location
        tolerance (float): Distance tolerance in meters
        
    Returns:
        bool: True if locations are within tolerance
    """
    return get_distance_2d(location1, location2) < tolerance

def clamp(value, min_value, max_value):
    """
    Clamp a value between minimum and maximum bounds.
    
    Args:
        value (float): Value to clamp
        min_value (float): Minimum bound
        max_value (float): Maximum bound
        
    Returns:
        float: Clamped value
    """
    return max(min_value, min(max_value, value))

def smooth_control_value(current_value, target_value, smoothing_factor=0.1):
    """
    Apply smooth transition between current and target control values.
    
    Args:
        current_value (float): Current control value
        target_value (float): Target control value
        smoothing_factor (float): Smoothing factor (0.0 to 1.0)
        
    Returns:
        float: Smoothed control value
    """
    return current_value + smoothing_factor * (target_value - current_value)

def log_vehicle_state(vehicle, label="Vehicle"):
    """
    Log the current state of a vehicle for debugging.
    
    Args:
        vehicle (carla.Vehicle): Vehicle to log
        label (str): Label for the log message
    """
    try:
        transform = vehicle.get_transform()
        velocity = vehicle.get_velocity()
        speed = get_speed_kmh(velocity)
        
        logging.debug(
            f"{label} - Position: ({transform.location.x:.1f}, {transform.location.y:.1f}), "
            f"Rotation: {transform.rotation.yaw:.1f}°, Speed: {speed:.1f} km/h"
        )
    except Exception as e:
        logging.warning(f"Failed to log vehicle state: {e}")

def get_forward_vector_2d(rotation):
    """
    Get 2D forward vector from rotation.
    
    Args:
        rotation (carla.Rotation): Rotation object
        
    Returns:
        carla.Vector3D: 2D forward vector
    """
    yaw_rad = math.radians(rotation.yaw)
    return carla.Vector3D(
        x=math.cos(yaw_rad),
        y=math.sin(yaw_rad),
        z=0.0
    )

def calculate_steering_angle(vehicle, target_location):
    """
    Calculate steering angle needed to reach target location.
    
    Args:
        vehicle (carla.Vehicle): Vehicle actor
        target_location (carla.Location): Target location
        
    Returns:
        float: Steering angle in degrees (-180 to 180)
    """
    try:
        vehicle_transform = vehicle.get_transform()
        vehicle_location = vehicle_transform.location
        
        # Get vehicle forward vector
        vehicle_forward = vehicle_transform.get_forward_vector()
        
        # Calculate vector to target
        target_vector = carla.Vector3D(
            x=target_location.x - vehicle_location.x,
            y=target_location.y - vehicle_location.y,
            z=0.0
        )
        
        # Calculate angle between vectors
        return get_angle_between_vectors(vehicle_forward, target_vector)
        
    except Exception as e:
        logging.warning(f"Error calculating steering angle: {e}")
        return 0.0

def create_safe_spawn_point(world, preferred_location, min_distance=5.0):
    """
    Create a safe spawn point that doesn't collide with existing actors.
    
    Args:
        world (carla.World): CARLA world instance
        preferred_location (carla.Location): Preferred spawn location
        min_distance (float): Minimum distance from other actors
        
    Returns:
        carla.Transform: Safe spawn transform or None if not found
    """
    try:
        # Get all vehicle actors
        vehicles = world.get_actors().filter('vehicle.*')
        
        # Check if preferred location is safe
        is_safe = True
        for vehicle in vehicles:
            if get_distance_2d(vehicle.get_location(), preferred_location) < min_distance:
                is_safe = False
                break
                
        if is_safe:
            return carla.Transform(preferred_location)
            
        # Try nearby locations if preferred isn't safe
        spawn_points = world.get_map().get_spawn_points()
        for spawn_point in spawn_points:
            is_safe = True
            for vehicle in vehicles:
                if get_distance_2d(vehicle.get_location(), spawn_point.location) < min_distance:
                    is_safe = False
                    break
                    
            if is_safe:
                return spawn_point
                
        return None
        
    except Exception as e:
        logging.warning(f"Error creating safe spawn point: {e}")
        return None

def format_time(seconds):
    """
    Format time in seconds to a readable string.
    
    Args:
        seconds (float): Time in seconds
        
    Returns:
        str: Formatted time string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}h"

def validate_carla_object(obj, expected_type):
    """
    Validate that an object is of the expected CARLA type.
    
    Args:
        obj: Object to validate
        expected_type: Expected CARLA type
        
    Returns:
        bool: True if object is valid and of expected type
    """
    try:
        return obj is not None and isinstance(obj, expected_type)
    except:
        return False

class PerformanceMonitor:
    """
    Simple performance monitoring utility for debugging.
    """
    
    def __init__(self):
        self.metrics = {}
        
    def start_timer(self, name):
        """Start timing an operation"""
        import time
        self.metrics[name] = {'start': time.time()}
        
    def end_timer(self, name):
        """End timing an operation and log the result"""
        import time
        if name in self.metrics and 'start' in self.metrics[name]:
            elapsed = time.time() - self.metrics[name]['start']
            self.metrics[name]['elapsed'] = elapsed
            logging.debug(f"Performance - {name}: {elapsed:.3f}s")
            
    def get_elapsed(self, name):
        """Get elapsed time for an operation"""
        if name in self.metrics and 'elapsed' in self.metrics[name]:
            return self.metrics[name]['elapsed']
        return None