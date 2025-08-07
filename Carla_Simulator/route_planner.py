#!/usr/bin/env python

"""
Route Planner for CARLA Autonomous Vehicle Following System
Handles route planning and waypoint generation for vehicle navigation
"""

import carla
import random
import logging
from agents.navigation.global_route_planner import GlobalRoutePlanner

class RoutePlanner:
    """
    Manages route planning for vehicles in the simulation.
    Uses CARLA's GlobalRoutePlanner for generating valid routes.
    """
    
    def __init__(self, world, spawn_points):
        self.world = world
        self.spawn_points = spawn_points
        self.map = world.get_map()
        
        # Initialize global route planner
        sampling_resolution = 1.0  # Distance between waypoints in meters
        self.grp = GlobalRoutePlanner(self.map, sampling_resolution)
        
        logging.info("Route planner initialized")
        
    def plan_longest_route(self, start_location):
        """
        Plan the longest possible route from the given start location.
        
        Args:
            start_location (carla.Location): Starting location
            
        Returns:
            list: Route as list of (waypoint, road_option) tuples, or None if no route found
        """
        max_distance = 0
        best_route = None
        target_location = None
        
        # Test routes to all spawn points
        for spawn_point in self.spawn_points:
            try:
                route = self.grp.trace_route(start_location, spawn_point.location)
                
                if len(route) > max_distance:
                    max_distance = len(route)
                    best_route = route
                    target_location = spawn_point.location
                    
            except Exception as e:
                logging.debug(f"Failed to plan route to spawn point: {e}")
                continue
                
        if best_route:
            # Visualize the route
            self._visualize_route(start_location, target_location, best_route)
            logging.info(f"Planned longest route with {len(best_route)} waypoints")
            
        return best_route
        
    def plan_random_route(self, start_location, min_distance=50):
        """
        Plan a random route from the given start location.
        
        Args:
            start_location (carla.Location): Starting location
            min_distance (int): Minimum number of waypoints required
            
        Returns:
            tuple: (route, end_transform) or (None, None) if no suitable route found
        """
        # Handle different input types
        if hasattr(start_location, 'transform'):
            point_a = start_location.transform.location
        elif hasattr(start_location, 'location'):
            point_a = start_location.location
        else:
            point_a = start_location
            
        route_candidates = []
        
        # Find routes longer than minimum distance
        for spawn_point in self.spawn_points:
            try:
                route = self.grp.trace_route(point_a, spawn_point.location)
                if len(route) > min_distance:
                    route_candidates.append((route, spawn_point))
                    
            except Exception as e:
                logging.debug(f"Failed to plan route: {e}")
                continue
                
        # If no long routes found, try shorter ones
        if not route_candidates:
            logging.info("No long routes found, trying shorter routes...")
            min_distance = 10  # Reduce minimum distance requirement
            
            for spawn_point in self.spawn_points:
                try:
                    route = self.grp.trace_route(point_a, spawn_point.location)
                    if len(route) > min_distance:
                        route_candidates.append((route, spawn_point))
                        
                except Exception as e:
                    continue
                    
        if route_candidates:
            # Select random route from candidates
            selected_route, end_spawn_point = random.choice(route_candidates)
            end_transform = end_spawn_point
            
            logging.info(f"Planned random route with {len(selected_route)} waypoints")
            return selected_route, end_transform
        else:
            logging.error("No valid routes found!")
            return None, None
            
    def _visualize_route(self, start_location, end_location, route, lifetime=120.0):
        """
        Visualize the planned route using debug drawing.
        
        Args:
            start_location (carla.Location): Start point
            end_location (carla.Location): End point  
            route (list): Route waypoints
            lifetime (float): How long to display the visualization
        """
        try:
            # Draw start and end points
            self.world.debug.draw_point(
                start_location, 
                color=carla.Color(r=0, g=255, b=0), 
                size=0.2, 
                life_time=lifetime
            )
            
            self.world.debug.draw_point(
                end_location, 
                color=carla.Color(r=255, g=0, b=0), 
                size=0.2, 
                life_time=lifetime
            )
            
            # Draw route waypoints
            for waypoint, _ in route:
                self.world.debug.draw_point(
                    waypoint.transform.location, 
                    color=carla.Color(r=0, g=255, b=255), 
                    size=0.1, 
                    life_time=lifetime
                )
                
            logging.debug("Route visualization drawn")
            
        except Exception as e:
            logging.warning(f"Failed to visualize route: {e}")
            
    def get_route_info(self, route):
        """
        Get information about a route.
        
        Args:
            route (list): Route as list of waypoints
            
        Returns:
            dict: Route information including length, estimated time, etc.
        """
        if not route:
            return None
            
        total_distance = 0.0
        
        # Calculate total route distance
        for i in range(len(route) - 1):
            current_wp = route[i][0]
            next_wp = route[i + 1][0]
            
            distance = current_wp.transform.location.distance(
                next_wp.transform.location
            )
            total_distance += distance
            
        # Estimate travel time (assuming average speed of 30 km/h)
        average_speed_kmh = 30.0
        estimated_time_seconds = (total_distance / 1000.0) / average_speed_kmh * 3600.0
        
        return {
            'waypoint_count': len(route),
            'total_distance_meters': total_distance,
            'estimated_time_seconds': estimated_time_seconds,
            'estimated_time_minutes': estimated_time_seconds / 60.0
        }
        
    def validate_route(self, route):
        """
        Validate that a route is properly formed and navigable.
        
        Args:
            route (list): Route to validate
            
        Returns:
            bool: True if route is valid, False otherwise
        """
        if not route or len(route) < 2:
            return False
            
        try:
            # Check that all waypoints are valid
            for waypoint, road_option in route:
                if not isinstance(waypoint, carla.Waypoint):
                    return False
                    
                # Verify waypoint has valid transform
                if not hasattr(waypoint, 'transform'):
                    return False
                    
            return True
            
        except Exception as e:
            logging.warning(f"Route validation failed: {e}")
            return False