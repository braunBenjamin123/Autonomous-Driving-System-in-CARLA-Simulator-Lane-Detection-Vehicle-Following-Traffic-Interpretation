#!/usr/bin/env python

"""
Scenario Manager for CARLA Autonomous Vehicle Following System
Handles Exercise 1: Creating the scenario with lead vehicle, NPCs, and pedestrians
"""

import carla
import random
import math
import pygame
import numpy as np
import logging
import glob
import os

import camera_system

try:
    import tutorial_cheat_sheet as cs
except ImportError:
    print("Warning: tutorial_cheat_sheet not found. Some features may not work.")
    cs = None

from vehicle_controller import VehicleController
from enhanced_vehicle_controller import EnhancedVehicleController
from npc_manager import NPCManager
from walker_manager import WalkerManager
from camera_system import CameraSystem
from route_planner import RoutePlanner

class ScenarioManager:
    """
    Manages the complete CARLA scenario including:
    - World setup and configuration
    - Vehicle spawning and management
    - NPC traffic and pedestrians
    - Camera system
    - Main simulation loop
    """
    
    def __init__(self, args):
        self.args = args
        self.client = None
        self.world = None
        self.sim_world = None
        self.original_settings = None
        self.actor_list = []
        
        # Main components
        self.lead_vehicle = None
        self.following_vehicle = None
        self.vehicle_controller = None
        self.npc_manager = None
        self.walker_manager = None
        self.camera_system = None
        self.route_planner = None
        
        # Display components
        self.display = None
        self.hud = None
        self.world_display = None
        self.controller = None
        self.clock = None
        self.font = None
        
    def run(self):
        """Main execution method"""
        try:
            self._connect_to_carla()
            self._setup_world()
            self._spawn_vehicles()
            self._setup_traffic_managers()
            self._spawn_npcs()
            self._spawn_walkers()
            self._setup_display()
            self._setup_camera()
            self._setup_route_planning()

            self._run_simulation()
            
        except Exception as e:
            logging.error(f"Error during scenario execution: {e}")
            raise
            
    def _connect_to_carla(self):
        """Connect to CARLA server"""
        self.client = carla.Client(self.args.host, self.args.port)
        self.client.set_timeout(40.0)
        
        # Load Town01 as specified in requirements
        self.world = self.client.load_world('Town01')
        self.sim_world = self.client.get_world()
        
        logging.info("Connected to CARLA and loaded Town01")
        
    def _setup_world(self):
        """Configure world settings for synchronous mode if needed"""
        if self.args.sync:
            self.original_settings = self.sim_world.get_settings()
            settings = self.sim_world.get_settings()
            if not settings.synchronous_mode:
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = 0.05
                self.sim_world.apply_settings(settings)
                logging.info("Enabled synchronous mode")
                
    def _spawn_vehicles(self):
        """Spawn the lead vehicle (red) and following vehicle"""
        blueprint_library = self.sim_world.get_blueprint_library()
        spawn_points = self.world.get_map().get_spawn_points()
        
        # Configure lead vehicle to be RED for visual detection
        lead_vehicle_bp = blueprint_library.find('vehicle.carlamotors.carlacola')
        if lead_vehicle_bp.has_attribute('color'):
            # Set to red color for detection
            lead_vehicle_bp.set_attribute('color', '255,0,0')  # RGB red
        
        
        # Spawn lead vehicle (Exercise 1 requirement)
        spawn_point1 = random.choice(spawn_points)
        self.lead_vehicle = self.world.try_spawn_actor(lead_vehicle_bp, spawn_point1)
        if not self.lead_vehicle:
            raise RuntimeError("Failed to spawn lead vehicle")
            
        # Configure following vehicle (different color to distinguish)
        following_vehicle_bp = blueprint_library.find('vehicle.tesla.model3')
        if following_vehicle_bp.has_attribute('color'):
            # Set to blue for contrast
            colors = following_vehicle_bp.get_attribute('color').recommended_values
            # Look for blue color
            for color in colors:
                if 'Blue' in color or '0,0,255' in color or '0,81,186' in color:
                    following_vehicle_bp.set_attribute('color', color)
                    break
            
        # Spawn following vehicle behind the lead vehicle
        loc1 = spawn_point1.location
        yaw = math.radians(spawn_point1.rotation.yaw)
        offset = carla.Location(
            x=loc1.x - 10 * math.cos(yaw),
            y=loc1.y - 10 * math.sin(yaw),
            z=loc1.z
        )
        spawn_point2 = carla.Transform(offset, spawn_point1.rotation)
        self.following_vehicle = self.world.try_spawn_actor(following_vehicle_bp, spawn_point2)
        if not self.following_vehicle:
            self.lead_vehicle.destroy()
            raise RuntimeError("Failed to spawn following vehicle")
            
        self.actor_list.extend([self.lead_vehicle, self.following_vehicle])
        
        # Initialize vehicle controller for Exercise 2 & 3 with visual detection
        self.vehicle_controller = EnhancedVehicleController(
            self.lead_vehicle, 
            self.following_vehicle,
            traffic_sign_model_path="yolov5\\best.pt",
        )
        
        logging.info(f"Spawned RED lead vehicle ({self.lead_vehicle.type_id}) and BLUE following vehicle ({self.following_vehicle.type_id})")
        
    def _setup_traffic_managers(self):
        """Setup traffic managers for different vehicle types"""
        # Traffic manager for our special vehicles
        tm_port1 = 8000
        traffic_manager1 = self.client.get_trafficmanager(tm_port1)
        traffic_manager1.set_synchronous_mode(self.args.sync)
        
        # Traffic manager for NPCs
        tm_port2 = 8001
        traffic_manager2 = self.client.get_trafficmanager(tm_port2)
        traffic_manager2.set_synchronous_mode(self.args.sync)
        
        # Disable autopilot for our controlled vehicles
        self.lead_vehicle.set_autopilot(False, tm_port1)
        self.following_vehicle.set_autopilot(False, tm_port1)
        
        self.tm_ports = (tm_port1, tm_port2)
        
    def _spawn_npcs(self):
        """Spawn NPC vehicles as required in Exercise 1"""
        spawn_points = self.world.get_map().get_spawn_points()
        
        # Filter out spawn points too close to our vehicles
        lead_pos = self.lead_vehicle.get_transform().location
        following_pos = self.following_vehicle.get_transform().location
        
        available_spawn_points = [
            sp for sp in spawn_points
            if (sp.location.distance(lead_pos) > 5.0 and 
                sp.location.distance(following_pos) > 5.0)
        ]
        
        self.npc_manager = NPCManager(
            self.sim_world, 
            self.client, 
            available_spawn_points,
            self.tm_ports[1]  # Use NPC traffic manager
        )
        
        npc_vehicles = self.npc_manager.spawn_npcs(self.args.num_npcs)
        self.actor_list.extend(npc_vehicles)
        
        logging.info(f"Spawned {len(npc_vehicles)} NPC vehicles")
        
    def _spawn_walkers(self):
        """Spawn pedestrians as required in Exercise 1"""
        self.walker_manager = WalkerManager(self.world, self.client, self.args)
        walker_actors = self.walker_manager.spawn_walkers(self.args.num_walkers)
        self.actor_list.extend(walker_actors)
        
        logging.info(f"Spawned {len(walker_actors)} pedestrians")
        
    def _setup_camera(self):
        """Setup camera system attached to following vehicle"""
        self.camera_system = CameraSystem(
            self.sim_world,
            self.following_vehicle,
            self.world_display,
            self.display,
            self.args,
            self.font
        )
        camera_actor = self.camera_system.setup_camera()
        self.actor_list.append(camera_actor)

        
        logging.info("Camera system initialized")
        
    def _setup_route_planning(self):
        """Setup route planning for the lead vehicle"""
        spawn_points = self.world.get_map().get_spawn_points()
        self.route_planner = RoutePlanner(self.world, spawn_points)
        
        # Plan initial route from lead vehicle's position
        initial_route = self.route_planner.plan_longest_route(
            self.lead_vehicle.get_transform().location
        )
        
        if initial_route:
            self.vehicle_controller.set_route(initial_route)
            logging.info(f"Initial route planned with {len(initial_route)} waypoints")
        else:
            logging.warning("No initial route found")
            
    def _setup_display(self):
        """Setup pygame display and UI components"""
        self.display = pygame.display.set_mode(
            (self.args.width, self.args.height),
            pygame.HWSURFACE | pygame.DOUBLEBUF
        )
        self.display.fill((0, 0, 0))
        pygame.display.flip()
        
        if cs:
            self.hud = cs.HUD(self.args.width, self.args.height)
            self.world_display = cs.World(self.sim_world, self.hud, self.args, self.following_vehicle)
            self.controller = cs.KeyboardControl(self.world_display, getattr(self.args, 'autopilot', False))
        
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('Arial', 18)
        
        logging.info("Display system initialized")
        
    def _run_simulation(self):
        """Main simulation loop"""
        if self.args.sync:
            self.sim_world.tick()
        else:
            self.sim_world.wait_for_tick()
            
        route_count = 0
        max_routes = 5  # Limit for testing
        
        while route_count < max_routes:
            logging.info(f"Starting route {route_count + 1}")
            
            # Run the vehicle following simulation (Exercises 2 & 3)
            route_completed = self._follow_route()
            
            if not route_completed:
                break  # User wants to quit
                
            logging.info(f"Route {route_count + 1} completed")
            route_count += 1
            
            # Plan next route
            if not self._plan_next_route():
                logging.info("No more routes available, ending simulation")
                break
                
    def _follow_route(self):
        """Execute the route following behavior"""
        return self.vehicle_controller.follow_route(
            self.sim_world,
            self.args,
            self.camera_system.get_camera_data(),
            self.world_display,
            self.controller,
            self.clock,
            self.font,
            self.display,
            self.client
        )
        
    def _plan_next_route(self):
        """Plan the next route for continued simulation"""
        if self.vehicle_controller.current_route:
            # Get last waypoint from current route
            last_waypoint = self.vehicle_controller.current_route[-1][0]
            new_route = self.route_planner.plan_random_route(
                last_waypoint.transform.location
            )
            
            if new_route and new_route[0]:  # Check both route and first element exist
                self.vehicle_controller.set_route(new_route[0])  # new_route is tuple (route, end_transform)
                return True
                
        return False
        
    def cleanup(self):
        """Clean up all spawned actors and restore settings"""
        if self.original_settings:
            self.sim_world.apply_settings(self.original_settings)
        
        # Clean up vehicle controller and visual detection system
        if self.vehicle_controller:
            self.vehicle_controller.cleanup()
            
        logging.info("Destroying actors...")
        for actor in self.actor_list:
            if actor is not None:
                try:
                    actor.destroy()
                except:
                    pass  # Actor might already be destroyed
                    
        if self.world is not None:
            logging.info("Cleanup completed")