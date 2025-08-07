#!/usr/bin/env python

"""
NPC Manager for CARLA Autonomous Vehicle Following System
Handles spawning and management of NPC vehicles (Exercise 1 requirement)
"""

import carla
import random
import logging

class NPCManager:
    """
    Manages NPC (Non-Player Character) vehicles in the simulation.
    Part of Exercise 1 requirement for additional traffic in the world.
    """
    
    def __init__(self, world, client, spawn_points, traffic_manager_port):
        self.world = world
        self.client = client
        self.spawn_points = spawn_points
        self.traffic_manager_port = traffic_manager_port
        self.npc_vehicles = []
        
    def spawn_npcs(self, num_npcs):
        """
        Spawn the specified number of NPC vehicles.
        
        Args:
            num_npcs (int): Number of NPC vehicles to spawn
            
        Returns:
            list: List of spawned NPC vehicle actors
        """
        blueprint_library = self.world.get_blueprint_library()
        npc_blueprints = blueprint_library.filter('vehicle.*')
        
        # Filter out some problematic vehicle types
        npc_blueprints = [bp for bp in npc_blueprints 
                         if not any(x in bp.id for x in ['isetta', 'carlacola', 'cybertruck', 'firetruck'])]
        
        spawned_vehicles = []
        spawn_attempts = 0
        max_attempts = num_npcs * 3  # Allow multiple attempts per desired vehicle
        
        while len(spawned_vehicles) < num_npcs and spawn_attempts < max_attempts:
            try:
                # Select random blueprint and spawn point
                npc_bp = random.choice(npc_blueprints)
                spawn_point = random.choice(self.spawn_points)
                
                # Try to spawn the vehicle
                npc_vehicle = self.world.try_spawn_actor(npc_bp, spawn_point)
                
                if npc_vehicle:
                    # Enable autopilot with traffic manager
                    npc_vehicle.set_autopilot(True, self.traffic_manager_port)
                    spawned_vehicles.append(npc_vehicle)
                    self.npc_vehicles.append(npc_vehicle)
                    
                    logging.debug(f"Spawned NPC vehicle {len(spawned_vehicles)}: {npc_bp.id}")
                    
                spawn_attempts += 1
                
            except Exception as e:
                logging.warning(f"Failed to spawn NPC vehicle: {e}")
                spawn_attempts += 1
                continue
                
        logging.info(f"Successfully spawned {len(spawned_vehicles)} NPC vehicles out of {num_npcs} requested")
        return spawned_vehicles
        
    def configure_traffic_behavior(self, traffic_manager):
        """
        Configure traffic manager behavior for more realistic NPC driving.
        
        Args:
            traffic_manager: CARLA traffic manager instance
        """
        # Set global traffic manager parameters
        traffic_manager.set_global_distance_to_leading_vehicle(2.5)
        traffic_manager.set_respawn_dormant_vehicles(True)
        traffic_manager.set_boundaries_respawn_dormant_vehicles(25, 700)
        
        # Configure individual vehicle behaviors
        for vehicle in self.npc_vehicles:
            try:
                # Add some randomness to driving behavior
                speed_difference = random.uniform(-20, 10)  # -20% to +10% speed variation
                traffic_manager.vehicle_percentage_speed_difference(vehicle, speed_difference)
                
                # Random chance for more aggressive/cautious driving
                if random.random() < 0.3:  # 30% chance for distance modification
                    distance_modification = random.uniform(0.5, 3.0)
                    traffic_manager.distance_to_leading_vehicle(vehicle, distance_modification)
                    
                # Random chance for lane changing behavior
                if random.random() < 0.2:  # 20% chance to disable lane changes
                    traffic_manager.auto_lane_change(vehicle, False)
                    
            except Exception as e:
                logging.warning(f"Failed to configure NPC vehicle behavior: {e}")
                
    def get_npc_count(self):
        """Get the current number of active NPC vehicles"""
        return len(self.npc_vehicles)
        
    def cleanup_npcs(self):
        """Clean up all NPC vehicles"""
        for vehicle in self.npc_vehicles:
            try:
                if vehicle is not None:
                    vehicle.destroy()
            except:
                pass  # Vehicle might already be destroyed
        self.npc_vehicles = []