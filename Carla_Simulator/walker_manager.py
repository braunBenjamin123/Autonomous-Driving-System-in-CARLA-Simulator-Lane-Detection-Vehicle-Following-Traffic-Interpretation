#!/usr/bin/env python

"""
Walker (Pedestrian) Manager for CARLA Autonomous Vehicle Following System
Handles spawning and management of pedestrians (Exercise 1 requirement)
"""

import carla
import random
import logging

class WalkerManager:
    """
    Manages pedestrian (walker) actors in the simulation.
    Part of Exercise 1 requirement for pedestrians in the world.
    """
    
    def __init__(self, world, client, args):
        self.world = world
        self.client = client
        self.args = args
        self.walker_actors = []
        
    def spawn_walkers(self, walker_count, percentage_running=0.1, percentage_crossing=0.1):
        """
        Spawn pedestrians in the simulation world.
        
        Args:
            walker_count (int): Number of pedestrians to spawn
            percentage_running (float): Percentage of walkers that should run
            percentage_crossing (float): Percentage that should cross streets
            
        Returns:
            list: List of all spawned walker-related actors
        """
        walkers_list = []
        all_id = []
        
        blueprint_library = self.world.get_blueprint_library()
        walker_blueprints = blueprint_library.filter('walker.pedestrian.*')
        walker_controller_bp = blueprint_library.find('controller.ai.walker')
        
        logging.info(f"Found {len(walker_blueprints)} walker blueprints")
        
        # Set random seed if specified
        if hasattr(self.args, 'seedw') and self.args.seedw:
            self.world.set_pedestrians_seed(self.args.seedw)
            random.seed(self.args.seedw)
            
        # 1. Generate spawn points with proper navigation checks
        spawn_points = self._generate_walker_spawn_points(walker_count)
        
        if not spawn_points:
            logging.warning("No valid spawn points found for walkers")
            return []
            
        # 2. Prepare batch spawn for walkers
        batch = []
        walker_speeds = []
        
        for spawn_point in spawn_points:
            walker_bp = random.choice(walker_blueprints)
            
            # Configure walker properties
            if walker_bp.has_attribute('is_invincible'):
                walker_bp.set_attribute('is_invincible', 'false')
                
            # Determine walking speed
            if walker_bp.has_attribute('speed'):
                if random.random() > percentage_running:
                    # Walking speed
                    walker_speeds.append(walker_bp.get_attribute('speed').recommended_values[1])
                else:
                    # Running speed
                    walker_speeds.append(walker_bp.get_attribute('speed').recommended_values[2])
            else:
                walker_speeds.append(0.0)
                
            batch.append(carla.command.SpawnActor(walker_bp, spawn_point))
            
        # Execute batch spawn
        results = self.client.apply_batch_sync(batch, True)
        
        # Filter successful spawns
        successful_walkers = []
        walker_speed_filtered = []
        
        for i, result in enumerate(results):
            if not result.error:
                successful_walkers.append({"id": result.actor_id})
                walker_speed_filtered.append(walker_speeds[i])
            else:
                logging.debug(f"Failed to spawn walker: {result.error}")
                
        walker_speeds = walker_speed_filtered
        walkers_list = successful_walkers
        
        # 3. Spawn controllers for successful walkers
        if walkers_list:
            batch = []
            for walker in walkers_list:
                batch.append(carla.command.SpawnActor(
                    walker_controller_bp, 
                    carla.Transform(), 
                    walker["id"]
                ))
                
            results = self.client.apply_batch_sync(batch, True)
            
            # Link controllers to walkers
            successful_controllers = []
            for i, result in enumerate(results):
                if not result.error:
                    walkers_list[i]["con"] = result.actor_id
                    successful_controllers.append(walkers_list[i])
                else:
                    logging.debug(f"Failed to spawn walker controller: {result.error}")
                    
            walkers_list = successful_controllers
            
        # 4. Collect all actor IDs
        for walker in walkers_list:
            all_id.append(walker["con"])  # Controller ID
            all_id.append(walker["id"])   # Walker ID
            
        # Get all actors
        all_actors = self.world.get_actors(all_id)
        
        # 5. Wait for synchronization
        if self.args.sync:
            self.world.tick()
        else:
            self.world.wait_for_tick()
            
        # 6. Configure walker behavior
        self._configure_walker_behavior(walkers_list, walker_speeds, percentage_crossing)
        
        self.walker_actors = all_actors
        logging.info(f"Successfully spawned {len(walkers_list)} pedestrians")
        
        return list(all_actors)
        
    def _generate_walker_spawn_points(self, walker_count):
        """
        Generate valid spawn points for walkers on sidewalks.
        
        Args:
            walker_count (int): Number of spawn points needed
            
        Returns:
            list: List of valid Transform objects for walker spawning
        """
        spawn_points = []
        max_attempts = walker_count * 5  # Allow multiple attempts
        attempts = 0
        
        while len(spawn_points) < walker_count and attempts < max_attempts:
            try:
                # Get random location from navigation mesh
                location = self.world.get_random_location_from_navigation()
                
                if location is None:
                    attempts += 1
                    continue
                    
                # Verify location is on sidewalk
                waypoint = self.world.get_map().get_waypoint(
                    location, 
                    project_to_road=True, 
                    lane_type=carla.LaneType.Sidewalk
                )
                
                if waypoint is not None:
                    # Create transform with random rotation
                    rotation = carla.Rotation(yaw=random.uniform(-180, 180))
                    spawn_point = carla.Transform(location, rotation)
                    spawn_points.append(spawn_point)
                    
                    logging.debug(f"Generated walker spawn point: {location.x:.1f}, {location.y:.1f}")
                    
                attempts += 1
                
            except Exception as e:
                logging.debug(f"Error generating walker spawn point: {e}")
                attempts += 1
                continue
                
        return spawn_points
        
    def _configure_walker_behavior(self, walkers_list, walker_speeds, percentage_crossing):
        """
        Configure AI behavior for spawned walkers.
        
        Args:
            walkers_list (list): List of walker dictionaries with IDs
            walker_speeds (list): List of speeds for each walker
            percentage_crossing (float): Percentage that should cross streets
        """
        # Set global crossing behavior
        self.world.set_pedestrians_cross_factor(percentage_crossing)
        
        # Configure individual walker behavior
        for i, walker_info in enumerate(walkers_list):
            try:
                # Get controller and walker actors
                controller = self.world.get_actor(walker_info["con"])
                walker_actor = self.world.get_actor(walker_info["id"])
                
                if controller and walker_actor:
                    # Start the controller
                    controller.start()
                    
                    # Set random destination
                    target_location = self.world.get_random_location_from_navigation()
                    if target_location:
                        controller.go_to_location(target_location)
                    else:
                        logging.debug("No valid target location found for walker")
                        
                    # Set walking speed
                    if i < len(walker_speeds):
                        controller.set_max_speed(float(walker_speeds[i]))
                        
                    logging.debug(f"Configured walker {i+1} with speed {walker_speeds[i] if i < len(walker_speeds) else 'default'}")
                    
            except Exception as e:
                logging.warning(f"Failed to configure walker {i}: {e}")
                continue
                
    def get_walker_count(self):
        """Get the current number of active walkers"""
        return len(self.walker_actors)
        
    def cleanup_walkers(self):
        """Clean up all walker actors"""
        for actor in self.walker_actors:
            try:
                if actor is not None:
                    actor.destroy()
            except:
                pass  # Actor might already be destroyed
        self.walker_actors = []