#!/usr/bin/env python

"""
Vehicle Controller for CARLA Autonomous Vehicle Following System
Implements Exercise 2: Vehicle following functionality using visual detection
Implements Exercise 3: Natural movement simulation
"""

import carla
import math
import pygame
import logging
from collections import deque
from object_detection import VisualVehicleDetector
from detection_visualizer import DetectionVisualizer

class VehicleController:
    """
    Controls the behavior of both the lead vehicle and the following vehicle.
    The following vehicle collects waypoints from the lead vehicle's path and follows them.
    """
    
    def __init__(self, lead_vehicle, following_vehicle):
        self.lead_vehicle = lead_vehicle
        self.following_vehicle = following_vehicle
        self.current_route = None
        self.current_waypoint_index = 0
        
        # Initialize vehicles properly
        self._initialize_vehicles()
        
        # Visual detection system for following the red car
        self.visual_detector = VisualVehicleDetector(
            lead_vehicle.get_world(), 
            following_vehicle,
            target_color=(255, 0, 0)  # Red color detection
        )
        
        # Enhanced visualization system
        self.detection_visualizer = None
        
        # Waypoint collection system for following vehicle
        self.collected_waypoints = deque(maxlen=1000)  # Store up to 1000 waypoints
        self.following_waypoint_index = 0
        self.waypoint_collection_distance = 3.0  # Collect waypoint every 5 meters
        self.last_collected_position = None
        self.min_waypoint_distance = 3.0  # Minimum distance between waypoints
        
        # Following parameters
        self.target_speed = 30.0  # km/h
        self.waypoint_reached_threshold = 2.5  # meters   self.waypoint_reached_threshold = max(2.5, following_speed / 10)
        self.lookahead_distance = 20.0  # How far ahead to look for next waypoint
        
        # Detection parameters
        self.detection_lost_timeout = 5.0  # seconds before stopping collection
        self.last_detection_time = 0
        self.initial_detection_made = False

        # Add start delay for lead vehicle
        self.start_time = None
        self.lead_vehicle_delay = 5.0  # 5 seconds delay
        logging.info("Vehicle controller initialized with waypoint collection system")
        
    def _initialize_vehicles(self):
        """Initialize vehicles with proper control settings"""
        initial_control = carla.VehicleControl()
        initial_control.throttle = 0.0
        initial_control.steer = 0.0
        initial_control.brake = 0.0
        initial_control.hand_brake = False
        initial_control.reverse = False
        initial_control.manual_gear_shift = False
        initial_control.gear = 0
        
        self.lead_vehicle.apply_control(initial_control)
        self.following_vehicle.apply_control(initial_control)
        
        logging.info("Vehicles initialized with clean control state")
        
    def set_route(self, route):
        """Set a new route for the lead vehicle to follow"""
        self.current_route = route
        self.current_waypoint_index = 0
        logging.info(f"New route set with {len(route)} waypoints for lead vehicle")
        
    def follow_route(self, sim_world, args, camera_data, world_display, 
                    controller, clock, font, display, client):
        """
        Main route following loop.
        Lead vehicle follows the planned route.
        Following vehicle detects lead and collects/follows waypoints.
        """
        if not self.current_route:
            logging.warning("No route set for lead vehicle")
            return False
            
        try:
            while self.current_waypoint_index < len(self.current_route):
                # Handle pygame events and world updates
                if not self._handle_frame_update(sim_world, args, world_display, 
                                               controller, clock, client, display, 
                                               camera_data, font):
                    return False  # User wants to quit
                    
                # Control lead vehicle to follow planned route
                self._control_lead_vehicle()
                
                # Collect waypoints from lead vehicle when detected
                self._collect_waypoints_from_lead()
                
                # Control following vehicle to follow collected waypoints
                self._control_following_vehicle()
                
                # Check if current waypoint is reached by lead vehicle
                if self._is_waypoint_reached():
                    self.current_waypoint_index += 1
                    if self.current_waypoint_index < len(self.current_route):
                        logging.debug(f"Lead vehicle reached waypoint {self.current_waypoint_index}/{len(self.current_route)}")
                    
                # Log status periodically
                if self.current_waypoint_index % 10 == 0:
                    self._log_vehicle_status()
                    
                # Small delay for smooth simulation
                pygame.time.wait(20)
                
            return True  # Route completed successfully
            
        except Exception as e:
            logging.error(f"Error in follow_route: {e}")
            import traceback
            traceback.print_exc()
            return False
            
    def _handle_frame_update(self, sim_world, args, world_display, controller, 
                           clock, client, display, camera_data, font):
        """Handle frame updates, events, and display rendering"""
        if args.sync:
            sim_world.tick()
            
        clock.tick_busy_loop(60)
        
        # Initialize visualizer if not done yet
        if self.detection_visualizer is None:
            self.detection_visualizer = DetectionVisualizer(args.width, args.height)
            
        # Check for user input/quit events
        if controller and controller.parse_events(client, world_display, clock, args.sync):
            return False
            
        # Update world display
        if world_display:
            world_display.tick(clock)
            world_display.render(display)
            
        # Render camera view
        self._render_camera_view(display, camera_data, args, font)
        
        # Update and render enhanced detection visualization
        self.detection_visualizer.update_detection_data(self.visual_detector)
        self.detection_visualizer.render_detection_overlay(display, self.visual_detector)
        
        # Render waypoint visualization
        self._render_waypoint_visualization(display, font)
        
        pygame.display.flip()
        return True
        
    def _render_camera_view(self, display, camera_data, args, font):
        """Render the main camera view on the display"""
        if camera_data.get('surface') is not None:
            camera_view = pygame.transform.scale(camera_data['surface'], (554, 312))
            display.blit(camera_view, (args.width - 564, 10))
            rgb_label = font.render('RGB Camera - Following Vehicle', True, (255, 255, 255))
            display.blit(rgb_label, (args.width - 564, 322))
            
    def _render_waypoint_visualization(self, display, font):
        """Render waypoint collection status"""
        # Create info panel
        panel_x = 10
        panel_y = 200
        
        info_lines = [
            f"Collected Waypoints: {len(self.collected_waypoints)}",
            f"Following Waypoint: {self.following_waypoint_index}",
            f"Detection Status: {'ACTIVE' if self.visual_detector.is_target_detected() else 'LOST'}",
            f"Initial Detection: {'YES' if self.initial_detection_made else 'NO'}"
        ]
        
        for i, line in enumerate(info_lines):
            text_surface = font.render(line, True, (0, 255, 0))
            display.blit(text_surface, (panel_x, panel_y + i * 20))
            
    def _control_lead_vehicle(self):
        """Control the lead vehicle to follow the planned route"""

        # Initialize start time on first call
        if self.start_time is None:
            self.start_time = self.lead_vehicle.get_world().get_snapshot().timestamp.elapsed_seconds
            
        # Check if delay period has passed
        current_time = self.lead_vehicle.get_world().get_snapshot().timestamp.elapsed_seconds
        if current_time - self.start_time < self.lead_vehicle_delay:
            # Keep vehicle stopped during delay
            stop_control = carla.VehicleControl()
            stop_control.throttle = 0.0
            stop_control.brake = 1.0
            stop_control.hand_brake = True
            self.lead_vehicle.apply_control(stop_control)
            return
        
        # Release handbrake after delay
        if current_time - self.start_time < self.lead_vehicle_delay + 0.1:
            release_control = carla.VehicleControl()
            release_control.hand_brake = False
            self.lead_vehicle.apply_control(release_control)
        
        # Continue with normal control logic
        if self.current_waypoint_index >= len(self.current_route):
            return

        if self.current_waypoint_index >= len(self.current_route):
            return
            
        # Get current vehicle state
        velocity = self.vehicle.get_velocity()
        following_speed = (velocity.x**2 + velocity.y**2 + velocity.z**2)**0.5  # m/s

        self.waypoint_reached_threshold = max(2.5, following_speed / 10)

        
        # Get target waypoint
        current_waypoint = self.current_route[self.current_waypoint_index][0]
        target_transform = current_waypoint.transform
        
        # Calculate steering angle
        steering_angle = self._calculate_steering_angle(
            self.lead_vehicle, target_transform
        )
        
        # Create control command
        control = carla.VehicleControl()
        
        # Speed control
        if current_speed < self.target_speed:
            control.throttle = min(0.4, 0.3 + (self.target_speed - current_speed) * 0.02)
            control.brake = 0.0
        else:
            control.throttle = max(0.0, 0.5 - (current_speed - self.target_speed) * 0.02)
            control.brake = 0.1 if current_speed > self.target_speed + 10 else 0.0
            
        # Steering control
        control.steer = max(-1.0, min(1.0, steering_angle / 50.0))
        
        # Ensure proper vehicle state
        control.hand_brake = False
        control.reverse = False
        control.manual_gear_shift = False
        
        # Apply control
        self.lead_vehicle.apply_control(control)
        
    def _collect_waypoints_from_lead(self):
        """Collect waypoints from the lead vehicle's path when detected"""
        current_time = self.lead_vehicle.get_world().get_snapshot().timestamp.elapsed_seconds
        
        # Try to detect the lead vehicle
        detected, target_position, confidence = self.visual_detector.detect_target_vehicle()
        
        if detected and confidence > 0.3:
            # Update detection time
            self.last_detection_time = current_time
            self.initial_detection_made = True
            
            # Get lead vehicle's actual position (for waypoint collection)
            lead_position = self.lead_vehicle.get_transform().location
            
            # Check if we should collect a new waypoint
            should_collect = False
            
            if self.last_collected_position is None:
                # First waypoint
                should_collect = True
            else:
                # Check distance from last collected waypoint
                distance_from_last = lead_position.distance(self.last_collected_position)
                if distance_from_last >= self.min_waypoint_distance:
                    should_collect = True
                    
            if should_collect:
                # Create waypoint at lead vehicle's position
                waypoint_transform = carla.Transform(
                    carla.Location(x=lead_position.x, y=lead_position.y, z=lead_position.z),
                    self.lead_vehicle.get_transform().rotation
                )
                
                self.collected_waypoints.append(waypoint_transform)
                self.last_collected_position = lead_position
                
                logging.debug(f"Collected waypoint #{len(self.collected_waypoints)} at "
                            f"({lead_position.x:.1f}, {lead_position.y:.1f})")
                            
        else:
            # Check if we've lost detection for too long
            if self.initial_detection_made:
                time_since_detection = current_time - self.last_detection_time
                if time_since_detection > self.detection_lost_timeout:
                    logging.warning(f"Lost detection for {time_since_detection:.1f}s - stopping waypoint collection")
                    
    def _control_following_vehicle(self):
        """Control the following vehicle to follow collected waypoints"""
        # Don't move until we have initial detection and some waypoints
        if not self.initial_detection_made or len(self.collected_waypoints) < 2:
            self._stop_following_vehicle()
            return
            
        # Check if we have waypoints to follow
        if self.following_waypoint_index >= len(self.collected_waypoints):
            # No more waypoints - stop or wait
            self._stop_following_vehicle()
            return
            
        # Get current vehicle state
        following_transform = self.following_vehicle.get_transform()
        following_location = following_transform.location
        following_velocity = self.following_vehicle.get_velocity()
        following_speed = 3.6 * math.sqrt(
            following_velocity.x**2 + following_velocity.y**2 + following_velocity.z**2
        )
        
        # Get current target waypoint
        target_waypoint = self.collected_waypoints[self.following_waypoint_index]
        target_location = target_waypoint.location
        
        # Calculate distance to current waypoint
        distance_to_waypoint = following_location.distance(target_location)
        
        # Check if we've reached the current waypoint
        if distance_to_waypoint < self.waypoint_reached_threshold:
            self.following_waypoint_index += 1
            logging.debug(f"Following vehicle reached waypoint {self.following_waypoint_index}")
            
            # If no more waypoints, return
            if self.following_waypoint_index >= len(self.collected_waypoints):
                return
                
            # Update to next waypoint
            target_waypoint = self.collected_waypoints[self.following_waypoint_index]
            target_location = target_waypoint.location
            distance_to_waypoint = following_location.distance(target_location)
            
        # Look ahead for smoother following
        lookahead_index = min(
            self.following_waypoint_index + 2,
            len(self.collected_waypoints) - 1
        )
        lookahead_waypoint = self.collected_waypoints[lookahead_index]
        
        # Calculate steering angle to lookahead waypoint
        steering_angle = self._calculate_steering_angle(
            self.following_vehicle, lookahead_waypoint
        )
        
        # Create control
        control = carla.VehicleControl()
        
        # Steering
        control.steer = max(-1.0, min(1.0, steering_angle / 45.0))
        
        # Nach dem Berechnen von distance_to_waypoint
        distance_to_lead = self.lead_vehicle.get_transform().location.distance(following_location)

        if distance_to_lead > 25:
            target_speed = 60.0  # Versuche aufzuholen
        elif distance_to_waypoint > 20:
            target_speed = 50.0
        else:
            target_speed = 30.0
            
        # Throttle/brake control
        if following_speed < target_speed:
            control.throttle = min(1.0, 0.4 + (target_speed - following_speed) * 0.03)
            control.brake = 0.0
        else:
            control.throttle = 0.0
            control.brake = min(0.5, (following_speed - target_speed) * 0.02)
            
        # Ensure proper vehicle state
        control.hand_brake = False
        control.reverse = False
        control.manual_gear_shift = False
        
        # Apply control
        self.following_vehicle.apply_control(control)
        
        logging.debug(f"Following waypoint {self.following_waypoint_index}, "
                     f"distance: {distance_to_waypoint:.1f}m, "
                     f"speed: {following_speed:.1f}km/h")
                     
    def _stop_following_vehicle(self):
        """Stop the following vehicle"""
        control = carla.VehicleControl()
        control.throttle = 0.0
        control.brake = 0.5
        control.steer = 0.0
        control.hand_brake = False
        control.reverse = False
        control.manual_gear_shift = False
        self.following_vehicle.apply_control(control)
        
    def _calculate_steering_angle(self, vehicle, target_transform):
        """Calculate the steering angle needed to reach the target transform"""
        try:
            vehicle_transform = vehicle.get_transform()
            vehicle_forward = vehicle_transform.get_forward_vector()
            vehicle_location = vehicle_transform.location
            target_location = target_transform.location
            
            # Calculate vector from vehicle to target
            target_vector = carla.Vector3D(
                target_location.x - vehicle_location.x,
                target_location.y - vehicle_location.y,
                0.0
            )
            
            # Calculate dot product and magnitudes
            dot_product = (vehicle_forward.x * target_vector.x + 
                          vehicle_forward.y * target_vector.y)
            vehicle_mag = math.sqrt(vehicle_forward.x**2 + vehicle_forward.y**2)
            target_mag = math.sqrt(target_vector.x**2 + target_vector.y**2)
            
            if target_mag == 0:
                return 0.0
                
            # Calculate angle
            angle = math.acos(max(-1.0, min(1.0, dot_product / (vehicle_mag * target_mag))))
            
            # Determine sign (left/right)
            cross_product = (vehicle_forward.x * target_vector.y - 
                           vehicle_forward.y * target_vector.x)
            if cross_product < 0:
                angle = -angle
                
            # Convert to degrees
            return math.degrees(angle)
            
        except Exception as e:
            logging.warning(f"Error calculating steering angle: {e}")
            return 0.0
            
    def _is_waypoint_reached(self):
        """Check if the current waypoint has been reached by the lead vehicle"""
        if self.current_waypoint_index >= len(self.current_route):
            return False
            
        vehicle_location = self.lead_vehicle.get_transform().location
        target_location = self.current_route[self.current_waypoint_index][0].transform.location
        
        distance = math.sqrt(
            (target_location.x - vehicle_location.x)**2 +
            (target_location.y - vehicle_location.y)**2
        )
        
        return distance < 3.0
        
    def _log_vehicle_status(self):
        """Log current status of both vehicles"""
        # Lead vehicle status
        lead_velocity = self.lead_vehicle.get_velocity()
        lead_speed = 3.6 * math.sqrt(lead_velocity.x**2 + lead_velocity.y**2 + lead_velocity.z**2)
        
        # Following vehicle status  
        following_velocity = self.following_vehicle.get_velocity()
        following_speed = 3.6 * math.sqrt(
            following_velocity.x**2 + following_velocity.y**2 + following_velocity.z**2
        )
        
        # Distance between vehicles
        lead_pos = self.lead_vehicle.get_transform().location
        following_pos = self.following_vehicle.get_transform().location
        actual_distance = lead_pos.distance(following_pos)
        
        logging.info(
            f"Lead: {lead_speed:.1f}km/h at WP {self.current_waypoint_index}, "
            f"Following: {following_speed:.1f}km/h at WP {self.following_waypoint_index}, "
            f"Distance: {actual_distance:.1f}m, "
            f"Collected WPs: {len(self.collected_waypoints)}"
        )
            
    def cleanup(self):
        """Clean up visual detection system"""
        if hasattr(self, 'visual_detector'):
            self.visual_detector.cleanup()
            logging.info("Vehicle controller cleaned up")