#!/usr/bin/env python

"""
Enhanced Vehicle Controller for CARLA Autonomous Vehicle Following System
Implements traffic sign and light compliance in addition to vehicle following
"""
import queue

import carla
import math

from camera_system import image_queue
from lane_detection.openvino_lane_detector import OpenVINOLaneDetector
from lane_detect import get_lane_detection_image

import cv2
import pygame
import logging
from collections import deque
from enhanced_object_detection import EnhancedVisualDetector
from detection_visualizer import DetectionVisualizer
from traffic_detection_module import TrafficDetectionVisualizer

class EnhancedVehicleController:
    """
    Extended vehicle controller that respects traffic signs and lights
    """
    
    def __init__(self, lead_vehicle, following_vehicle, traffic_sign_model_path=None):
        self.lead_vehicle = lead_vehicle
        self.following_vehicle = following_vehicle
        self.current_route = None
        self.current_waypoint_index = 0
        self.image_queue = queue.Queue()
        self.lane_detector = OpenVINOLaneDetector()
       # self.image_queue = image_queue
        
        # Initialize vehicles
        self._initialize_vehicles()
        
        # Enhanced visual detection with traffic signs/lights
        self.visual_detector = EnhancedVisualDetector(
            lead_vehicle.get_world(), 
            following_vehicle,
            target_color=(255, 0, 0),
            traffic_sign_model_path=traffic_sign_model_path
        )
        
        # Visualization systems
        self.detection_visualizer = None
        self.traffic_visualizer = None
        
        # Waypoint collection system
        self.collected_waypoints = deque(maxlen=1000)
        self.following_waypoint_index = 0
        self.waypoint_collection_distance = 5.0
        self.last_collected_position = None
        self.min_waypoint_distance = 3.0
        
        # Following parameters
        self.base_target_speed = 50.0  # Base speed when no limits
        self.current_speed_limit = None
        self.waypoint_reached_threshold = 2.5
        self.lookahead_distance = 20.0
        
        # Traffic compliance
        self.traffic_light_stop_distance = 5.0  # meters before light to stop
        self.is_stopped_at_light = False
        self.light_stop_time = 0
        
        # Detection parameters
        self.detection_lost_timeout = 5.0
        self.last_detection_time = 0
        self.initial_detection_made = False
        
        # Delay for lead vehicle
        self.start_time = None
        self.lead_vehicle_delay = 5.0
        
        logging.info("Enhanced vehicle controller with traffic compliance initialized")
    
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
        """Enhanced route following with traffic compliance"""
        if not self.current_route:
            logging.warning("No route set for lead vehicle")
            return False
        
        try:
            while self.current_waypoint_index < len(self.current_route):
                # Handle frame update with enhanced visualization
                if not self._handle_enhanced_frame_update(sim_world, args, world_display, 
                                                         controller, clock, client, display, 
                                                         camera_data, font):
                    return False
                
                # Get comprehensive detections
                all_detections = self.visual_detector.get_comprehensive_detections()
                
                # Update speed limit
                if all_detections['speed_limit']:
                    self.current_speed_limit = all_detections['speed_limit']
                
                # Control lead vehicle with traffic compliance
                self._control_lead_vehicle_with_traffic_rules(all_detections)
                
                # Collect waypoints when lead vehicle detected
                self._collect_waypoints_from_lead()
                
                # Control following vehicle with traffic compliance
                self._control_following_vehicle_with_traffic_rules(all_detections)
                
                # Check waypoint progress
                if self._is_waypoint_reached():
                    self.current_waypoint_index += 1
                    if self.current_waypoint_index < len(self.current_route):
                        logging.debug(f"Lead vehicle reached waypoint {self.current_waypoint_index}/{len(self.current_route)}")
                
                # Log status periodically
                if self.current_waypoint_index % 10 == 0:
                    self._log_enhanced_vehicle_status()
                
                pygame.time.wait(20)
            
            return True
            
        except Exception as e:
            logging.error(f"Error in enhanced follow_route: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def _handle_enhanced_frame_update(self, sim_world, args, world_display, controller, 
                                    clock, client, display, camera_data, font):
        """Enhanced frame update with traffic visualization"""
        if args.sync:
            sim_world.tick()
        
        clock.tick_busy_loop(60)
        
        # Initialize visualizers
        if self.detection_visualizer is None:
            self.detection_visualizer = DetectionVisualizer(args.width, args.height)
        if self.traffic_visualizer is None:
            self.traffic_visualizer = TrafficDetectionVisualizer(args.width, args.height)
        
        # Check for user input
        if controller and controller.parse_events(client, world_display, clock, args.sync):
            return False
        
        # Update world display
        if world_display:
            world_display.tick(clock)
            world_display.render(display)
        
        # Render enhanced camera view with traffic detections
        self._render_enhanced_camera_view(display, camera_data, args, font, image_queue)
        
        # Update and render detection visualizations
        self.detection_visualizer.update_detection_data(self.visual_detector)
        self.detection_visualizer.render_detection_overlay(display, self.visual_detector)
        
        # Render traffic detection overlay
        self.traffic_visualizer.render_traffic_overlay(display, self.visual_detector.traffic_detector)
        
        # Render waypoint and compliance info
        self._render_enhanced_info(display, font, args.width, args.height)
        
        pygame.display.flip()
        return True
    
    def _render_enhanced_camera_view(self, display, camera_data, args, font, image_queue):
        """Render camera view with traffic detection overlays"""
        # Get enhanced image with all overlays
        enhanced_image = self.visual_detector.get_enhanced_image_with_overlays()
        
        if enhanced_image is not None:
            # Convert to pygame surface
            enhanced_surface = pygame.surfarray.make_surface(enhanced_image.swapaxes(0, 1))
            camera_view = pygame.transform.scale(enhanced_surface, (554, 312))
            display.blit(camera_view, (args.width - 564, 10))
            
            # Add label
            label_text = 'Enhanced Camera - Vehicle + Traffic Detection'
            rgb_label = font.render(label_text, True, (255, 255, 255))
            display.blit(rgb_label, (args.width - 564, 322))

        if not image_queue.empty():
            image = image_queue.get()
            lane_img = get_lane_detection_image(self.lane_detector, image, display)
            self.image_queue.put(lane_img)
            # Convert the image from BGR (OpenCV format) to RGB (Pygame format)
            image_rgb = cv2.cvtColor(self.image_queue.get(), cv2.COLOR_BGRA2RGBA)
            # Convert the image to a Pygame
            surfaceimage_surface = pygame.image.frombuffer(image_rgb.tobytes(), image_rgb.shape[1::-1], "RGBA")
            overlay = pygame.transform.scale(surfaceimage_surface, (554, 312))
            # Overlay auf das RGBA Kamera Bild

            display.blit(overlay, (args.width - 564, 10))


    
    def _render_enhanced_info(self, display, font, screen_width, screen_height):
            """Render enhanced status information"""
            panel_width = 250
            
            # Create info lines FIRST
            info_lines = [
                f"Collected Waypoints: {len(self.collected_waypoints)}",
                f"Following Waypoint: {self.following_waypoint_index}",
                f"Target Detection: {'ACTIVE' if self.visual_detector.is_target_detected() else 'LOST'}",
                f"Speed Limit: {self.current_speed_limit if self.current_speed_limit else 'None'} km/h",
                f"Traffic Light: {self.visual_detector.traffic_light_state or 'None'}",
                f"Compliance: {'OK' if self._check_traffic_compliance() else 'VIOLATION'}"
            ]
            
            # THEN calculate panel height
            panel_height = len(info_lines) * 20 + 20
            
            # Position at bottom right using the parameters
            panel_x = screen_width - panel_width - 10   # 10px from right edge
            panel_y = screen_height - panel_height - 10  # 10px from bottom edge
            
            # Background
            panel_surface = pygame.Surface((panel_width, panel_height))
            panel_surface.set_alpha(180)
            panel_surface.fill((20, 20, 20))
            display.blit(panel_surface, (panel_x, panel_y))
            
            # Render text
            for i, line in enumerate(info_lines):
                color = (0, 255, 0) if 'OK' in line else (255, 255, 255)
                if 'VIOLATION' in line:
                    color = (255, 0, 0)
                text_surface = font.render(line, True, color)
                display.blit(text_surface, (panel_x + 10, panel_y + 10 + i * 20))

    def _control_lead_vehicle_with_traffic_rules(self, detections):
        """Control lead vehicle with traffic sign and light compliance"""
        # Initialize start time
        if self.start_time is None:
            self.start_time = self.lead_vehicle.get_world().get_snapshot().timestamp.elapsed_seconds
        
        # Check delay
        current_time = self.lead_vehicle.get_world().get_snapshot().timestamp.elapsed_seconds
        if current_time - self.start_time < self.lead_vehicle_delay:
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
        
        if self.current_waypoint_index >= len(self.current_route):
            return
        
        # Get vehicle state
        vehicle_transform = self.lead_vehicle.get_transform()
        vehicle_location = vehicle_transform.location
        velocity = self.lead_vehicle.get_velocity()
        current_speed = 3.6 * math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
        
        # Determine target speed based on traffic rules
        target_speed = self._calculate_target_speed(detections, current_speed)
        
        # Check for traffic lights
        should_stop = self.visual_detector.should_stop_for_traffic_light()
        should_slow = self.visual_detector.should_slow_for_traffic_light()
        
        # Get target waypoint
        current_waypoint = self.current_route[self.current_waypoint_index][0]
        target_transform = current_waypoint.transform
        
        # Calculate steering
        steering_angle = self._calculate_steering_angle(self.lead_vehicle, target_transform)
        
        # Create control
        control = carla.VehicleControl()
        
        # Handle traffic light stops
        if should_stop:
            control.throttle = 0.0
            control.brake = 1.0
            control.steer = 0.0  # Keep straight when stopped
            logging.debug("Lead vehicle stopping for red light")
        elif should_slow:
            # Slow down for yellow light
            if current_speed > 20:
                control.throttle = 0.0
                control.brake = 0.5
            else:
                control.throttle = 0.2
                control.brake = 0.0
            control.steer = max(-1.0, min(1.0, steering_angle / 50.0))
        else:
            # Normal driving with speed limit compliance
            if current_speed < target_speed:
                control.throttle = min(0.7, 0.4 + (target_speed - current_speed) * 0.02)
                control.brake = 0.0
            else:
                control.throttle = 0.0
                control.brake = min(0.8, (current_speed - target_speed) * 0.05)
            
            control.steer = max(-1.0, min(1.0, steering_angle / 50.0))
        
        # Apply control
        control.hand_brake = False
        control.reverse = False
        control.manual_gear_shift = False
        self.lead_vehicle.apply_control(control)
    
    def _control_following_vehicle_with_traffic_rules(self, detections):
        """Control following vehicle with traffic compliance"""
        # Don't move until initial detection
        if not self.initial_detection_made or len(self.collected_waypoints) < 2:
            self._stop_following_vehicle()
            return
        
        if self.following_waypoint_index >= len(self.collected_waypoints):
            self._stop_following_vehicle()
            return
        
        # Get vehicle state
        following_transform = self.following_vehicle.get_transform()
        following_location = following_transform.location
        following_velocity = self.following_vehicle.get_velocity()
        following_speed = 3.6 * math.sqrt(
            following_velocity.x**2 + following_velocity.y**2 + following_velocity.z**2
        )
        
        # Check speed compliance
        self.visual_detector.check_speed_compliance(following_speed)
        
        # Determine target speed
        target_speed = self._calculate_target_speed(detections, following_speed)
        
        # Check for traffic lights
        should_stop = self.visual_detector.should_stop_for_traffic_light()
        should_slow = self.visual_detector.should_slow_for_traffic_light()
        
        # Get waypoints
        target_waypoint = self.collected_waypoints[self.following_waypoint_index]
        target_location = target_waypoint.location
        distance_to_waypoint = following_location.distance(target_location)
        
        # Check waypoint reached
        if distance_to_waypoint < self.waypoint_reached_threshold:
            self.following_waypoint_index += 1
            if self.following_waypoint_index >= len(self.collected_waypoints):
                return
        
        # Look ahead for smoother following
        lookahead_index = min(
            self.following_waypoint_index + 2,
            len(self.collected_waypoints) - 1
        )
        lookahead_waypoint = self.collected_waypoints[lookahead_index]
        
        # Calculate steering
        steering_angle = self._calculate_steering_angle(
            self.following_vehicle, lookahead_waypoint
        )
        
        # Create control
        control = carla.VehicleControl()
        
        # Handle traffic lights
        if should_stop:
            control.throttle = 0.0
            control.brake = 1.0
            control.steer = 0.0
            self.is_stopped_at_light = True
            logging.debug("Following vehicle stopping for red light")
        elif should_slow:
            if following_speed > 20:
                control.throttle = 0.0
                control.brake = 0.5
            else:
                control.throttle = 0.2
                control.brake = 0.0
            control.steer = max(-1.0, min(1.0, steering_angle / 45.0))
        else:
            # Normal driving
            self.is_stopped_at_light = False
            
            # Adjust target speed for curves
            if abs(steering_angle) > 30:
                target_speed = min(target_speed, 20.0)
            elif distance_to_waypoint > 20:
                target_speed = min(target_speed, 50.0)
            
            # Speed control
            if following_speed < target_speed:
                control.throttle = min(0.7, 0.3 + (target_speed - following_speed) * 0.02)
                control.brake = 0.0
            else:
                control.throttle = 0.0
                control.brake = min(0.8, (following_speed - target_speed) * 0.05)
            
            control.steer = max(-1.0, min(1.0, steering_angle / 45.0))
        
        # Apply control
        control.hand_brake = False
        control.reverse = False
        control.manual_gear_shift = False
        self.following_vehicle.apply_control(control)
    
    def _calculate_target_speed(self, detections, current_speed):
        """Calculate target speed based on traffic rules"""
        base_speed = self.base_target_speed
        
        # Apply speed limit if detected
        if self.current_speed_limit:
            base_speed = min(base_speed, self.current_speed_limit)
        
        # Get recommended speed from detector
        recommended = self.visual_detector.get_recommended_speed(current_speed)
        
        return min(base_speed, recommended)
    
    def _check_traffic_compliance(self):
        """Check overall traffic compliance"""
        all_detections = self.visual_detector.get_comprehensive_detections()
        speed_ok = all_detections['compliance']['speed']
        light_ok = all_detections['compliance']['traffic_light']
        return speed_ok and light_ok
    
    def _collect_waypoints_from_lead(self):
        """Collect waypoints from lead vehicle path"""
        current_time = self.lead_vehicle.get_world().get_snapshot().timestamp.elapsed_seconds
        
        # Try to detect lead vehicle
        detected, target_position, confidence = self.visual_detector.detect_target_vehicle()
        
        if detected and confidence > 0.3:
            self.last_detection_time = current_time
            self.initial_detection_made = True
            
            lead_position = self.lead_vehicle.get_transform().location
            
            should_collect = False
            if self.last_collected_position is None:
                should_collect = True
            else:
                distance_from_last = lead_position.distance(self.last_collected_position)
                if distance_from_last >= self.min_waypoint_distance:
                    should_collect = True
            
            if should_collect:
                waypoint_transform = carla.Transform(
                    carla.Location(x=lead_position.x, y=lead_position.y, z=lead_position.z),
                    self.lead_vehicle.get_transform().rotation
                )
                
                self.collected_waypoints.append(waypoint_transform)
                self.last_collected_position = lead_position
    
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
        """Calculate steering angle to reach target"""
        try:
            vehicle_transform = vehicle.get_transform()
            vehicle_forward = vehicle_transform.get_forward_vector()
            vehicle_location = vehicle_transform.location
            target_location = target_transform.location
            
            # Calculate vector to target
            target_vector = carla.Vector3D(
                target_location.x - vehicle_location.x,
                target_location.y - vehicle_location.y,
                0.0
            )
            
            # Calculate angle
            dot_product = (vehicle_forward.x * target_vector.x + 
                          vehicle_forward.y * target_vector.y)
            vehicle_mag = math.sqrt(vehicle_forward.x**2 + vehicle_forward.y**2)
            target_mag = math.sqrt(target_vector.x**2 + target_vector.y**2)
            
            if target_mag == 0:
                return 0.0
            
            angle = math.acos(max(-1.0, min(1.0, dot_product / (vehicle_mag * target_mag))))
            
            # Determine sign
            cross_product = (vehicle_forward.x * target_vector.y - 
                           vehicle_forward.y * target_vector.x)
            if cross_product < 0:
                angle = -angle
            
            return math.degrees(angle)
            
        except Exception as e:
            logging.warning(f"Error calculating steering angle: {e}")
            return 0.0
    
    def _is_waypoint_reached(self):
        """Check if current waypoint is reached"""
        if self.current_waypoint_index >= len(self.current_route):
            return False
        
        vehicle_location = self.lead_vehicle.get_transform().location
        target_location = self.current_route[self.current_waypoint_index][0].transform.location
        
        distance = math.sqrt(
            (target_location.x - vehicle_location.x)**2 +
            (target_location.y - vehicle_location.y)**2
        )
        
        return distance < 3.0
    
    def _log_enhanced_vehicle_status(self):
        """Log enhanced status including traffic compliance"""
        # Get speeds
        lead_velocity = self.lead_vehicle.get_velocity()
        lead_speed = 3.6 * math.sqrt(lead_velocity.x**2 + lead_velocity.y**2 + lead_velocity.z**2)
        
        following_velocity = self.following_vehicle.get_velocity()
        following_speed = 3.6 * math.sqrt(
            following_velocity.x**2 + following_velocity.y**2 + following_velocity.z**2
        )
        
        # Get distance
        lead_pos = self.lead_vehicle.get_transform().location
        following_pos = self.following_vehicle.get_transform().location
        actual_distance = lead_pos.distance(following_pos)
        
        # Get traffic info
        light_state = self.visual_detector.traffic_light_state or "None"
        speed_limit = self.current_speed_limit or "None"
        
        logging.info(
            f"Lead: {lead_speed:.1f}km/h, Following: {following_speed:.1f}km/h, "
            f"Distance: {actual_distance:.1f}m, Speed Limit: {speed_limit}, "
            f"Traffic Light: {light_state}"
        )
    
    def cleanup(self):
        """Clean up resources"""
        if hasattr(self, 'visual_detector'):
            self.visual_detector.cleanup()
        logging.info("Enhanced vehicle controller cleaned up")