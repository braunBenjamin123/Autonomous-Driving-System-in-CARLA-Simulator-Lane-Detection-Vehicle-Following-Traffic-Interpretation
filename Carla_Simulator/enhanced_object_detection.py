#!/usr/bin/env python

"""
Enhanced Object Detection System for CARLA Autonomous Vehicle Following
Combines vehicle detection with traffic sign and light recognition
"""

import carla
import numpy as np
import cv2
import math
import logging
from collections import deque
from object_detection import VisualVehicleDetector  # Import original detector
from traffic_detection_module import TrafficSignAndLightDetector

class EnhancedVisualDetector(VisualVehicleDetector):
    """
    Extended visual detector that includes traffic sign and light detection
    """
    
    def __init__(self, world, following_vehicle, target_color=(255, 0, 0), traffic_sign_model_path=None):
        # Initialize parent class
        super().__init__(world, following_vehicle, target_color)
        
        # Initialize traffic detection
        self.traffic_detector = TrafficSignAndLightDetector(
            world,
            model_path=traffic_sign_model_path,
            conf_threshold=0.5,
            device='cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'
        )
        
        # Enhanced detection results
        self.current_speed_limit = None
        self.traffic_light_state = None
        self.traffic_detections = {'signs': [], 'lights': []}
        
        # Compliance tracking
        self.speed_limit_compliance = True
        self.traffic_light_compliance = True
        
        logging.info("Enhanced visual detector with traffic detection initialized")
    
    def _rgb_callback(self, image):
        """Enhanced RGB callback that also processes traffic detections"""
        # Call parent callback
        super()._rgb_callback(image)
        
        # Process traffic detections
        if self.latest_rgb_image is not None:
            try:
                self.traffic_detector.process_image(self.latest_rgb_image)
                
                # Update traffic detection results
                detections = self.traffic_detector.get_latest_detections()
                self.traffic_detections = {
                    'signs': detections['traffic_signs'],
                    'lights': detections['traffic_lights']
                }
                self.current_speed_limit = detections['speed_limit']
                self.traffic_light_state = detections['light_state']
                
            except Exception as e:
                logging.debug(f"Traffic detection error in callback: {e}")
    
    def get_comprehensive_detections(self):
        """Get all detection results including traffic signs and lights"""
        # Get vehicle detection
        vehicle_detected, target_pos, confidence = self.detect_target_vehicle()
        
        return {
            'vehicle': {
                'detected': vehicle_detected,
                'position': target_pos,
                'confidence': confidence
            },
            'traffic_signs': self.traffic_detections['signs'],
            'traffic_lights': self.traffic_detections['lights'],
            'speed_limit': self.current_speed_limit,
            'traffic_light_state': self.traffic_light_state,
            'compliance': {
                'speed': self.speed_limit_compliance,
                'traffic_light': self.traffic_light_compliance
            }
        }
    
    def check_speed_compliance(self, current_speed_kmh):
        """Check if vehicle is complying with speed limit"""
        if self.current_speed_limit is not None:
            # Allow 10% tolerance
            self.speed_limit_compliance = current_speed_kmh <= self.current_speed_limit * 1.1
        return self.speed_limit_compliance
    
    def should_stop_for_traffic_light(self):
        """Determine if vehicle should stop for traffic light"""
        return self.traffic_detector.should_vehicle_stop()
    
    def should_slow_for_traffic_light(self):
        """Determine if vehicle should slow down for traffic light"""
        return self.traffic_detector.should_vehicle_slow_down()
    
    def get_recommended_speed(self, current_speed_kmh):
        """Get recommended speed based on traffic signs and lights"""
        recommended_speed = self.current_speed_limit if self.current_speed_limit else 50.0
        
        # Adjust for traffic lights
        if self.should_stop_for_traffic_light():
            recommended_speed = 0.0
        elif self.should_slow_for_traffic_light():
            recommended_speed = min(recommended_speed * 0.5, 20.0)
        
        return recommended_speed
    
    def get_enhanced_image_with_overlays(self):
        """Get camera image with all detection overlays"""
        if self.latest_rgb_image is None:
            return None
        
        # Start with base image
        result_image = self.latest_rgb_image.copy()
        
        # Add vehicle detection overlays (from parent class)
        result_image = self._add_vehicle_detection_overlays(result_image)
        
        # Add traffic detection overlays
        result_image = self.traffic_detector.draw_detections(result_image)
        

        
        return result_image
    
    def _add_vehicle_detection_overlays(self, image):
        """Add vehicle detection bounding boxes"""
        color_detections = self._detect_by_color()
        vehicle_regions = self._filter_vehicles_by_semantics()
        target_detection = self._combine_detections(color_detections, vehicle_regions)
        
        # Draw color detections (yellow boxes)
        for detection in color_detections:
            x, y, w, h = detection['bbox']
            cv2.rectangle(image, (x, y), (x + w, y + h), (255, 255, 0), 2)
        
        # Draw target detection (green box)
        if target_detection:
            x, y, w, h = target_detection['bbox']
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 3)
            cv2.putText(image, f"TARGET: {target_detection['confidence']:.2f}", 
                       (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return image
    
    
    def cleanup(self):
        """Enhanced cleanup including traffic detection resources"""
        # Cleanup parent resources
        super().cleanup()
        
        # No specific cleanup needed for traffic detector
        logging.info("Enhanced visual detector cleaned up")