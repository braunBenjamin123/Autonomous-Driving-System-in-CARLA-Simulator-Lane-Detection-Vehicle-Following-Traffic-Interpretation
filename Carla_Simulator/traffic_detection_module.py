#!/usr/bin/env python

"""
Traffic Sign and Light Detection Module for CARLA Autonomous Vehicle Following System
Integrates traffic sign recognition and traffic light detection with the existing system
"""

import carla
import cv2
import numpy as np
import torch
import logging
import time
from collections import deque
import warnings
import threading
import math

class TrafficSignAndLightDetector:
    """
    Combined traffic sign and traffic light detector for CARLA
    Integrates with existing camera system and provides visualization
    """
    
    def __init__(self, world, model_path="yolov5/best.pt", conf_threshold=0.5, device='cpu'):
        self.world = world
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.device = device
        
        # Detection results
        self.latest_traffic_signs = []
        self.latest_traffic_lights = []
        self.current_speed_limit = None
        self.current_traffic_light_state = None
        self.detection_lock = threading.Lock()
        
        # Performance optimization
        self.frame_skip = 3
        self.frame_counter = 0
        self.last_detection_time = 0
        self.min_detection_interval = 0.1  # 10 FPS max
        
        # Initialize traffic sign model if path provided
        self._initialize_sign_model()

        #if model_path:
           # self._initialize_sign_model()
        
        # Traffic light detection parameters
        self.light_detection_enabled = True

        
        # History for smoothing
        self.sign_history = deque(maxlen=5)
        self.light_history = deque(maxlen=10)
        
        logging.info("Traffic sign and light detector initialized")
    
    def _initialize_sign_model(self):
        """Initialize YOLOv5 model for traffic sign detection"""
        try:
            warnings.filterwarnings("ignore")
            self.sign_model = torch.hub.load('ultralytics/yolov5', 'custom', 
                                           path="yolov5/best.pt", device=self.device, verbose=False)
            self.sign_model.conf = self.conf_threshold
            logging.info("Traffic sign model loaded successfully")
        except Exception as e:
            logging.error(f"Failed to load traffic sign model: {e}")
            self.sign_model = None
    
    def process_image(self, image):
        """
        Process image for both traffic signs and traffic lights
        """
        if image is None or image.size == 0:
            return
        
        # Frame skipping for performance
        self.frame_counter += 1
        if self.frame_counter % self.frame_skip != 0:
            return
        
        # Rate limiting
        current_time = time.time()
        if current_time - self.last_detection_time < self.min_detection_interval:
            return
        
        self.last_detection_time = current_time
        
        # Run detections in parallel
        sign_thread = threading.Thread(target=self._detect_traffic_signs, args=(image,))
        light_thread = threading.Thread(target=self._detect_traffic_lights, args=(image,))
        
        sign_thread.start()
        light_thread.start()
        
        sign_thread.join(timeout=0.5)
        light_thread.join(timeout=0.5)
    
    def _detect_traffic_signs(self, image):
        """Detect traffic signs using YOLOv5 model"""
        if self.sign_model is None:
            return
        
        try:
            # Resize for faster processing
            h, w = image.shape[:2]
            resize_dim = (416, 416)
            image_resized = cv2.resize(image, resize_dim)
            rgb_image = cv2.cvtColor(image_resized, cv2.COLOR_BGR2RGB)
            
            # Run inference
            with torch.no_grad():
                results = self.sign_model(rgb_image)
            
            # Extract detections
            detections = []
            for *bbox, conf, cls in results.xyxy[0].cpu().numpy():
                if conf >= self.conf_threshold:
                    # Scale bbox back to original size
                    scale_x = w / resize_dim[0]
                    scale_y = h / resize_dim[1]
                    
                    detection = {
                        'name': self.sign_model.names[int(cls)],
                        'confidence': float(conf),
                        'bbox': [int(bbox[0] * scale_x), int(bbox[1] * scale_y),
                                int(bbox[2] * scale_x), int(bbox[3] * scale_y)],
                        'type': 'traffic_sign'
                    }
                    detections.append(detection)
            
            # Update detections thread-safely
            with self.detection_lock:
                self.latest_traffic_signs = detections
                self._update_speed_limit(detections)
            
            # Add to history for smoothing
            self.sign_history.append(detections)
            
        except Exception as e:
            logging.warning(f"Traffic sign detection error: {e}")
    
    def _detect_traffic_lights(self, image):
        """Detect traffic lights using color-based detection and CARLA API"""
        try:
    
            
            
            # Combine detections
            all_detections = []
            
            # Update detections thread-safely
            with self.detection_lock:
                self.latest_traffic_lights = all_detections
                self._update_traffic_light_state(all_detections)
            
            # Add to history
            self.light_history.append(all_detections)
            
        except Exception as e:
            logging.warning(f"Traffic light detection error: {e}")
    
    
    def _get_traffic_lights_from_world(self):
        """Get traffic light states from CARLA world"""
        detections = []
        
        try:
            # Get all traffic lights in the world
            traffic_lights = self.world.get_actors().filter('traffic.traffic_light')
            
            for light in traffic_lights:
                # Get light state
                state = light.get_state()
                
                # Convert state to color
                if state == carla.TrafficLightState.Red:
                    color = 'red'
                elif state == carla.TrafficLightState.Yellow:
                    color = 'yellow'
                elif state == carla.TrafficLightState.Green:
                    color = 'green'
                else:
                    continue
                
                # Get light location
                location = light.get_location()
                
                detection = {
                    'color': color,
                    'confidence': 1.0,  # CARLA data is accurate
                    'location': location,
                    'type': 'traffic_light',
                    'source': 'carla_api',
                    'carla_id': light.id
                }
                detections.append(detection)
            
            return detections
            
        except Exception as e:
            logging.debug(f"CARLA traffic light detection error: {e}")
            return []
    
    def _update_speed_limit(self, detections):
        """Extract speed limit from detected signs"""
        for detection in detections:
            name = detection['name'].lower()
            
            # Look for speed limit signs
            if 'speed' in name or 'limit' in name:
                # Extract number from sign name
                import re
                numbers = re.findall(r'\d+', detection['name'])
                if numbers:
                    speed = int(numbers[0])
                    if 20 <= speed <= 130:  # Reasonable speed limits
                        self.current_speed_limit = speed
                        logging.info(f"Speed limit detected: {speed} km/h")
    
    def _update_traffic_light_state(self, detections):
        """Update current traffic light state based on detections"""
        if not detections:
            return
        
        # Find the most confident/relevant detection
        best_detection = max(detections, key=lambda x: x['confidence'])
        
        if best_detection['confidence'] > 0.5:
            self.current_traffic_light_state = best_detection['color']
    
    def get_current_speed_limit(self):
        """Get the currently detected speed limit"""
        with self.detection_lock:
            return self.current_speed_limit
    
    def get_traffic_light_state(self):
        """Get the current traffic light state"""
        with self.detection_lock:
            return self.current_traffic_light_state
    
    def get_latest_detections(self):
        """Get all latest detections"""
        with self.detection_lock:
            return {
                'traffic_signs': self.latest_traffic_signs.copy(),
                'traffic_lights': self.latest_traffic_lights.copy(),
                'speed_limit': self.current_speed_limit,
                'light_state': self.current_traffic_light_state
            }
    
    def should_vehicle_stop(self):
        """Determine if vehicle should stop based on traffic lights"""
        with self.detection_lock:
            return self.current_traffic_light_state == 'red'
    
    def should_vehicle_slow_down(self):
        """Determine if vehicle should slow down"""
        with self.detection_lock:
            return self.current_traffic_light_state == 'yellow'
    
    def draw_detections(self, image):
        """Draw all detections on the image"""
        if image is None:
            return image
        
        result_image = image.copy()
        
        with self.detection_lock:
            # Draw traffic signs
            for sign in self.latest_traffic_signs:
                self._draw_traffic_sign(result_image, sign)
            
            # Draw traffic lights
            for light in self.latest_traffic_lights:
                if 'bbox' in light:  # Only draw if we have bbox (from color detection)
                    self._draw_traffic_light(result_image, light)
        
        return result_image
    
    def _draw_traffic_sign(self, image, detection):
        """Draw a traffic sign detection"""
        try:
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            name = detection['name']
            
            # Color based on sign type
            if 'speed' in name.lower():
                color = (0, 255, 255)  # Yellow for speed signs
            elif 'stop' in name.lower():
                color = (0, 0, 255)  # Red for stop signs
            else:
                color = (255, 0, 0)  # Blue for other signs
            
            # Draw bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{name}: {confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(image, (x1, y1 - label_size[1] - 4), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(image, label, (x1, y1 - 2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            
        except Exception as e:
            logging.debug(f"Error drawing traffic sign: {e}")
    
    def _draw_traffic_light(self, image, detection):
        """Draw a traffic light detection"""
        try:
            x1, y1, x2, y2 = detection['bbox']
            color_name = detection['color']
            confidence = detection['confidence']
            
            # Color mapping
            color_map = {
                'red': (0, 0, 255),
                'yellow': (0, 255, 255),
                'green': (0, 255, 0)
            }
            color = color_map.get(color_name, (255, 255, 255))
            
            # Draw filled circle to represent light
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            radius = min((x2 - x1) // 2, (y2 - y1) // 2)
            
            cv2.circle(image, (center_x, center_y), radius, color, -1)
            cv2.circle(image, (center_x, center_y), radius, (0, 0, 0), 2)
            
            # Draw label
            label = f"{color_name.upper()}: {confidence:.2f}"
            cv2.putText(image, label, (x1, y2 + 15), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
        except Exception as e:
            logging.debug(f"Error drawing traffic light: {e}")


class TrafficDetectionVisualizer:
    """
    Enhanced visualizer for traffic sign and light detections
    Integrates with existing detection_visualizer.py
    """
    
    def __init__(self, screen_width, screen_height):
        self.screen_width = screen_width
        self.screen_height = screen_height
        
        # Panel layout
        self.traffic_panel_x = 220
        self.traffic_panel_y = 515
        self.traffic_panel_width = 300
        self.traffic_panel_height = 200
        
        # Colors
        self.colors = {
            'panel_bg': (20, 20, 20),
            'red': (0, 0, 255),
            'yellow': (0, 255, 255),
            'green': (0, 255, 0),
            'white': (255, 255, 255),
            'warning': (255, 165, 0)
        }
        
        # Fonts
        import pygame
        pygame.font.init()
        self.font_large = pygame.font.Font(None, 24)
        self.font_medium = pygame.font.Font(None, 18)
        self.font_small = pygame.font.Font(None, 14)
    
    def render_traffic_overlay(self, display, traffic_detector):
        """Render traffic detection overlay"""
        try:
            detections = traffic_detector.get_latest_detections()
            
            # Create background panel
            import pygame
            panel_surface = pygame.Surface((self.traffic_panel_width, self.traffic_panel_height))
            panel_surface.set_alpha(200)
            panel_surface.fill(self.colors['panel_bg'])
            display.blit(panel_surface, (self.traffic_panel_x, self.traffic_panel_y))
            
            # Title
            title_surface = self.font_medium.render("Traffic Detection Status", True, self.colors['white'])
            display.blit(title_surface, (self.traffic_panel_x + 10, self.traffic_panel_y + 10))
            
            y_offset = 40
            
            # Traffic light status
            light_state = detections['light_state']
            if light_state:
                self._render_traffic_light_status(display, light_state, 
                                                 self.traffic_panel_x + 10, 
                                                 self.traffic_panel_y + y_offset)
                y_offset += 60
            
            # Speed limit
            speed_limit = detections['speed_limit']
            if speed_limit:
                self._render_speed_limit(display, speed_limit,
                                       self.traffic_panel_x + 10,
                                       self.traffic_panel_y + y_offset)
                y_offset += 50
            
            # Detection counts
            sign_count = len(detections['traffic_signs'])
            light_count = len(detections['traffic_lights'])
            
            count_text = f"Signs: {sign_count} | Lights: {light_count}"
            count_surface = self.font_small.render(count_text, True, self.colors['white'])
            display.blit(count_surface, (self.traffic_panel_x + 10, 
                                       self.traffic_panel_y + self.traffic_panel_height - 25))
            
        except Exception as e:
            logging.warning(f"Error rendering traffic overlay: {e}")
    
    def _render_traffic_light_status(self, display, state, x, y):
        """Render traffic light visualization"""
        import pygame
        
        # Draw traffic light box
        light_width = 30
        light_height = 80
        pygame.draw.rect(display, (50, 50, 50), (x, y, light_width, light_height))
        pygame.draw.rect(display, (100, 100, 100), (x, y, light_width, light_height), 2)
        
        # Draw lights
        light_positions = {
            'red': (x + light_width // 2, y + 15),
            'yellow': (x + light_width // 2, y + 40),
            'green': (x + light_width // 2, y + 65)
        }
        
        for color, pos in light_positions.items():
            if color == state:
                pygame.draw.circle(display, self.colors[color], pos, 10)
                pygame.draw.circle(display, (255, 255, 255), pos, 10, 2)
            else:
                pygame.draw.circle(display, (30, 30, 30), pos, 10)
                pygame.draw.circle(display, (50, 50, 50), pos, 10, 2)
        
        # Label
        label_text = f"Traffic Light: {state.upper()}"
        label_surface = self.font_medium.render(label_text, True, self.colors[state])
        display.blit(label_surface, (x + 40, y + 30))
    
    def _render_speed_limit(self, display, speed_limit, x, y):
        """Render speed limit sign"""
        import pygame
        
        # Draw speed limit sign (circular)
        sign_radius = 30
        center = (x + sign_radius, y + sign_radius)
        
        # White background
        pygame.draw.circle(display, (255, 255, 255), center, sign_radius)
        # Red border
        pygame.draw.circle(display, (255, 0, 0), center, sign_radius, 5)
        
        # Speed text
        speed_text = str(speed_limit)
        speed_surface = self.font_large.render(speed_text, True, (0, 0, 0))
        text_rect = speed_surface.get_rect(center=center)
        display.blit(speed_surface, text_rect)
        
        # Label
        label_text = f"Speed Limit: {speed_limit} km/h"
        label_surface = self.font_medium.render(label_text, True, self.colors['white'])
        display.blit(label_surface, (x + 70, y + 20))