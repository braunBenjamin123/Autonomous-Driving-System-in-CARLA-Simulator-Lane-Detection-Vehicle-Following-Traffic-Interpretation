#!/usr/bin/env python

"""
Object Detection System for CARLA Autonomous Vehicle Following
Implements visual detection of the lead vehicle using color-based detection
and semantic segmentation for realistic autonomous vehicle perception.
"""

import carla
import numpy as np
import cv2
import math
import logging
from collections import deque

class VisualVehicleDetector:
    """
    Detects and tracks the lead vehicle using computer vision techniques.
    Uses color detection (red car) and semantic segmentation to identify target vehicle.
    """
    
    def __init__(self, world, following_vehicle, target_color=(255, 0, 0)):
        self.world = world
        self.following_vehicle = following_vehicle
        self.target_color = target_color  # RGB color to detect (red by default)
        
        # Detection parameters
        self.color_tolerance = 70  # Color detection tolerance
        self.min_detection_area = 100  # Minimum pixel area for valid detection
        self.max_detection_distance = 50.0  # Maximum detection range in meters
        
        # Tracking history for smoothing
        self.detection_history = deque(maxlen=10)
        self.last_known_position = None
        self.confidence_threshold = 0.4
        
        # Camera setup for detection
        self.rgb_camera = None
        self.semantic_camera = None
        self.latest_rgb_image = None
        self.latest_semantic_image = None
        
        self._setup_detection_cameras()
        
        logging.info("Visual vehicle detector initialized")
        
    def _setup_detection_cameras(self):
        """Setup cameras for object detection"""
        blueprint_library = self.world.get_blueprint_library()
        
        # RGB Camera for color detection
        rgb_bp = blueprint_library.find('sensor.camera.rgb')
        rgb_bp.set_attribute('image_size_x', '640')
        rgb_bp.set_attribute('image_size_y', '480')
        rgb_bp.set_attribute('fov', '90')
        
        # Semantic Segmentation Camera for vehicle identification
        semantic_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
        semantic_bp.set_attribute('image_size_x', '640')
        semantic_bp.set_attribute('image_size_y', '480')
        semantic_bp.set_attribute('fov', '90')
        
        # Camera positioning (front of following vehicle)
        camera_transform = carla.Transform(
            carla.Location(x=2.0, z=1.5),  # Front bumper, elevated
            carla.Rotation(pitch=0)
        )
        
        # Spawn cameras
        self.rgb_camera = self.world.spawn_actor(
            rgb_bp, camera_transform, attach_to=self.following_vehicle
        )
        self.semantic_camera = self.world.spawn_actor(
            semantic_bp, camera_transform, attach_to=self.following_vehicle
        )
        
        # Setup camera callbacks
        self.rgb_camera.listen(lambda image: self._rgb_callback(image))
        self.semantic_camera.listen(lambda image: self._semantic_callback(image))
        
    def _rgb_callback(self, image):
        """Process RGB camera data for color detection"""
        try:
            # Convert CARLA image to numpy array
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))  # RGBA
            self.latest_rgb_image = array[:, :, [2,1,0]]  # Remove alpha channel
        except Exception as e:
            logging.warning(f"Error processing RGB image: {e}")
            
    def _semantic_callback(self, image):
        """Process semantic segmentation data for vehicle identification"""
        try:
            # Convert semantic image
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))
            self.latest_semantic_image = array[:, :, 2]  # Red channel contains semantic labels
        except Exception as e:
            logging.warning(f"Error processing semantic image: {e}")
            
    def detect_target_vehicle(self):
        """
        Detect the target vehicle using visual analysis.
        
        Returns:
            tuple: (success, world_position, confidence) or (False, None, 0.0)
        """
        if self.latest_rgb_image is None or self.latest_semantic_image is None:
            return False, None, 0.0
            
        try:
            # Step 1: Color-based detection
            color_detections = self._detect_by_color()
            
            # Step 2: Semantic segmentation filtering
            vehicle_regions = self._filter_vehicles_by_semantics()
            
            # Step 3: Combine detections
            target_detection = self._combine_detections(color_detections, vehicle_regions)
            
            if target_detection is not None:
                # Convert pixel coordinates to world position
                world_pos, confidence = self._pixel_to_world_position(target_detection)
                
                # Update tracking history
                self._update_tracking_history(world_pos, confidence)
                
                return True, world_pos, confidence
            else:
                return False, None, 0.0
                
        except Exception as e:
            logging.warning(f"Error in target vehicle detection: {e}")
            return False, None, 0.0
            
    def _detect_by_color(self):
        """Detect red-colored regions in the RGB image"""
        if self.latest_rgb_image is None:
            return []
            
        # Convert BGR to HSV for better color detection
        hsv = cv2.cvtColor(self.latest_rgb_image, cv2.COLOR_RGB2HSV)
        
        # Define range for red color (handling red wrap-around in HSV)
        lower_red1 = np.array([0, 120, 70])
        upper_red1 = np.array([10, 255, 255])
        lower_red2 = np.array([170, 120, 70])
        upper_red2 = np.array([180, 255, 255])
        
        # Create masks for red color ranges
        mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
        mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
        red_mask = mask1 + mask2
        
        # Find contours of red regions
        contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area
        valid_detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_detection_area:
                # Get bounding box
                x, y, w, h = cv2.boundingRect(contour)
                center_x = x + w // 2
                center_y = y + h // 2
                
                valid_detections.append({
                    'center': (center_x, center_y),
                    'bbox': (x, y, w, h),
                    'area': area,
                    'type': 'color'
                })
                
        return valid_detections
        
    def _filter_vehicles_by_semantics(self):
        """Filter detected regions to only include vehicles using semantic segmentation"""
        if self.latest_semantic_image is None:
            return []
            
        # CARLA semantic labels: 10 = Vehicle
        vehicle_mask = (self.latest_semantic_image == 10)
        
        # Find connected components (separate vehicles)
        contours, _ = cv2.findContours(
            vehicle_mask.astype(np.uint8), 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        vehicle_regions = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_detection_area:
                x, y, w, h = cv2.boundingRect(contour)
                center_x = x + w // 2
                center_y = y + h // 2
                
                vehicle_regions.append({
                    'center': (center_x, center_y),
                    'bbox': (x, y, w, h),
                    'area': area,
                    'type': 'semantic'
                })
                
        return vehicle_regions
        
    def _combine_detections(self, color_detections, vehicle_regions):
        """Combine color and semantic detections to find target vehicle"""
        if not color_detections or not vehicle_regions:
            return None
            
        best_match = None
        best_score = 0
        
        # Find overlapping detections
        for color_det in color_detections:
            for vehicle_region in vehicle_regions:
                # Calculate overlap between detections
                overlap_score = self._calculate_overlap(
                    color_det['bbox'], vehicle_region['bbox']
                )
                
                if overlap_score > 0.3:  # Minimum overlap threshold
                    # Combined confidence based on overlap and area
                    confidence = overlap_score * min(1.0, color_det['area'] / 1000.0)
                    
                    if confidence > best_score:
                        best_score = confidence
                        best_match = {
                            'center': color_det['center'],
                            'bbox': color_det['bbox'],
                            'confidence': confidence,
                            'area': color_det['area']
                        }
                        
        return best_match
        
    def _calculate_overlap(self, bbox1, bbox2):
        """Calculate intersection over union (IoU) for two bounding boxes"""
        x1_1, y1_1, w1, h1 = bbox1
        x2_1, y2_1 = x1_1 + w1, y1_1 + h1
        
        x1_2, y1_2, w2, h2 = bbox2
        x2_2, y2_2 = x1_2 + w2, y1_2 + h2
        
        # Calculate intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i <= x1_i or y2_i <= y1_i:
            return 0.0
            
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        union = (w1 * h1) + (w2 * h2) - intersection
        
        return intersection / union if union > 0 else 0.0
        
    def _pixel_to_world_position(self, detection):
        """Convert pixel coordinates to world position estimate"""
        center_x, center_y = detection['center']
        
        # Get camera parameters
        image_width = 640
        image_height = 480
        fov = 90  # degrees
        
        # Convert pixel to normalized coordinates (-1 to 1)
        norm_x = (center_x - image_width / 2) / (image_width / 2)
        norm_y = (center_y - image_height / 2) / (image_height / 2)
        
        # Estimate distance based on detection size (larger = closer)
        # This is a rough approximation - in real systems you'd use depth estimation
        estimated_distance = max(5.0, 50.0 - (detection['area'] / 100.0))
        estimated_distance = min(estimated_distance, self.max_detection_distance)
        
        # Calculate world position relative to following vehicle
        following_transform = self.following_vehicle.get_transform()
        
        # Convert camera angle to world coordinates
        angle_horizontal = math.radians(norm_x * fov / 2)
        angle_vertical = math.radians(norm_y * fov / 2)
        
        # Calculate relative position
        forward = following_transform.get_forward_vector()
        right = following_transform.get_right_vector()
        
        # Estimate target position
        target_x = following_transform.location.x + estimated_distance * forward.x + \
                  estimated_distance * math.tan(angle_horizontal) * right.x
        target_y = following_transform.location.y + estimated_distance * forward.y + \
                  estimated_distance * math.tan(angle_horizontal) * right.y
        target_z = following_transform.location.z + estimated_distance * math.tan(angle_vertical)
        
        target_position = carla.Location(x=target_x, y=target_y, z=target_z)
        
        # Confidence based on detection quality
        confidence = min(1.0, detection['confidence'] * (detection['area'] / 1000.0))
        
        return target_position, confidence
        
    def _update_tracking_history(self, position, confidence):
        """Update tracking history for smoothing"""
        self.detection_history.append({
            'position': position,
            'confidence': confidence,
            'timestamp': self.world.get_snapshot().timestamp.elapsed_seconds
        })
        
        self.last_known_position = position
        
    def get_smoothed_target_position(self):
        """Get smoothed target position based on recent detections"""
        if not self.detection_history:
            return None
            
        # Weight recent detections more heavily
        total_weight = 0
        weighted_x = 0
        weighted_y = 0
        weighted_z = 0
        
        for i, detection in enumerate(self.detection_history):
            # More recent detections get higher weight
            age_weight = (i + 1) / len(self.detection_history)
            confidence_weight = detection['confidence']
            weight = age_weight * confidence_weight
            
            total_weight += weight
            weighted_x += detection['position'].x * weight
            weighted_y += detection['position'].y * weight
            weighted_z += detection['position'].z * weight
            
        if total_weight > 0:
            smoothed_position = carla.Location(
                x=weighted_x / total_weight,
                y=weighted_y / total_weight,
                z=weighted_z / total_weight
            )
            return smoothed_position
        else:
            return self.last_known_position
            
    def is_target_detected(self):
        """Check if target vehicle is currently detected with sufficient confidence"""
        if not self.detection_history:
            return False
            
        recent_detections = list(self.detection_history)[-3:]  # Last 3 detections
        avg_confidence = sum(d['confidence'] for d in recent_detections) / len(recent_detections)
        
        return avg_confidence > self.confidence_threshold
        
    def cleanup(self):
        """Clean up detection cameras"""
        if self.rgb_camera:
            self.rgb_camera.destroy()
        if self.semantic_camera:
            self.semantic_camera.destroy()
            
        logging.info("Visual detector cleaned up")