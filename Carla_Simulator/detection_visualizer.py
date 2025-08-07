#!/usr/bin/env python

"""
Detection Visualizer for CARLA Autonomous Vehicle Following System
Provides comprehensive visual feedback for the object detection system
"""

import pygame
import numpy as np
import cv2
import math
import logging

class DetectionVisualizer:
    """
    Handles all visual feedback for the object detection system.
    Shows detection results, bounding boxes, confidence levels, and debug information.
    """
    
    def __init__(self, screen_width, screen_height):
        self.screen_width = screen_width
        self.screen_height = screen_height
        
        # UI Layout
        self.detection_panel_width = 320
        self.detection_panel_height = 240
        self.detection_panel_x = screen_width - self.detection_panel_width - 10
        self.detection_panel_y = 350
        
        # Colors
        self.colors = {
            'detected': (0, 255, 0),      # Green
            'lost': (255, 0, 0),          # Red
            'warning': (255, 255, 0),     # Yellow
            'info': (255, 255, 255),      # White
            'background': (0, 0, 0, 128), # Semi-transparent black
            'bbox_target': (0, 255, 0),   # Green for target vehicle
            'bbox_color': (255, 255, 0),  # Yellow for color detections
            'bbox_semantic': (0, 255, 255) # Cyan for semantic detections
        }
        
        # Font setup
        pygame.font.init()
        self.font_large = pygame.font.Font(None, 24)
        self.font_medium = pygame.font.Font(None, 18)
        self.font_small = pygame.font.Font(None, 14)
        
        # Detection history for visualization
        self.detection_history = []
        self.max_history_length = 100
        
        logging.info("Detection visualizer initialized")
        
    def update_detection_data(self, visual_detector):
        """Update visualization with latest detection data"""
        try:
            # Get latest detection results
            detected, target_pos, confidence = visual_detector.detect_target_vehicle()
            
            # Store detection data for visualization
            detection_data = {
                'detected': detected,
                'confidence': confidence,
                'target_position': target_pos,
                'rgb_image': visual_detector.latest_rgb_image,
                'semantic_image': visual_detector.latest_semantic_image,
                'timestamp': pygame.time.get_ticks()
            }
            
            # Update history
            self.detection_history.append(detection_data)
            if len(self.detection_history) > self.max_history_length:
                self.detection_history.pop(0)
                
        except Exception as e:
            logging.warning(f"Error updating detection visualization: {e}")
            
    def render_detection_overlay(self, display, visual_detector):
        """Render comprehensive detection overlay"""
        try:            
            # Detection history graph
            self._render_confidence_graph(display)
            

            
        except Exception as e:
            logging.warning(f"Error rendering detection overlay: {e}")
            
        
            
    def _render_confidence_graph(self, display):
        """Render confidence level over time as a graph"""
        if len(self.detection_history) < 2:
            return
            
        graph_width = 200
        graph_height = 60
        graph_x = self.screen_width - graph_width - 10
        graph_y = 10
        
        # Background
        pygame.draw.rect(display, (20, 20, 20), (graph_x, graph_y, graph_width, graph_height))
        pygame.draw.rect(display, (100, 100, 100), (graph_x, graph_y, graph_width, graph_height), 1)
        
        # Plot confidence over time
        points = []
        recent_history = self.detection_history[-50:]  # Last 50 detections
        
        for i, data in enumerate(recent_history):
            x = graph_x + (i / len(recent_history)) * graph_width
            y = graph_y + graph_height - (data.get('confidence', 0) * graph_height)
            points.append((x, y))
            
        if len(points) > 1:
            pygame.draw.lines(display, self.colors['detected'], False, points, 2)
            
        # Graph label
        label_surface = self.font_small.render("Confidence History", True, self.colors['info'])
        display.blit(label_surface, (graph_x, graph_y + graph_height + 5))
            
    def _calculate_detection_rate(self):
        """Calculate detection success rate over recent history"""
        if not self.detection_history:
            return 0.0
            
        recent_detections = self.detection_history[-20:]  # Last 20 frames
        successful = sum(1 for d in recent_detections if d.get('detected', False))
        return (successful / len(recent_detections)) * 100
        
    def _estimate_display_distance(self, confidence):
        """Estimate distance for display purposes"""
        # Simple estimation based on confidence (for display only)
        return max(5.0, 25.0 - confidence * 15.0)