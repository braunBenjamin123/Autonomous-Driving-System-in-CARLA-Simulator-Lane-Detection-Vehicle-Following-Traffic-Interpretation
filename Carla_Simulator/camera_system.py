#!/usr/bin/env python

"""
Camera System for CARLA Autonomous Vehicle Following System
Handles camera setup and image processing for visualization
"""
from lane_detection.openvino_lane_detector import OpenVINOLaneDetector
import carla
import cv2
import numpy as np
import pygame
import os
import logging
import queue
from lane_detect import get_lane_detection_image

image_queue = queue.Queue()

class CameraSystem:
    """
    Manages the camera system attached to the following vehicle.
    Provides RGB camera feed and saves images for analysis.
    """
    
    def __init__(self, world, vehicle, world_display, display, args, font):
        self.world = world
        self.vehicle = vehicle
        self.camera = None
        self.camera_data = {'image': None, 'surface': None}
       # self.image_queue = queue.Queue()

        self.world_display = world_display
        self.display = display
        self.args = args
        self.font = font
        self.lane_detector = OpenVINOLaneDetector()
        
        # Camera configuration
        self.camera_pos_z = 1.0
        self.camera_pos_x = 1.0
        self.image_width = 800
        self.image_height = 400
        
        # Ensure RGB_Cam directory exists
        os.makedirs('RGB_Cam', exist_ok=True)
        
    def setup_camera(self):
        """
        Setup and attach RGB camera to the vehicle.
        
        Returns:
            carla.Actor: The spawned camera actor
        """
        blueprint_library = self.world.get_blueprint_library()
        camera_bp = blueprint_library.find('sensor.camera.rgb')
        
        # Configure camera attributes
        camera_bp.set_attribute('image_size_x', str(self.image_width))
        camera_bp.set_attribute('image_size_y', str(self.image_height))
        camera_bp.set_attribute('fov', '90')  # Field of view
        
        # Set camera transform relative to vehicle
        camera_transform = carla.Transform(
            carla.Location(z=self.camera_pos_z, x=self.camera_pos_x + 0.5)
        )
        
        # Spawn camera attached to vehicle
        self.camera = self.world.spawn_actor(
            camera_bp, 
            camera_transform, 
            attach_to=self.vehicle
        )
        
        # Setup camera callback
        self.camera.listen(lambda image: self._camera_callback(image))
        
        logging.info(f"Camera system initialized: {self.image_width}x{self.image_height}")
        return self.camera
        
    def _camera_callback(self, image):
        """
        Camera callback function to process incoming images.
        
        Args:
            image: CARLA image object
        """
        try:
            # Convert raw data to numpy array
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))  # RGBA

            image_queue.put(image)
            
            # Store the image data
            self.camera_data['image'] = array
            
            # Convert RGBA to RGB for pygame surface
            rgb_image = array[:, :, [2,1,0]]  # Remove alpha channel
            
            # Create pygame surface (swap axes for correct orientation)
            self.camera_data['surface'] = pygame.surfarray.make_surface(
                rgb_image.swapaxes(0, 1)
            )


            #self.world_display.render(self.display)
            # Display RGB camera feed
         #   if self.camera_data['surface'] is not None:
            #    camera_view = pygame.transform.scale(self.camera_data['surface'], (554, 312))
             #   self.display.blit(camera_view, (self.args.width - 564, 10))
             #   rgb_label = self.font.render('RGB Kamera Front', True, (255, 255, 255))
                #self.display.blit(rgb_label, (self.args.width - 564, 322))



            # Save image to disk
           # self._save_image(image)
            
        except Exception as e:
            logging.error(f"Error in camera callback: {e}")
            
    def _save_image(self, image):
        """
        Save camera image to disk.
        
        Args:
            image: CARLA image object
        """
        try:
            filename = f"RGB_Cam/{image.frame:06d}.png"
            image.save_to_disk(filename)
            
            # Log every 100th frame to avoid spam
            if image.frame % 100 == 0:
                logging.debug(f"Saved camera image: {filename}")
                
        except Exception as e:
            logging.warning(f"Failed to save image: {e}")
            
    def get_camera_data(self):
        """
        Get the current camera data dictionary.
        
        Returns:
            dict: Dictionary containing 'image' and 'surface' data
        """
        return self.camera_data
        
    def get_latest_image(self):
        """
        Get the latest camera image as numpy array.
        
        Returns:
            np.ndarray: Latest camera image or None if no image available
        """
        return self.camera_data.get('image')
        
    def get_pygame_surface(self):
        """
        Get the latest camera image as pygame surface for display.
        
        Returns:
            pygame.Surface: Latest camera image surface or None
        """
        return self.camera_data.get('surface')
        
    def cleanup(self):
        """Clean up camera resources"""
        if self.camera is not None:
            try:
                self.camera.stop()
                self.camera.destroy()
                logging.info("Camera system cleaned up")
            except:
                pass  # Camera might already be destroyed
            finally:
                self.camera = None