#!/usr/bin/env python

"""
Standalone demo for testing traffic sign and light detection in CARLA
Can be run independently to verify the detection system works
"""

import carla
import cv2
import numpy as np
import pygame
import time
import sys
import os

# Add CARLA to path
sys.path.append("C:\CARLA_0.9.13\WindowsNoEditor\PythonAPI\carla")

from traffic_detection_module import TrafficSignAndLightDetector, TrafficDetectionVisualizer

class TrafficDetectionDemo:
    """
    Simple demo to test traffic detection without the full following system
    """
    
    def __init__(self, host='127.0.0.1', port=2000, traffic_model_path="yolov5/best.pt"):
        self.host = host
        self.port = port
        self.traffic_model_path = traffic_model_path
        
        # CARLA components
        self.client = None
        self.world = None
        self.vehicle = None
        self.camera = None
        
        # Detection system
        self.traffic_detector = None
        self.traffic_visualizer = None
        
        # Display
        self.display_width = 1280
        self.display_height = 720
        self.display = None
        self.clock = None
        self.font = None
        
        # Camera data
        self.latest_image = None
        self.camera_data = {'image': None, 'surface': None}
    
    def initialize(self):
        """Initialize CARLA and spawn demo vehicle with camera"""
        try:
            # Connect to CARLA
            print(f"Connecting to CARLA server at {self.host}:{self.port}")
            self.client = carla.Client(self.host, self.port)
            self.client.set_timeout(10.0)
            
            # Load world
            print("Loading Town01...")
            self.world = self.client.load_world('Town01')
            
            # Initialize pygame
            pygame.init()
            pygame.font.init()
            self.display = pygame.display.set_mode(
                (self.display_width, self.display_height),
                pygame.HWSURFACE | pygame.DOUBLEBUF
            )
            pygame.display.set_caption("CARLA Traffic Detection Demo")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.Font(None, 20)
            
            # Spawn vehicle
            self._spawn_vehicle()
            
            # Setup camera
            self._setup_camera()
            
            # Initialize detection system
            print("Initializing traffic detection system...")
            self.traffic_detector = TrafficSignAndLightDetector(
                self.world,
                model_path=self.traffic_model_path,
                conf_threshold=0.5,
                device='cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'
            )
            
            self.traffic_visualizer = TrafficDetectionVisualizer(
                self.display_width, self.display_height
            )
            
            print("Demo initialized successfully!")
            return True
            
        except Exception as e:
            print(f"Initialization failed: {e}")
            return False
    
    def _spawn_vehicle(self):
        """Spawn a vehicle for the demo"""
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = blueprint_library.find('vehicle.tesla.model3')
        
        # Set a bright color for visibility
        if vehicle_bp.has_attribute('color'):
            vehicle_bp.set_attribute('color', '0,101,189')  # Blue
        
        # Get spawn point
        spawn_points = self.world.get_map().get_spawn_points()
        if spawn_points:
            spawn_point = spawn_points[0]
            self.vehicle = self.world.spawn_actor(vehicle_bp, spawn_point)
            
            # Enable autopilot
            self.vehicle.set_autopilot(True)
            print(f"Spawned vehicle: {self.vehicle.type_id}")
        else:
            raise RuntimeError("No spawn points available")
    
    def _setup_camera(self):
        """Setup RGB camera for detection"""
        camera_bp = self.world.get_blueprint_library().find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x', str(self.display_width))
        camera_bp.set_attribute('image_size_y', str(self.display_height))
        camera_bp.set_attribute('fov', '90')
        
        # Camera position (front of vehicle, elevated)
        camera_transform = carla.Transform(
            carla.Location(x=2.0, z=1.5),
            carla.Rotation(pitch=-5.0)
        )
        
        # Spawn and attach camera
        self.camera = self.world.spawn_actor(
            camera_bp, camera_transform, attach_to=self.vehicle
        )
        
        # Setup callback
        self.camera.listen(self._camera_callback)
        print("Camera setup complete")
    
    def _camera_callback(self, image):
        """Process camera images"""
        try:
            # Convert to numpy array
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            array = np.reshape(array, (image.height, image.width, 4))  # RGBA
            
            # Convert to BGR for OpenCV
            bgr_image = array[:, :, [2,1,0]]  # Remove alpha
            self.latest_image = bgr_image
            
            # Convert to pygame surface
            rgb_image = array[:, :, [0,1,2]]  # RGB for pygame
            surface = pygame.surfarray.make_surface(rgb_image.swapaxes(0, 1))
            self.camera_data['surface'] = surface
            
            # Process for traffic detection
            if self.traffic_detector is not None:
                self.traffic_detector.process_image(bgr_image)
            
        except Exception as e:
            print(f"Camera callback error: {e}")
    
    def run(self):
        """Main demo loop"""
        if not self.initialize():
            return
        
        print("\nDemo Controls:")
        print("  ESC or Q: Quit")
        print("  Space: Toggle autopilot")
        print("  Arrow keys: Manual control")
        print("\nDriving around to detect traffic signs and lights...")
        
        running = True
        autopilot = True
        manual_control = carla.VehicleControl()
        
        try:
            while running:
                self.clock.tick(30)  # 30 FPS limit
                
                # Handle events
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE or event.key == pygame.K_q:
                            running = False
                        elif event.key == pygame.K_SPACE:
                            autopilot = not autopilot
                            self.vehicle.set_autopilot(autopilot)
                            print(f"Autopilot: {'ON' if autopilot else 'OFF'}")
                
                # Manual control
                if not autopilot:
                    keys = pygame.key.get_pressed()
                    manual_control.throttle = 1.0 if keys[pygame.K_UP] else 0.0
                    manual_control.brake = 1.0 if keys[pygame.K_DOWN] else 0.0
                    manual_control.steer = -0.5 if keys[pygame.K_LEFT] else (0.5 if keys[pygame.K_RIGHT] else 0.0)
                    self.vehicle.apply_control(manual_control)
                
                # Clear display
                self.display.fill((0, 0, 0))
                
                # Render camera view with detections
                if self.latest_image is not None:
                    # Get image with detection overlays
                    detection_image = self.traffic_detector.draw_detections(self.latest_image)
                    
                    # Convert to pygame and display
                    detection_surface = pygame.surfarray.make_surface(
                        detection_image.swapaxes(0, 1)
                    )
                    self.display.blit(detection_surface, (0, 0))
                
                # Render detection visualizer overlay
                self.traffic_visualizer.render_traffic_overlay(self.display, self.traffic_detector)
                
                # Render additional info
                self._render_info()
                
                # Update display
                pygame.display.flip()
                
                # Print detections to console
                self._log_detections()
                
        except KeyboardInterrupt:
            print("\nDemo interrupted by user")
        except Exception as e:
            print(f"Demo error: {e}")
        finally:
            self.cleanup()
    
    def _render_info(self):
        """Render additional information on screen"""
        info_x = self.display_width - 300
        info_y = 10
        
        # Get vehicle info
        velocity = self.vehicle.get_velocity()
        speed = 3.6 * ((velocity.x**2 + velocity.y**2 + velocity.z**2)**0.5)
        
        # Get detection info
        detections = self.traffic_detector.get_latest_detections()
        
        # Create info lines
        info_lines = [
            f"Vehicle Speed: {speed:.1f} km/h",
            f"Autopilot: {'ON' if self.vehicle.get_control().manual_gear_shift else 'ON'}",
            "",
            "Detection Status:",
            f"Speed Limit: {detections['speed_limit'] or 'None'} km/h",
            f"Traffic Light: {detections['light_state'] or 'None'}",
            f"Signs Detected: {len(detections['traffic_signs'])}",
            f"Lights Detected: {len(detections['traffic_lights'])}",
            "",
            "Controls:",
            "Space: Toggle autopilot",
            "ESC/Q: Quit"
        ]
        
        # Render background
        panel_height = len(info_lines) * 20 + 20
        panel_surface = pygame.Surface((280, panel_height))
        panel_surface.set_alpha(200)
        panel_surface.fill((20, 20, 20))
        self.display.blit(panel_surface, (info_x, info_y))
        
        # Render text
        for i, line in enumerate(info_lines):
            color = (255, 255, 255)
            if "Speed Limit:" in line and detections['speed_limit']:
                color = (255, 255, 0)
            elif "Traffic Light:" in line and detections['light_state']:
                if detections['light_state'] == 'red':
                    color = (255, 0, 0)
                elif detections['light_state'] == 'yellow':
                    color = (255, 255, 0)
                elif detections['light_state'] == 'green':
                    color = (0, 255, 0)
            
            text_surface = self.font.render(line, True, color)
            self.display.blit(text_surface, (info_x + 10, info_y + 10 + i * 20))
    
    def _log_detections(self):
        """Log detection results to console"""
        detections = self.traffic_detector.get_latest_detections()
        
        # Log new speed limit detections
        if detections['speed_limit'] and hasattr(self, '_last_speed_limit'):
            if detections['speed_limit'] != self._last_speed_limit:
                print(f"\n[DETECTION] Speed Limit: {detections['speed_limit']} km/h")
        self._last_speed_limit = detections.get('speed_limit')
        
        # Log traffic light changes
        if detections['light_state'] and hasattr(self, '_last_light_state'):
            if detections['light_state'] != self._last_light_state:
                print(f"\n[DETECTION] Traffic Light: {detections['light_state'].upper()}")
        self._last_light_state = detections.get('light_state')
        
        # Log specific sign detections
        for sign in detections['traffic_signs']:
            if not hasattr(self, '_logged_signs'):
                self._logged_signs = set()
            
            sign_key = f"{sign['name']}_{sign['bbox'][0]}_{sign['bbox'][1]}"
            if sign_key not in self._logged_signs:
                print(f"\n[SIGN] {sign['name']} (confidence: {sign['confidence']:.2f})")
                self._logged_signs.add(sign_key)
    
    def cleanup(self):
        """Clean up CARLA actors and pygame"""
        print("\nCleaning up...")
        
        # Destroy camera
        if self.camera:
            self.camera.stop()
            self.camera.destroy()
        
        # Destroy vehicle
        if self.vehicle:
            self.vehicle.destroy()
        
        # Quit pygame
        pygame.quit()
        
        print("Demo cleanup complete")


def main():
    """Main entry point for the demo"""
    import argparse
    
    parser = argparse.ArgumentParser(description='CARLA Traffic Detection Demo')
    parser.add_argument('--host', default='127.0.0.1', help='CARLA server host')
    parser.add_argument('--port', type=int, default=2000, help='CARLA server port')
    parser.add_argument('--model', default=None, help='Path to YOLOv5 traffic sign model')
    
    args = parser.parse_args()
    
    # Check if model file exists
    if args.model and not os.path.exists(args.model):
        print(f"Warning: Model file not found at {args.model}")
        print("Continuing without traffic sign detection (traffic lights only)")
        args.model = None
    
    # Run demo
    demo = TrafficDetectionDemo(
        host=args.host,
        port=args.port,
        traffic_model_path=args.model
    )
    
    demo.run()


if __name__ == '__main__':
    main()