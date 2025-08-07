#!/usr/bin/env python

# Copyright (c) 2019 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

from __future__ import print_function

from segmentation_models_pytorch.base import SegmentationModel

import tutorial_cheat_sheet as cs

# ==============================================================================
# -- find carla module ---------------------------------------------------------
# ==============================================================================

import glob
import os
import sys
sys.path.append("C:\CARLA_0.9.13\WindowsNoEditor\PythonAPI\carla")
from agents.navigation.global_route_planner import GlobalRoutePlanner # type: ignore

#First we need to check if we have a valid Carla distribution installed on our system

try:
    sys.path.append(glob.glob('../carla/dist/carla-*%d.%d-%s.egg' % (
        sys.version_info.major,
        sys.version_info.minor,
        'win-amd64' if os.name == 'nt' else 'linux-x86_64'))[0])
except IndexError:
    pass

# ==============================================================================
# -- imports -------------------------------------------------------------------
# ==============================================================================

import carla
from carla import ColorConverter as cc
import torch
import torchvision
import cv2
import argparse
import collections
import datetime
import logging
import math
import random
import re
import weakref
import subprocess
import time



try:
    import pygame
except ImportError:
    raise RuntimeError('cannot import pygame, make sure pygame package is installed')

try:
    import numpy as np
except ImportError:
    raise RuntimeError('cannot import numpy, make sure numpy package is installed')

# ==============================================================================
# -- Helper Functions ----------------------------------------------------------
# ==============================================================================

def get_angle(vehicle, waypoint):
    """
    Calculate the angle between vehicle's forward direction and the waypoint
    Returns angle in degrees (-180 to 180)
    """
    # Get vehicle transform
    vehicle_transform = vehicle.get_transform()
    vehicle_location = vehicle_transform.location
    vehicle_rotation = vehicle_transform.rotation

    # Calculate vehicle's forward vector
    yaw_rad = math.radians(vehicle_rotation.yaw)
    vehicle_forward = carla.Vector3D(
        math.cos(yaw_rad),
        math.sin(yaw_rad),
        0
    )

    # Calculate vector from vehicle to waypoint
    waypoint_location = waypoint.transform.location
    to_waypoint = carla.Vector3D(
        waypoint_location.x - vehicle_location.x,
        waypoint_location.y - vehicle_location.y,
        0
    )

    # Normalize vectors
    def normalize_2d(v):
        length = math.sqrt(v.x * v.x + v.y * v.y)
        if length < 1e-6:  # Avoid division by zero
            return carla.Vector3D(1, 0, 0)
        return carla.Vector3D(v.x / length, v.y / length, 0)

    v_forward = normalize_2d(vehicle_forward)
    v_to_waypoint = normalize_2d(to_waypoint)

    # Calculate angle using atan2 for better precision
    angle = math.atan2(
        v_forward.x * v_to_waypoint.y - v_forward.y * v_to_waypoint.x,  # Cross product (sin)
        v_forward.x * v_to_waypoint.x + v_forward.y * v_to_waypoint.y   # Dot product (cos)
    )
    
    # Convert to degrees
    angle_deg = math.degrees(angle)
    
    return angle_deg

def select_random_route(current_location, spawn_points, grp):
    '''
    Returns a random route for the car/vehicle
    out of the list of possible locations spawn_points
    where distance is longer than 50 waypoints
    '''
    if hasattr(current_location, 'transform'):
        point_a = current_location.transform.location
    elif hasattr(current_location, 'location'):
        point_a = current_location.location
    else:
        # If it's already a location
        point_a = current_location
    
    min_distance = 50  # Reduced from 100 for more route options
    route_list = []
    
    for spawn_point in spawn_points:
        cur_route = grp.trace_route(point_a, spawn_point.location)
        if len(cur_route) > min_distance:
            route_list.append(cur_route)
    
    if not route_list:
        # If no long routes found, use any available route
        print("No long routes found, using shorter routes...")
        for spawn_point in spawn_points:
            cur_route = grp.trace_route(point_a, spawn_point.location)
            if len(cur_route) > 10:  # At least 10 waypoints
                route_list.append(cur_route)
    
    if route_list:
        result_route = random.choice(route_list)
        end_of_route = result_route[-1][0].transform
        return result_route, end_of_route
    else:
        print("ERROR: No valid routes found!")
        return [], None

def follow_waypoints(vehicle, route, sim_world, args, camera_data, world1, controller, clock, font, display, client):
    """
    Improved waypoint following system
    """
    current_waypoint_index = 0
    waypoint_threshold = 3.0  # Distance threshold to consider waypoint reached (meters)
    
    while current_waypoint_index < len(route):
        if args.sync:
            sim_world.tick()
        
        clock.tick_busy_loop(60)
        
        # Handle events
        if controller.parse_events(client, world1, clock, args.sync):
            return False  # User wants to quit
        
        world1.tick(clock)
        world1.render(display)

        # Display RGB camera feed
        if camera_data['surface'] is not None:
            camera_view = pygame.transform.scale(camera_data['surface'], (554, 312))
            display.blit(camera_view, (args.width - 564, 10))
            rgb_label = font.render('RGB Kamere Front', True, (255, 255, 255))
            display.blit(rgb_label, (args.width - 564, 322))

        pygame.display.flip()
        
        # Get current vehicle state
        vehicle_location = vehicle.get_transform().location
        v = vehicle.get_velocity()
        speed = round(3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2), 0)
        
        # Get current target waypoint
        current_waypoint = route[current_waypoint_index][0]  # [0] gets the actual waypoint from tuple
        target_location = current_waypoint.transform.location
        
        # Calculate distance to current waypoint
        distance_to_waypoint = math.sqrt(
            (target_location.x - vehicle_location.x)**2 + 
            (target_location.y - vehicle_location.y)**2
        )
        
        # Check if we've reached the current waypoint
        if distance_to_waypoint < waypoint_threshold:
            current_waypoint_index += 1
            print(f"Reached waypoint {current_waypoint_index}/{len(route)}")
            if current_waypoint_index >= len(route):
                break
            continue
        
        # Create control object
        control = carla.VehicleControl()
        
        # Speed control
        target_speed = 40.0  # km/h
        if speed < target_speed:
            control.throttle = min(1.0, 0.5 + (target_speed - speed) * 0.02)
            control.brake = 0.0
        else:
            control.throttle = max(0.0, 0.5 - (speed - target_speed) * 0.02)
            control.brake = 0.1 if speed > target_speed + 10 else 0.0
        
        # Steering control
        angle = get_angle(vehicle, current_waypoint)
        # Improved steering with smoother response
        steering = max(-1.0, min(1.0, angle / 50.0))  # More responsive steering
        control.steer = steering
        
        # Apply control
        vehicle.apply_control(control)
        
        # Debug output (reduce frequency to avoid spam)
        if current_waypoint_index % 10 == 0:
            print(f"Speed: {speed:.1f} km/h, Distance to waypoint: {distance_to_waypoint:.1f}m, "
                  f"Steering: {steering:.2f}, Waypoint: {current_waypoint_index}/{len(route)}")
        
        cv2.waitKey(20)
    
    print("Route completed!")
    return True

# ==============================================================================
# -- game_loop() ---------------------------------------------------------------
# ==============================================================================

def game_loop(args):
    # In this tutorial script, we are going to add a vehicle to the simulation
    # and let it drive in autopilot. We will also create a camera attached to
    # that vehicle, and save all the images generated by the camera to disk.
    pygame.init()
    pygame.font.init()
    world = None

    files = glob.glob('RGB_Cam/*')
    for f in files:
        os.remove(f)
    
    original_settings = None
    actor_list = [] #Außerhalb der Loop damit das löschen besser ist

    try:
        client = carla.Client(args.host, args.port)
        client.set_timeout(20.0)

        #print(client.get_available_maps())
        world = client.load_world('Town01')

        sim_world = client.get_world()
        # verbinden mit der welt

        # The world contains the list blueprints that we can use for adding new
        # actors into the simulation.
        blueprint_library = sim_world.get_blueprint_library()
        #library der welt holen

        # Now let's filter all the blueprints of type 'vehicle' and choose one
        # at random.
        #bp = random.choice(blueprint_library.filter('vehicle.dodge.charger_police_2020'))
        #bp = random.choice(blueprint_library.filter('vehicle.diamondback.century'))

        #bp = random.choice(blueprint_library.filter('vehicle.mitsubishi.fusorosa'))
        bp = random.choice(blueprint_library.filter('vehicle.micro.microlino'))

        #bp = random.choice(blueprint_library.filter('vehicle'))#Random Vehicle

        # A blueprint contains the list of attributes that define a vehicle's
        # instance, we can read them and modify some of them. For instance,
        # let's randomize its color.
        if bp.has_attribute('color'):
            color = random.choice(bp.get_attribute('color').recommended_values)
            bp.set_attribute('color', color)

        # Now we need to give an initial transform to the vehicle. We choose a
        # random transform from the list of recommended spawn points of the map.

        #transform = random.choice(sim_world.get_map().get_spawn_points())
        map = world.get_map()
        spawn_points = map.get_spawn_points()
        start_point = spawn_points[0]

        # So let's tell the world to spawn the vehicle.
        vehicle = sim_world.spawn_actor(bp, start_point)
        
        # It is important to note that the actors we create won't be destroyed
        # unless we call their "destroy" function. If we fail to call "destroy"
        # they will stay in the simulation even after we quit the Python script.
        # For that reason, we are storing all the actors we create so we can
        # destroy them afterwards.
        actor_list.append(vehicle)
        print('created %s' % vehicle.type_id)

        #------------------------------------------------------------------------------------------------------------
        #Camera Offset in Relation zum Fahrzeug
        CAMERA_POS_Z = 1
        CAMERA_POS_X = 1
        camera_bp = blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x','640')
        camera_bp.set_attribute('image_size_y', '360')
        camera_init_trans = carla.Transform(carla.Location(z=CAMERA_POS_Z, x=CAMERA_POS_X))
        #camera spawnen und an Fahrzeug hängen
        camera = world.spawn_actor(camera_bp, camera_init_trans, attach_to=vehicle)

        image_w = camera_bp.get_attribute('image_size_x').as_int()
        image_h = camera_bp.get_attribute('image_size_y').as_int()
        camera_data = {'image': np.zeros((image_h, image_w, 4)), 'surface': None}
        
        # Updated camera callback to create a pygame surface for display
        def camera_callback(image, data_dict):
            data_dict['image'] = np.reshape(np.copy(image.raw_data), (image.height, image.width, 4))
            # Convert RGBA to RGB
            rgb_image = data_dict['image'][:, :, :3]
            
            image.save_to_disk(f"RGB_Cam\\{image.frame}.png")

            # Convert to pygame surface
            data_dict['surface'] = pygame.surfarray.make_surface(rgb_image.swapaxes(0, 1))
        
        camera.listen(lambda image: camera_callback(image, camera_data))

        actor_list.append(camera)
        print('created %s' % camera.type_id)
        
        #----------------------------------------------------------------------------------------------------------------------------------
        #Routen planung
        point_a = start_point.location
        sampling_resolution = 1 
        grp = GlobalRoutePlanner(world.get_map(), sampling_resolution)

        #suchen wir die längste Route anhand aller Spawnpunkte
        distance = 0
        route = None
        for loc in spawn_points:
            cur_route = grp.trace_route(point_a, loc.location)
            if len(cur_route) > distance:
                distance = len(cur_route)
                route = cur_route

        print(f"Initial route has {len(route)} waypoints")
        
        #---------------------------------------------------------------------------------------------------------------------------------------
        if args.sync:
            original_settings = sim_world.get_settings()
            settings = sim_world.get_settings()
            if not settings.synchronous_mode:
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = 0.05
            sim_world.apply_settings(settings)

            traffic_manager = client.get_trafficmanager()
            traffic_manager.set_synchronous_mode(True)

        if args.autopilot and not sim_world.get_settings().synchronous_mode:
            print("WARNING: You are currently in asynchronous mode and could "
                  "experience some issues with the traffic simulation")

        display = pygame.display.set_mode(
            (args.width, args.height),
            pygame.HWSURFACE | pygame.DOUBLEBUF)
        display.fill((0,0,0))
        pygame.display.flip()

        hud = cs.HUD(args.width, args.height)
        world1 = cs.World(sim_world, hud, args, vehicle)
        controller = cs.KeyboardControl(world1, args.autopilot)

        if args.sync:
            sim_world.tick()
        else:
            sim_world.wait_for_tick()

        clock = pygame.time.Clock()
        font = pygame.font.SysFont('Arial', 18)

        # Main loop with improved waypoint following
        route_count = 0
        max_routes = 5  # Limit number of routes for testing

        while route_count < max_routes:
            print(f"Starting route {route_count + 1} with {len(route)} waypoints")
            route_completed = follow_waypoints(vehicle, route, sim_world, args, camera_data, 
                                             world1, controller, clock, font, display, client)
            
            if not route_completed:
                break  # User wants to quit
            
            print(f"Route {route_count + 1} completed, selecting new route...")
            route_count += 1
            
            # Get the last waypoint for next route planning
            if route:
                last_waypoint_transform = route[-1][0].transform
                new_route, _ = select_random_route(last_waypoint_transform.location, spawn_points, grp)
                if new_route:
                    route = new_route
                else:
                    print("No more routes available, ending simulation.")
                    break
            else:
                break

    finally:
        if original_settings:
            sim_world.apply_settings(original_settings)

        if (world and world.recording_enabled):
            client.stop_recorder()

        print("Destroying actors...")
        for actor in actor_list:
            if actor is not None:
                actor.destroy()
                
        if world is not None:
            print("Destroying world...")

        pygame.quit()

# ==============================================================================
# -- main() --------------------------------------------------------------------
# ==============================================================================

def main():
    argparser = argparse.ArgumentParser(
        description='CARLA Tutorial Client')
    argparser.add_argument(
        '--host',
        metavar='H',
        default='127.0.0.1',
        help='IP of the host server (default: 127.0.0.1)')
    argparser.add_argument(
        '-p', '--port',
        metavar='P',
        default=2000,
        type=int,
        help='TCP port to listen to (default: 2000)')
    argparser.add_argument(
        '--res',
        metavar='WIDTHxHEIGHT',
        default='1280x720',
        help='window resolution (default: 1280x720)')
    argparser.add_argument(
        '--sync',
        action='store_true',
        help='Activate synchronous mode execution')
    argparser.add_argument(
        '-v', '--verbose',
        action='store_true',
        dest='debug',
        help='print debug information')
    argparser.add_argument(
        '-a', '--autopilot',
        action='store_true',
        help='enable autopilot')
    argparser.add_argument(
        '--filter',
        metavar='PATTERN',
        default='vehicle*',
        help='actor filter (default: "vehicle*")')
    argparser.add_argument(
        '--generation',
        metavar='G',
        default='2',
        help='restrict to certain actor generation (values: "1","2","All" - default: "2")')
    argparser.add_argument(
        '--rolename',
        metavar='NAME',
        default='hero',
        help='actor role name (default: "hero")')
    argparser.add_argument(
        '--gamma',
        default=2.2,
        type=float,
        help='Gamma correction of the camera (default: 2.2)')

    args = argparser.parse_args()
    args.width, args.height = [int(x) for x in args.res.split('x')]

    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(format='%(levelname)s: %(message)s', level=log_level)

    logging.info('listening to server %s:%s', args.host, args.port)

    try:
        game_loop(args)
    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')

if __name__ == '__main__':
    main()