#!/usr/bin/env python

# Copyright (c) 2019 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

from __future__ import print_function
import tutorial_cheat_sheet as cs
from lane_detection.openvino_lane_detector import OpenVINOLaneDetector
from util.carla_util import carla_img_to_array
from lane_detection.camera_geometry import CameraGeometry
import queue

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
# -- Lane Detection Functions ----------------------------------------------------------
# ==============================================================================
#Funktion zur Berechnung des Streckenverlaufs
def get_curvature(polyline):
    dx_dt = np.gradient(polyline[:, 0])
    dy_dt = np.gradient(polyline[:, 1])
    d2x_dt2 = np.gradient(dx_dt)
    d2y_dt2 = np.gradient(dy_dt)
    curvature = (
        (d2x_dt2 * dy_dt - dx_dt * d2y_dt2)
        / (dx_dt * dx_dt + dy_dt * dy_dt) ** 1.5
    )
    # print(curvature)
    return np.mean(curvature)
# Fukntion zur Spurerknnung über die erstellten Bilder
def get_lane_detection_image (lane_detector, image, display):
    start = time.time()
    image_arr = carla_img_to_array(image)
    image_arr = cv2.resize(image_arr,(1024,512))
    poly_left, poly_right, img_left, img_right = lane_detector(image_arr)
    #print(f"Info Lane detection took: {time.time() - start:.3f} sec ")

    # trajectory to follow is the mean of left and right lane boundary
    # note that we multiply with -0.5 instead of 0.5 in the formula for y below
    # according to our lane detector x is forward and y is left, but
    # according to Carla x is forward and y is right.
    x = np.arange(-2, 60, 1.0)
    y = -0.5 * (poly_left(x) + poly_right(x))
    # x,y is now in coordinates centered at camera, but camera is 0.5 in front of vehicle center
    # hence correct x coordinates
    x += 0.5
    trajectory = np.stack((x, y)).T

    max_curvature = get_curvature(np.array(trajectory))
    font = pygame.font.SysFont('Arial', 18)
    if max_curvature > 0.012:
        steering = "Right"
    elif max_curvature < -0.012:
       steering = "Left"
    else:
        steering ="straight"

    fps_label = font.render(f'Steering: {steering}', True, (255, 255, 255))
    display.blit(fps_label, (750, 20))



    img = img_left + img_right
    img = cv2.normalize(img, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    img = img.astype(np.uint8)
    img = cv2.resize(img, (600, 400))
    target_color = [0, 0, 0]
    # Create a mask for the target
    img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    mask = cv2.inRange(img[:, :, :3], np.array(target_color), np.array(target_color))
    # Set the alpha channel to 0 where the mask is true
    img[mask == 255, 3] = 0
    return img





# ==============================================================================
# -- Helper Functions ----------------------------------------------------------
# ==============================================================================

def get_angle(vehicle, target_transform):
    """
    Berechnet Winkel (in Grad oder Radiant) zwischen Fahrzeug-Vorwärtsrichtung
    und Richtung zum Ziel-Transform.
    """
    v_transform = vehicle.get_transform()
    v_forward = v_transform.get_forward_vector()
    v_location = v_transform.location
    t_location = target_transform.location

    # Vektor Fahrzeug->Ziel
    vec_to_target = carla.Vector3D(t_location.x - v_location.x, t_location.y - v_location.y, 0.0)
    
    # Skalarprodukt und Winkel
    dot = v_forward.x * vec_to_target.x + v_forward.y * vec_to_target.y
    mag1 = math.sqrt(v_forward.x**2 + v_forward.y**2)
    mag2 = math.sqrt(vec_to_target.x**2 + vec_to_target.y**2)
    if mag2 == 0:
        return 0.0

    angle = math.acos(dot / (mag1 * mag2))  # im Bogenmaß
    
    # Vorzeichen bestimmen (links/rechts)
    cross = v_forward.x * vec_to_target.y - v_forward.y * vec_to_target.x
    if cross < 0:
        angle = -angle
    
    # Optional: in Grad zurückgeben
    return math.degrees(angle)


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

def follow_waypoints(vehicle, vehicle2, route, sim_world, args, camera_data, world1, controller, clock, font, display, client):
    current_waypoint_index = 0
    waypoint_threshold = 3.0
    recorded_points = []
    delay = 20

    try:
        while current_waypoint_index < len(route):
            if args.sync:
                sim_world.tick()

            clock.tick_busy_loop(60)

            if controller.parse_events(client, world1, clock, args.sync):
                return False

            world1.tick(clock)
            #world1.render(display)

            #if camera_data['surface'] is not None:
             #   camera_view = pygame.transform.scale(camera_data['surface'], (554, 312))
             #   display.blit(camera_view, (args.width - 564, 10))
              #  rgb_label = font.render('RGB Kamere Front', True, (255, 255, 255))
              #  display.blit(rgb_label, (args.width - 564, 322))

            #pygame.display.flip()

            vehicle_transform = vehicle.get_transform()
            vehicle_location = vehicle_transform.location
            v = vehicle.get_velocity()
            speed = 3.6 * math.sqrt(v.x**2 + v.y**2 + v.z**2)

            current_waypoint = route[current_waypoint_index][0]
            target_location = current_waypoint.transform.location

            distance_to_waypoint = math.sqrt(
                (target_location.x - vehicle_location.x)**2 +
                (target_location.y - vehicle_location.y)**2
            )

            if distance_to_waypoint < waypoint_threshold:
                current_waypoint_index += 1
                print(f"Reached waypoint {current_waypoint_index}/{len(route)}")
                if current_waypoint_index >= len(route):
                    break
                continue

            control1 = carla.VehicleControl()
            target_speed = 40.0
            if speed < target_speed:
                control1.throttle = min(1.0, 0.5 + (target_speed - speed) * 0.02)
                control1.brake = 0.0
            else:
                control1.throttle = max(0.0, 0.5 - (speed - target_speed) * 0.02)
                control1.brake = 0.1 if speed > target_speed + 10 else 0.0

            # get_angle hier absichern:
            try:
                angle = get_angle(vehicle, current_waypoint.transform)
            except Exception as e:
                print(f"Fehler in get_angle für Fahrzeug1: {e}")
                angle = 0.0

            control1.steer = max(-1.0, min(1.0, angle / 50.0))
            vehicle.apply_control(control1)
            recorded_points.append(vehicle_transform)

            if len(recorded_points) > delay:
                target_transform = recorded_points[-delay]
                target_location = target_transform.location

                vehicle2_transform = vehicle2.get_transform()
                vehicle2_location = vehicle2_transform.location

                # Abstand Fahrzeug2 zum Zielpunkt berechnen
                dx = target_location.x - vehicle2_location.x
                dy = target_location.y - vehicle2_location.y
                distance2 = math.sqrt(dx*dx + dy*dy)

                control2 = carla.VehicleControl()
                
                # Lenken wie gehabt
                angle2 = get_angle(vehicle2, target_transform)
                control2.steer = max(-1.0, min(1.0, angle2 / 50.0))

                # Geschwindigkeit Fahrzeug 2 ermitteln
                v2 = vehicle2.get_velocity()
                speed2 = 3.6 * math.sqrt(v2.x**2 + v2.y**2 + v2.z**2)

                # Steuerung je nach Abstand
                if distance2 < 5.0:
                    # Zu nah: Bremsen
                    control2.throttle = 0.0
                    control2.brake = min(1.0, 0.3 + (5.0 - distance2) * 0.1)  # sanftes Bremsen
                elif distance2 > 10.0:
                    # Zu weit weg: Beschleunigen
                    control2.throttle = min(1.0, 0.4 + (distance2 - 10.0) * 0.05)
                    control2.brake = 0.0
                else:
                    # Zwischen 5 und 10 Meter: konstante Geschwindigkeit halten
                    control2.throttle = 0.3
                    control2.brake = 0.0

                vehicle2.apply_control(control2)


            if current_waypoint_index % 10 == 0:
                print(f"V1 Speed: {speed:.1f} km/h, Dist to WP: {distance_to_waypoint:.1f}m, Steering: {control1.steer:.2f}, WP: {current_waypoint_index}/{len(route)}")
                if len(recorded_points) >= delay:
                    print(f"V2 Speed: {speed2:.1f} km/h, Dist to Target: {distance2:.1f}m, Steering: {control2.steer:.2f}")

            # statt cv2.waitKey: pygame delay
            pygame.time.wait(20)

    except Exception as e:
        print("Fehler in follow_waypoints:")
        import traceback
        traceback.print_exc()
        return False


def spawn_walkers(world, client, args, walker_count=1, percentage_running=0.1, percentage_crossing=0.1):
    walkers_list = []
    all_id = []

    blueprint_library = world.get_blueprint_library()
    blueprintsWalkers = blueprint_library.filter('walker.pedestrian.*')
    walker_controller_bp = blueprint_library.find('controller.ai.walker')
    print(f"In method spawn_walkers: {len(blueprintsWalkers)} Walker Blueprints gefunden.")
    if args.seedw:
        world.set_pedestrians_seed(args.seedw)
        random.seed(args.seedw)

    # 1. Spawnpunkte mit Rotation und Null-Check
    spawn_points = []
    for _ in range(walker_count):
        loc = world.get_random_location_from_navigation()
        if loc:
            # Prüfe, ob loc auf Straße oder Gehweg ist:
            waypoint = world.get_map().get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Sidewalk)
            if waypoint is None:
                continue  # Nur Gehweg zulassen
            rotation = carla.Rotation(yaw=random.uniform(-180, 180))
            spawn_points.append(carla.Transform(loc, rotation))
            print(f"Spawnpoint: {loc.x}, {loc.y}, {loc.z} with rotation {rotation.yaw}")

    # 2. Batch Spawn vorbereiten
    batch = []
    walker_speeds = []
    for spawn_point in spawn_points:
        walker_bp = random.choice(blueprintsWalkers)
        if walker_bp.has_attribute('is_invincible'):
            walker_bp.set_attribute('is_invincible', 'false')
        if walker_bp.has_attribute('speed'):
            if random.random() > percentage_running:
                walker_speeds.append(walker_bp.get_attribute('speed').recommended_values[1])  # walk
            else:
                walker_speeds.append(walker_bp.get_attribute('speed').recommended_values[2])  # run
        else:
            walker_speeds.append(0.0)
        batch.append(carla.command.SpawnActor(walker_bp, spawn_point))

    results = client.apply_batch_sync(batch, True)
    walker_speed2 = []
    successful_walkers = []
    for i, res in enumerate(results):
        if not res.error:
            successful_walkers.append({"id": res.actor_id})
            walker_speed2.append(walker_speeds[i])
        else:
            logging.error(res.error)

    walker_speeds = walker_speed2
    walkers_list = successful_walkers

    # 3. Controller für erfolgreiche Walker spawnen
    batch = []
    for walker in walkers_list:
        batch.append(carla.command.SpawnActor(walker_controller_bp, carla.Transform(), walker["id"]))
    results = client.apply_batch_sync(batch, True)
    successful_controllers = []
    for i, res in enumerate(results):
        if not res.error:
            walkers_list[i]["con"] = res.actor_id
            successful_controllers.append(walkers_list[i])
        else:
            logging.error(res.error)

    walkers_list = successful_controllers

    # 4. IDs sammeln für spätere Verwendung
    for walker in walkers_list:
        all_id.append(walker["con"])
        all_id.append(walker["id"])

    all_actors = world.get_actors(all_id)

    # 5. Tick warten für Sync
    if args.sync:
        world.tick()
    else:
        world.wait_for_tick()

    # 6. Controller starten, Ziel setzen und Geschwindigkeit setzen
    world.set_pedestrians_cross_factor(percentage_crossing)
    for i in range(len(walkers_list)):
        controller = world.get_actor(walkers_list[i]["con"])
        actor = world.get_actor(walkers_list[i]["id"])
        controller.start()
        target_loc = world.get_random_location_from_navigation()
        if target_loc:
            controller.go_to_location(target_loc)
        else:
            print("Kein gültiger Zielort für Walker gefunden.")
        controller.set_max_speed(float(walker_speeds[i]))

    print(f"Spawned {len(walkers_list)} walkers.")
    return all_actors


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
        client.set_timeout(40.0)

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
        #vehicle_bp = blueprint_library.find('vehicle.mercedes.coupe')
        vehicle_bp = random.choice(blueprint_library.filter('vehicle.micro.microlino'))

        spawn_points = world.get_map().get_spawn_points()

          

        # Fahrzeug 1
        spawn_point1 = random.choice(spawn_points)
        vehicle1 = world.try_spawn_actor(vehicle_bp, spawn_point1)
        if not vehicle1:
            print("Fehler: Fahrzeug 1 konnte nicht gespawnt werden. Beende Simulation.")
            return

        # Fahrzeug 2 (hinter Fahrzeug 1)
        loc1 = spawn_point1.location
        yaw = math.radians(spawn_point1.rotation.yaw)
        offset = carla.Location(
            x=loc1.x - 10 * math.cos(yaw),
            y=loc1.y - 10 * math.sin(yaw),
            z=loc1.z)
        spawn_point2 = carla.Transform(offset, spawn_point1.rotation)
        vehicle2 = world.try_spawn_actor(vehicle_bp, spawn_point2)
        if not vehicle2:
            print("Fehler: Fahrzeug 2 konnte nicht gespawnt werden. Beende Simulation.")
            vehicle1.destroy()
            return

        actor_list.append(vehicle1)
        actor_list.append(vehicle2)

        # --- Zwei Traffic Manager initialisieren ---
        tm_port1 = 8000  # Port für special vehicles
        tm_port2 = 8001  # Port für NPC-Verkehr

        traffic_manager1 = client.get_trafficmanager(tm_port1)
        traffic_manager1.set_synchronous_mode(args.sync)
        traffic_manager2 = client.get_trafficmanager(tm_port2)
        traffic_manager2.set_synchronous_mode(args.sync)

        # Spezielle Fahrzeuge dem Traffic Manager 1 zuweisen
        vehicle1.set_autopilot(False, tm_port1)
        vehicle2.set_autopilot(False, tm_port1)

        # 🔧 Spawnpunkte für NPCs filtern (entferne die beiden special Fahrzeuge)
        def is_close(loc1, loc2, tolerance=2.0):
            return loc1.distance(loc2) < tolerance

        available_spawn_points = [
            sp for sp in spawn_points
            if not (is_close(sp.location, spawn_point1.location) or is_close(sp.location, spawn_point2.location))
        ]

        # --- NPC Verkehr spawnen und Traffic Manager 2 zuweisen ---
        npc_blueprints = blueprint_library.filter('vehicle.*')
        npc_vehicles = []
        num_npcs = 10

        for _ in range(num_npcs):
            npc_bp = random.choice(npc_blueprints)
            npc_spawn_point = random.choice(available_spawn_points)
            npc_vehicle = world.try_spawn_actor(npc_bp, npc_spawn_point)
            if npc_vehicle:
                npc_vehicle.set_autopilot(True, tm_port2)
                npc_vehicles.append(npc_vehicle)
                actor_list.append(npc_vehicle)

        print(f"Spawned {len(npc_vehicles)} NPC vehicles with Traffic Manager on port {tm_port2}")
        
        #------------------------------------------------------------------------------------------------------------
        #Camera Offset in Relation zum Fahrzeug
        CAMERA_POS_Z = 1
        CAMERA_POS_X = 1
        camera_bp = blueprint_library.find('sensor.camera.rgb')
        camera_bp.set_attribute('image_size_x','640')
        camera_bp.set_attribute('image_size_y', '360')
        camera_init_trans = carla.Transform(carla.Location(z=CAMERA_POS_Z, x=CAMERA_POS_X+ 0.5))
        #camera spawnen und an Fahrzeug hängen
        camera = world.spawn_actor(camera_bp, camera_init_trans, attach_to=vehicle2)

        image_w = camera_bp.get_attribute('image_size_x').as_int()
        image_h = camera_bp.get_attribute('image_size_y').as_int()
        camera_data = {'image': np.zeros((image_h, image_w, 4)), 'surface': None}

        lane_detector = OpenVINOLaneDetector()
        image_queue = queue.Queue()
        # Updated camera callback to create a pygame surface for display
        def camera_callback(image, data_dict, lane_detector, image_queue, display,world1 ):
            data_dict['image'] = np.reshape(np.copy(image.raw_data), (image.height, image.width, 4))
            # Convert RGBA to RGB
            rgb_image = data_dict['image'][:, :, :3]
            
            image.save_to_disk(f"RGB_Cam\\{image.frame}.png")

            # Convert to pygame surface
            data_dict['surface'] = pygame.surfarray.make_surface(rgb_image.swapaxes(0, 1))

            try:
                world1.render(display)
                # Display RGB camera feed
                if camera_data['surface'] is not None:
                    camera_view = pygame.transform.scale(camera_data['surface'], (554, 312))
                    display.blit(camera_view, (args.width - 564, 10))
                    rgb_label = font.render('RGB Kamera Front', True, (255, 255, 255))
                    display.blit(rgb_label, (args.width - 564, 322))

                lane_img = get_lane_detection_image(lane_detector, image, display)
                image_queue.put(lane_img)
                # Convert the image from BGR (OpenCV format) to RGB (Pygame format)
                image_rgb = cv2.cvtColor(image_queue.get(), cv2.COLOR_BGRA2RGBA)
                # Convert the image to a Pygame
                surfaceimage_surface = pygame.image.frombuffer(image_rgb.tobytes(), image_rgb.shape[1::-1], "RGBA")
                overlay = pygame.transform.scale(surfaceimage_surface, (554, 312))
                #Overlay auf das RGBA Kamera Bild
                display.blit(overlay, (args.width - 564, 10))

                pygame.display.flip()

            except Exception as e:
                print("")

        hud = cs.HUD(args.width, args.height)
        world1 = cs.World(sim_world, hud, args, vehicle2)
        controller = cs.KeyboardControl(world1, args.autopilot)
        display = pygame.display.set_mode(
            (args.width, args.height),
            pygame.HWSURFACE | pygame.DOUBLEBUF)
        display.fill((0, 0, 0))

        camera.listen(lambda image: camera_callback(image, camera_data, lane_detector, image_queue, display, world1))

        actor_list.append(camera)
        print('created %s' % camera.type_id)
        
        #----------------------------------------------------------------------------------------------------------------------------------
        #Routen planung
        point_a = spawn_point1.location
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
                target_location = loc.location

        if route is not None:
            world.debug.draw_point(point_a, color=carla.Color(r=0, g=255, b=0), size=0.2, life_time=120.0)
            world.debug.draw_point(target_location, color=carla.Color(r=0, g=255, b=0), size=0.2, life_time=120.0)
            for wp, _ in route:
                world.debug.draw_point(wp.transform.location, color=carla.Color(r=0, g=255, b=255), size=0.1, life_time=120.0)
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


        #pygame.display.flip()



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
            route_completed = follow_waypoints(vehicle1,vehicle2, route, sim_world, args, camera_data, 
                                             world1, controller, clock, font, display, client)
            
            distance = vehicle1.get_transform().location.distance(vehicle2.get_transform().location)

            control2 = carla.VehicleControl()

            if distance > 15:
                # Zu weit entfernt → beschleunigen
                control2.throttle = 0.6
                control2.brake = 0.0
            elif distance < 8:
                # Zu nah dran → abbremsen
                control2.throttle = 0.0
                control2.brake = 0.4
            else:
                # Innerhalb des Zielbereichs → aktuelle Geschwindigkeit beibehalten
                # Throttle und Brake bleiben ungesetzt (= Steuerung bleibt wie sie war)
                pass

            vehicle2.apply_control(control2)

    

            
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
    
    
    # #------------------------------------------------------------------------------------------------------------
    #Walker Spawnen
        # print("Walker spawnen...")
        # walker_actors = spawn_walkers(world, client, args, walker_count=3)
        # print(f"{len(walker_actors)} Walker gespawnt.")

        # print("Starte Route...")
    finally:
        if original_settings:
            sim_world.apply_settings(original_settings)

        # if (world and world.recording_enabled):
        #     client.stop_recorder()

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