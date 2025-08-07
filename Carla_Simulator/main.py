#!/usr/bin/env python

# Copyright (c) 2019 Computer Vision Center (CVC) at the Universitat Autonoma de
# Barcelona (UAB).
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

"""
Main script for autonomous vehicle following system in CARLA
Implements the 3 core requirements:
1. Scenario creation with lead vehicle, NPCs, and pedestrians
2. Vehicle following functionality  
3. Natural movement simulation
"""

import argparse
import logging
import pygame
import glob
import os
import sys

# Add CARLA to path
sys.path.append("C:\CARLA_0.9.13\WindowsNoEditor\PythonAPI\carla")

# Import our modules
from scenario_manager import ScenarioManager
from vehicle_controller import VehicleController
from carla_utils import cleanup_files

def main():
    """Main entry point for the autonomous vehicle following system"""
    
    # Parse command line arguments
    args = parse_arguments()
    
    # Setup logging
    log_level = logging.DEBUG if args.debug else logging.INFO
    logging.basicConfig(format='%(levelname)s: %(message)s', level=log_level)
    logging.info('Starting CARLA autonomous vehicle following system')
    logging.info('Connecting to server %s:%s', args.host, args.port)
    
    # Clean up previous run
    cleanup_files('RGB_Cam/*')
    
    # Initialize pygame
    pygame.init()
    pygame.font.init()
    
    # Create and run the scenario
    scenario_manager = ScenarioManager(args)
    
    try:
        scenario_manager.run()

    except KeyboardInterrupt:
        print('\nCancelled by user. Bye!')
    finally:
        scenario_manager.cleanup()
        pygame.quit()

def parse_arguments():
    """Parse command line arguments"""
    argparser = argparse.ArgumentParser(
        description='CARLA Autonomous Vehicle Following System')
    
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
        '--seedw',
        metavar='S',
        type=int,
        help='seed for walker spawning')
    
    argparser.add_argument(
        '--num-npcs',
        metavar='N',
        default=10,
        type=int,
        help='number of NPC vehicles to spawn (default: 10)')
    
    argparser.add_argument(
            '--num-walkers',
            metavar='W',
            default=5,
            type=int,
            help='number of pedestrians to spawn (default: 5)')
    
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
    
    return args
    

if __name__ == '__main__':
    main()