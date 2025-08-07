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



