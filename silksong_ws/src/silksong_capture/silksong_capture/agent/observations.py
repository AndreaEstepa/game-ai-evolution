import json
import math

import cv2
import numpy as np


MAX_FLOWERS = 8
FLOWER_FEATURES = 4
HORNET_FEATURES = 5
OBSERVATION_SIZE = HORNET_FEATURES + MAX_FLOWERS * FLOWER_FEATURES
BINARY_INPUT_WIDTH = 32
BINARY_INPUT_HEIGHT = 18


def _number(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} debe ser numerico") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} debe ser finito")
    return number


def _center(detection, name):
    center = detection.get("center")
    if center is not None:
        if not isinstance(center, dict):
            raise ValueError(f"{name}.center debe ser un objeto")
        x = _number(center.get("x"), f"{name}.center.x")
        y = _number(center.get("y"), f"{name}.center.y")
    else:
        x = _number(detection.get("x"), f"{name}.x")
        y = _number(detection.get("y"), f"{name}.y")
        width = _number(detection.get("width"), f"{name}.width")
        height = _number(detection.get("height"), f"{name}.height")
        x += width / 2.0
        y += height / 2.0
    return x, y


def _score(detection, name):
    score = _number(detection.get("score", 0.0), f"{name}.score")
    return float(np.clip(score, 0.0, 1.0))


def encode_binary_image(image, width=BINARY_INPUT_WIDTH, height=BINARY_INPUT_HEIGHT):
    """
    Reduce una mascara mono8 a valores de ocupacion normalizados para la politica.
    """
    image = np.asarray(image)
    if image.ndim != 2 or image.size == 0:
        raise ValueError("La imagen binaria debe ser una matriz mono8 no vacia")

    width = _number(width, "binary_input_width")
    height = _number(height, "binary_input_height")
    if width <= 0 or height <= 0 or not width.is_integer() or not height.is_integer():
        raise ValueError("binary_input_width y binary_input_height deben ser enteros positivos")

    resized = cv2.resize(
        image,
        (int(width), int(height)),
        interpolation=cv2.INTER_AREA,
    )
    return resized.astype(np.float32).reshape(-1) / 255.0


def encode_detections(
    payload,
    image_width=320,
    image_height=180,
    max_flowers=MAX_FLOWERS,
):
    """
    Codifica Hornet y un conjunto de flores en una observacion de tamaño fijo.
    """
    try:
        detections = json.loads(payload)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError("El mensaje de detecciones no contiene JSON valido") from error

    if not isinstance(detections, dict):
        raise ValueError("El mensaje de detecciones debe ser un objeto JSON")

    image_width = _number(image_width, "image_width")
    image_height = _number(image_height, "image_height")

    if image_width <= 0 or image_height <= 0:
        raise ValueError("image_width e image_height deben ser mayores que 0")
    max_flowers = _number(max_flowers, "max_flowers")
    if max_flowers <= 0 or not max_flowers.is_integer():
        raise ValueError("max_flowers debe ser un entero positivo")
    max_flowers = int(max_flowers)

    hornet = detections.get("hornet")
    if hornet is None:
        hornet_x = image_width / 2.0
        hornet_y = image_height / 2.0
        hornet_present = 0.0
        orientation = 0.0
        hornet_score = 0.0
    else:
        if not isinstance(hornet, dict):
            raise ValueError("hornet debe ser un objeto o null")
        hornet_x, hornet_y = _center(hornet, "hornet")
        hornet_present = 1.0
        orientation_name = hornet.get("orientation")
        if orientation_name not in (None, "L", "R"):
            raise ValueError("hornet.orientation debe ser L, R o null")
        orientation = {"L": -1.0, "R": 1.0}.get(orientation_name, 0.0)
        hornet_score = _score(hornet, "hornet")

    flowers = detections.get("flowers", [])
    if not isinstance(flowers, list):
        raise ValueError("flowers debe ser una lista")

    candidates = []
    for index, flower in enumerate(flowers):
        if not isinstance(flower, dict):
            raise ValueError(f"flowers[{index}] debe ser un objeto")
        flower_x, flower_y = _center(flower, f"flowers[{index}]")
        dx = float(np.clip((flower_x - hornet_x) / image_width, -1.0, 1.0))
        dy = float(np.clip((flower_y - hornet_y) / image_height, -1.0, 1.0))
        score = _score(flower, f"flowers[{index}]")
        distance = math.hypot(dx, dy)
        candidates.append((distance, dx, dy, score))

    # Canonical ordering makes the encoding independent of detector list order.
    candidates.sort(key=lambda item: (item[0], item[1], item[2], -item[3]))
    flower_features = np.zeros(max_flowers * FLOWER_FEATURES, dtype=np.float32)
    for slot, (_, dx, dy, score) in enumerate(candidates[:max_flowers]):
        offset = slot * FLOWER_FEATURES
        flower_features[offset:offset + FLOWER_FEATURES] = (dx, dy, score, 1.0)

    hornet_x_normalized = hornet_x / image_width
    hornet_y_normalized = hornet_y / image_height
    hornet_x_normalized = max(0.0, min(1.0, hornet_x_normalized))
    hornet_y_normalized = max(0.0, min(1.0, hornet_y_normalized))

    hornet_features = np.array([
        hornet_x_normalized,
        hornet_y_normalized,
        hornet_present,
        orientation,
        hornet_score,
    ], dtype=np.float32)
    return np.concatenate((hornet_features, flower_features))
