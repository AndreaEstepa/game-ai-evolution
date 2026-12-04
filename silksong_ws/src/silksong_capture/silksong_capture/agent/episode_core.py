import math

import cv2
import numpy as np


def is_black_frame(image, black_level=25.0, black_fraction=0.75):
    """
    Comprueba si una imagen esta suficientemente oscura para ser un fundido o no
    """
    if image is None or image.size == 0:
        return False
    if len(image.shape) == 3:
        blue = image[:, :, 0].astype(float)
        green = image[:, :, 1].astype(float)
        red = image[:, :, 2].astype(float)
        brightness = (blue + green + red) / 3.0
    else:
        brightness = image.astype(float)
    black_pixels = brightness < black_level
    fraction = float(black_pixels.mean())
    return fraction >= black_fraction


def timeout_fitness(max_progress, elapsed_seconds, timeout_seconds):
    """
    Calcula una puntuacion para los episodios que terminan por tiempo eseora
    """
    if elapsed_seconds < 0:
        elapsed_seconds = 0.0
    if timeout_seconds <= 0:
        timeout_seconds = 1.0
    progress = max(0.0, min(1.0, float(max_progress)))
    elapsed = max(0.0, min(float(elapsed_seconds), timeout_seconds))
    return float(progress * 100.0 - elapsed / timeout_seconds * 20.0)


def failure_fitness():
    """Penaliza una muerte o un fundido que no confirma cambio de sala."""
    return -100.0


def success_fitness(elapsed_seconds, timeout_seconds):
    """
    Da una bonificacion grande cuando se confirma el cambio de sala.
    """
    elapsed = max(0.0, float(elapsed_seconds))
    timeout = max(1.0, float(timeout_seconds))
    remaining = max(0.0, timeout - elapsed)
    return float(1000.0 + remaining * 10.0)


def directional_progress_delta(
    previous_hornet,
    current_hornet,
    camera_shift,
    image_width,
    image_height,
    vertical_weight=2.0,
):
    """
    Devuelve avance relativo al mundo, ponderando subir mas que ir a la derecha.

    camera_shift es el desplazamiento visible del escenario entre dos
    imagenes.
    """
    if image_width <= 0 or image_height <= 0:
        raise ValueError(
            "image_width e image_height deben ser mayores que 0"
        )
    world_dx = horizontal_world_delta(
        previous_hornet,
        current_hornet,
        camera_shift,
        image_width,
    )
    horizontal = world_dx / float(image_width)
    hornet_dy = 0.0
    if previous_hornet is not None and current_hornet is not None:
        hornet_dy = float(current_hornet[1]) - float(previous_hornet[1])
    camera_dy = (camera_shift or (0.0, 0.0))[1]
    world_dy = hornet_dy - float(camera_dy)
    upward = -world_dy / float(image_height)
    weight = max(0.0, float(vertical_weight))
    return float((horizontal + weight * upward) / (1.0 + weight))


def horizontal_world_delta(
    previous_hornet,
    current_hornet,
    camera_shift,
    image_width,
):
    """Estima el desplazamiento horizontal de Hornet en coordenadas del mundo."""
    if image_width <= 0:
        raise ValueError("image_width debe ser mayor que 0")
    hornet_dx = 0.0
    if previous_hornet is not None and current_hornet is not None:
        hornet_dx = float(current_hornet[0]) - float(previous_hornet[0])
    camera_dx = (camera_shift or (0.0, 0.0))[0]
    world_dx = hornet_dx - float(camera_dx)
    return float(world_dx)


def estimate_camera_shift(previous_image, current_image):
    """Estima el movimiento del escenario entre dos fotogramas consecutivos."""
    shift, _ = estimate_camera_shift_with_confidence(
        previous_image,
        current_image,
    )
    return shift


def estimate_camera_shift_with_confidence(previous_image, current_image):
    """Return screen displacement and phase-correlation response."""
    if (
        previous_image is None
        or current_image is None
        or previous_image.size == 0
        or current_image.size == 0
    ):
        return (0.0, 0.0), 0.0

    height, width = current_image.shape[:2]
    if previous_image.shape[:2] != (height, width):
        return (0.0, 0.0), 0.0

    def small_gray(image):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        return cv2.resize(gray, (160, 90)).astype(np.float32)

    previous = small_gray(previous_image)
    current = small_gray(current_image)
    window = cv2.createHanningWindow((160, 90), cv2.CV_32F)
    (shift_x, shift_y), response = cv2.phaseCorrelate(
        previous,
        current,
        window,
    )
    shift = (
        float(shift_x * width / 160.0),
        float(shift_y * height / 90.0),
    )
    if not all(math.isfinite(value) for value in (*shift, response)):
        return (0.0, 0.0), 0.0
    return shift, max(0.0, min(float(response), 1.0))


def is_scene_change(
    reference_image,
    candidate_image,
    difference_threshold=0.25,
):
    """Detecta un cambio visual amplio entre dos escenas estables."""
    if (
        reference_image is None
        or candidate_image is None
        or reference_image.size == 0
        or candidate_image.size == 0
    ):
        return False

    def small_gray(image):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        return cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)

    reference = small_gray(reference_image).astype(np.float32)
    candidate = small_gray(candidate_image).astype(np.float32)
    difference = float(np.mean(np.abs(reference - candidate)) / 255.0)
    return difference >= float(difference_threshold)


def is_forward_room_transition(
    reference_image,
    candidate_image,
    horizontal_shift,
    difference_threshold=0.25,
    minimum_shift=8.0,
):
    """
    Confirma una nueva sala solo si el escenario se desplaza hacia la izquierda.

    El desplazamiento visual a la izquierda indica que Hornet avanza a la
    derecha: la sala nueva entra por la derecha y la anterior sale por la
    izquierda.
    """
    return (
        float(horizontal_shift) <= -abs(float(minimum_shift))
        and is_scene_change(
            reference_image,
            candidate_image,
            difference_threshold,
        )
    )


def classify_terminal_outcome(
    scene_changed,
    exit_type,
    horizontal_motion,
    minimum_motion=0.0,
):
    """Classify a stable post-fade scene using the visible passage and travel."""
    motion = float(horizontal_motion)
    threshold = max(0.0, float(minimum_motion))
    if not math.isfinite(motion) or not math.isfinite(threshold):
        raise ValueError("El movimiento terminal debe ser finito")
    if not scene_changed:
        return "death"
    if exit_type == "right" and motion > threshold:
        return "success"
    if exit_type == "left" and motion < -threshold:
        return "wrong_exit"
    return "unknown"


def finite_fitness(value):
    """
    Comprueba que la puntuacion sepueda enviarrr por ROS
    """
    number = float(value)
    return math.isfinite(number)