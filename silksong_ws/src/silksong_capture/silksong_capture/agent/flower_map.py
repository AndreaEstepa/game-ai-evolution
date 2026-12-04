import json
import math
from pathlib import Path

import numpy as np


MAP_SCHEMA_VERSION = 1


def _center(detection):
    center = detection.get("center")
    if isinstance(center, dict):
        return float(center["x"]), float(center["y"])
    return (
        float(detection["x"]) + float(detection["width"]) / 2.0,
        float(detection["y"]) + float(detection["height"]) / 2.0,
    )


class FlowerMap:
    """Track fixed flower landmarks and estimate camera motion from their flow."""

    def __init__(
        self,
        association_radius=24.0,
        match_radius=48.0,
        inlier_radius=6.0,
        minimum_matches=2,
    ):
        tolerances = (association_radius, match_radius, inlier_radius)
        if not all(math.isfinite(float(value)) for value in tolerances):
            raise ValueError("Las tolerancias del mapa deben ser finitas")
        if any(value <= 0 for value in tolerances):
            raise ValueError("Las tolerancias del mapa deben ser positivas")
        if minimum_matches < 2 or not isinstance(minimum_matches, int):
            raise ValueError("minimum_matches debe ser al menos 2")
        self.association_radius = float(association_radius)
        self.match_radius = float(match_radius)
        self.inlier_radius = float(inlier_radius)
        self.minimum_matches = int(minimum_matches)
        self.landmarks = {}
        self.next_id = 0
        self.reset_episode()

    def reset_episode(self):
        self.camera_offset = np.zeros(2, dtype=np.float64)
        self.previous_flowers = []
        self.start_position = None

    def update(
        self,
        detections,
        hornet_position=None,
        fallback_camera_shift=None,
        fallback_confidence=0.0,
    ):
        flowers = self._normalize_detections(detections)
        camera_shift, confidence, match_count = self._estimate_flower_flow(flowers)
        aligned = False
        if not self.previous_flowers and self.landmarks:
            alignment = self._align_to_map(flowers)
            if alignment is not None:
                self.camera_offset, match_count = alignment
                camera_shift = -self.camera_offset
                confidence = min(
                    1.0,
                    match_count / max(self.minimum_matches, len(flowers)),
                )
                aligned = True
        if confidence == 0.0 and fallback_camera_shift is not None:
            fallback = np.asarray(fallback_camera_shift, dtype=np.float64)
            if (
                fallback.shape == (2,)
                and np.all(np.isfinite(fallback))
                and math.isfinite(float(fallback_confidence))
                and float(fallback_confidence) >= 0.2
                and np.linalg.norm(fallback) <= self.match_radius
            ):
                camera_shift = fallback
                confidence = min(0.5, float(fallback_confidence))
        if confidence > 0.0 and not aligned:
            self.camera_offset -= camera_shift

        current_landmark_ids = [None] * len(detections)
        can_update_map = confidence > 0.0 or not self.landmarks
        for flower in flowers:
            global_position = np.asarray(flower["center"]) + self.camera_offset
            if can_update_map:
                landmark_id = self._associate_landmark(global_position)
            else:
                landmark_id = self._find_landmark(global_position)
            if landmark_id is None:
                continue
            landmark = self.landmarks[landmark_id]
            if can_update_map:
                count = landmark["observations"]
                landmark["position"] = (
                    np.asarray(landmark["position"]) * count + global_position
                ) / (count + 1)
                landmark["observations"] = count + 1
                landmark["confidence"] = float(
                    (landmark["confidence"] * count + flower["score"]) / (count + 1)
                )
            current_landmark_ids[flower["source_index"]] = landmark_id

        world_position = None
        progress = None
        height = None
        if hornet_position is not None:
            hornet_position = tuple(float(value) for value in hornet_position)
            if (
                len(hornet_position) != 2
                or not all(math.isfinite(value) for value in hornet_position)
            ):
                hornet_position = None
        if hornet_position is not None:
            world_position = (
                float(hornet_position[0]) + self.camera_offset[0],
                float(hornet_position[1]) + self.camera_offset[1],
            )
            if self.start_position is None:
                self.start_position = world_position
            progress = self.progress_at(world_position)
            height = float(self.start_position[1] - world_position[1])

        self.previous_flowers = flowers
        return {
            "camera_shift": tuple(float(value) for value in camera_shift),
            "odometry_confidence": confidence,
            "matched_flowers": match_count,
            "world_position": world_position,
            "progress": progress,
            "height": height,
            "landmark_ids": current_landmark_ids,
        }

    def progress_at(self, world_position, vertical_weight=2.0, image_width=320.0,
                    image_height=180.0):
        if self.start_position is None:
            return 0.0
        if image_width <= 0 or image_height <= 0:
            raise ValueError("Las dimensiones de imagen deben ser positivas")
        dx = (float(world_position[0]) - self.start_position[0]) / image_width
        upward = (self.start_position[1] - float(world_position[1])) / image_height
        weight = max(0.0, float(vertical_weight))
        return float((dx + weight * upward) / (1.0 + weight))

    def potential_for_landmark(self, landmark_id, vertical_weight=2.0):
        landmark = self.landmarks.get(landmark_id)
        if landmark is None:
            return None
        return self.progress_at(
            landmark["position"],
            vertical_weight=vertical_weight,
        )

    def _normalize_detections(self, detections):
        if not isinstance(detections, list):
            raise ValueError("flowers debe ser una lista")
        normalized = []
        for source_index, detection in enumerate(detections):
            if not isinstance(detection, dict):
                continue
            try:
                center = _center(detection)
                score = float(detection.get("score", 1.0))
            except (KeyError, TypeError, ValueError):
                continue
            if all(math.isfinite(value) for value in (*center, score)):
                normalized.append({
                    "source_index": source_index,
                    "center": center,
                    "width": float(detection.get("width", 0.0)),
                    "height": float(detection.get("height", 0.0)),
                    "score": min(1.0, max(0.0, score)),
                })
        return normalized

    def _estimate_flower_flow(self, current):
        if not self.previous_flowers or not current:
            return np.zeros(2, dtype=np.float64), 0.0, 0

        candidates = []
        for previous_index, previous in enumerate(self.previous_flowers):
            for current_index, flower in enumerate(current):
                delta = np.asarray(flower["center"]) - previous["center"]
                distance = float(np.linalg.norm(delta))
                if distance <= self.match_radius:
                    candidates.append((distance, previous_index, current_index, delta))

        used_previous = set()
        used_current = set()
        deltas = []
        for _, previous_index, current_index, delta in sorted(
            candidates, key=lambda item: (item[0], item[1], item[2])
        ):
            if previous_index in used_previous or current_index in used_current:
                continue
            used_previous.add(previous_index)
            used_current.add(current_index)
            deltas.append(delta)

        if len(deltas) < self.minimum_matches:
            return np.zeros(2, dtype=np.float64), 0.0, len(deltas)

        delta_array = np.asarray(deltas, dtype=np.float64)
        shift = np.median(delta_array, axis=0)
        residuals = np.linalg.norm(delta_array - shift, axis=1)
        inliers = delta_array[residuals <= self.inlier_radius]
        if len(inliers) < self.minimum_matches:
            return np.zeros(2, dtype=np.float64), 0.0, len(deltas)
        shift = np.median(inliers, axis=0)
        if np.linalg.norm(shift) < 1.0:
            shift = np.zeros(2, dtype=np.float64)
        confidence = min(1.0, len(inliers) / max(self.minimum_matches, len(current)))
        return shift, float(confidence), len(inliers)

    def _align_to_map(self, flowers):
        if len(flowers) < self.minimum_matches:
            return None
        hypotheses = []
        for flower in flowers:
            for landmark in self.landmarks.values():
                hypotheses.append(
                    np.asarray(landmark['position'])
                    - np.asarray(flower['center'])
                )

        best_alignment = None
        for offset in hypotheses:
            matches = []
            used_landmarks = set()
            for flower in flowers:
                position = np.asarray(flower['center']) + offset
                candidates = []
                for landmark_id, landmark in self.landmarks.items():
                    if landmark_id in used_landmarks:
                        continue
                    distance = float(
                        np.linalg.norm(np.asarray(landmark['position']) - position)
                    )
                    if distance <= self.association_radius:
                        candidates.append((distance, landmark_id))
                if candidates:
                    distance, landmark_id = min(candidates)
                    used_landmarks.add(landmark_id)
                    matches.append((
                        np.asarray(self.landmarks[landmark_id]['position'])
                        - np.asarray(flower['center']),
                        distance,
                    ))
            if len(matches) < self.minimum_matches:
                continue
            refined_offset = np.median(
                np.asarray([match[0] for match in matches]),
                axis=0,
            )
            residual = float(np.median([match[1] for match in matches]))
            candidate = (len(matches), -residual, refined_offset)
            if best_alignment is None or candidate[:2] > best_alignment[:2]:
                best_alignment = candidate

        if best_alignment is None:
            return None
        return best_alignment[2], best_alignment[0]

    def _associate_landmark(self, position):
        landmark_id = self._find_landmark(position)
        if landmark_id is not None:
            return landmark_id

        landmark_id = self.next_id
        self.next_id += 1
        self.landmarks[landmark_id] = {
            "position": np.asarray(position, dtype=np.float64),
            "observations": 0,
            "confidence": 0.0,
        }
        return landmark_id

    def _find_landmark(self, position):
        matches = []
        for landmark_id, landmark in self.landmarks.items():
            distance = float(
                np.linalg.norm(np.asarray(landmark["position"]) - position)
            )
            if distance <= self.association_radius:
                matches.append((distance, landmark_id))
        if matches:
            return min(matches)[1]
        return None

    def save(self, path):
        payload = {
            "schema_version": MAP_SCHEMA_VERSION,
            "next_id": self.next_id,
            "landmarks": [
                {
                    "id": landmark_id,
                    "position": np.asarray(data["position"]).tolist(),
                    "observations": data["observations"],
                    "confidence": data["confidence"],
                }
                for landmark_id, data in sorted(self.landmarks.items())
            ],
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path):
        path = Path(path)
        if not path.exists():
            return False
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("El mapa de flores debe ser un objeto JSON")
        if payload.get("schema_version") != MAP_SCHEMA_VERSION:
            raise ValueError("La versión del mapa de flores no es compatible")
        serialized_landmarks = payload.get("landmarks", [])
        if not isinstance(serialized_landmarks, list):
            raise ValueError("landmarks debe ser una lista")
        landmarks = {}
        for item in serialized_landmarks:
            if not isinstance(item, dict):
                raise ValueError("Cada landmark debe ser un objeto")
            try:
                position = np.asarray(item["position"], dtype=np.float64)
                landmark_id = int(item["id"])
                observations = int(item.get("observations", 0))
                confidence = float(item.get("confidence", 0.0))
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError("El mapa contiene un landmark inválido") from error
            if (
                position.shape != (2,)
                or not np.all(np.isfinite(position))
                or not math.isfinite(confidence)
                or landmark_id < 0
                or landmark_id in landmarks
            ):
                raise ValueError("El mapa contiene datos de landmark inválidos")
            landmarks[landmark_id] = {
                "position": position,
                "observations": max(0, observations),
                "confidence": min(1.0, max(0.0, confidence)),
            }
        self.landmarks = landmarks
        try:
            next_id = int(payload.get("next_id", 0))
        except (TypeError, ValueError) as error:
            raise ValueError("next_id debe ser un entero") from error
        if next_id < 0:
            raise ValueError("next_id no puede ser negativo")
        self.next_id = max(next_id, max(landmarks, default=-1) + 1)
        return True
