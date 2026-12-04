"""Configurable event rewards and visual landing-state tracking."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RewardConfig:
    """Reward coefficients and landing tolerances for one training run."""

    new_flower: float = 5.0
    progress_improvement: float = 5.0
    backtrack: float = -2.0
    death: float = -2.0
    wrong_exit: float = -100.0
    success: float = 100.0
    max_progress_reward: float = 100.0
    max_progress_reward_cap: float = 100.0
    step_cost: float = -0.01
    progress_epsilon: float = 1e-4
    horizontal_tolerance: float = 8.0
    vertical_tolerance: float = 6.0

    def __post_init__(self):
        """Reject invalid coefficients before any episode starts."""
        values = (
            self.new_flower,
            self.progress_improvement,
            self.backtrack,
            self.death,
            self.wrong_exit,
            self.success,
            self.max_progress_reward,
            self.max_progress_reward_cap,
            self.step_cost,
            self.progress_epsilon,
            self.horizontal_tolerance,
            self.vertical_tolerance,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError('Los parámetros de recompensa deben ser finitos')
        if self.progress_epsilon < 0:
            raise ValueError('progress_epsilon no puede ser negativo')
        if self.max_progress_reward < 0 or self.max_progress_reward_cap < 0:
            raise ValueError('La recompensa por progreso no puede ser negativa')
        if self.horizontal_tolerance < 0 or self.vertical_tolerance < 0:
            raise ValueError('Las tolerancias de aterrizaje no pueden ser negativas')


class LandingDetector:
    """Detect airborne-to-platform transitions from consecutive detections."""

    AIRBORNE = 'EN_AIRE'
    ON_FLOWER = 'SOBRE_FLOR'

    def __init__(self, horizontal_tolerance=8.0, vertical_tolerance=6.0):
        """Create a detector with pixel tolerances for platform contact."""
        self.horizontal_tolerance = float(horizontal_tolerance)
        self.vertical_tolerance = float(vertical_tolerance)
        self.state = self.AIRBORNE
        self.previous_feet_y = None
        self.contact_candidate = None
        self.contact_frames = 0
        self.contact_descending = False
        self.missed_contact_frames = 0
        self.current_landmark_id = None

    def reset(self):
        """Clear contact history at episode boundaries."""
        self.state = self.AIRBORNE
        self.previous_feet_y = None
        self.contact_candidate = None
        self.contact_frames = 0
        self.contact_descending = False
        self.missed_contact_frames = 0
        self.current_landmark_id = None

    def update(self, hornet, flowers, allow_event=True):
        """Return a landmark ID only for a newly confirmed landing."""
        if not isinstance(hornet, dict) or not isinstance(flowers, list):
            self.reset()
            return None
        try:
            hornet_left = float(hornet['x'])
            hornet_right = hornet_left + float(hornet['width'])
            feet_y = float(hornet['y']) + float(hornet['height'])
        except (KeyError, TypeError, ValueError):
            self.reset()
            return None
        if not all(
            math.isfinite(value)
            for value in (hornet_left, hornet_right, feet_y)
        ):
            self.reset()
            return None

        candidates = []
        for flower in flowers:
            if not isinstance(flower, dict):
                continue
            try:
                flower_left = float(flower['x'])
                flower_right = flower_left + float(flower['width'])
                flower_top = float(flower['y'])
                landmark_id = flower.get('landmark_id')
            except (KeyError, TypeError, ValueError):
                continue
            if not all(
                math.isfinite(value)
                for value in (flower_left, flower_right, flower_top)
            ):
                continue
            horizontal_overlap = min(hornet_right, flower_right) - max(
                hornet_left, flower_left
            )
            if (
                horizontal_overlap >= -self.horizontal_tolerance
                and abs(feet_y - flower_top) <= self.vertical_tolerance
            ):
                candidates.append((abs(feet_y - flower_top), landmark_id))

        contact = min(candidates, key=lambda item: item[0])[1] if candidates else None
        descending = False
        if self.previous_feet_y is not None:
            descending = feet_y > self.previous_feet_y + 0.5
        if contact is not None:
            self.missed_contact_frames = 0
            if contact == self.contact_candidate:
                self.contact_frames += 1
                self.contact_descending = self.contact_descending or descending
            else:
                self.contact_candidate = contact
                self.contact_frames = 1
                self.contact_descending = descending
        else:
            self.contact_candidate = None
            self.contact_frames = 0
            self.contact_descending = False
            self.missed_contact_frames += 1

        stable_contact = contact is not None and self.contact_frames >= 2
        landing = (
            stable_contact
            and self.contact_descending
            and allow_event
            and (
                self.state == self.AIRBORNE
                or contact != self.current_landmark_id
            )
        )
        if stable_contact:
            self.state = self.ON_FLOWER
            self.current_landmark_id = contact
        elif self.missed_contact_frames > 1:
            self.state = self.AIRBORNE
            self.current_landmark_id = None
        self.previous_feet_y = feet_y
        return contact if landing else None


class EpisodeReward:
    """Accumulate one-shot landing and terminal rewards for one attempt."""

    def __init__(self, config=None):
        """Create an episode accumulator with optional reward coefficients."""
        self.config = config or RewardConfig()
        self.reset()

    def reset(self):
        """Reset visit, progress, terminal, and score state for a new attempt."""
        self.visited_ids = set()
        self.best_progress = 0.0
        self.last_landing_progress = None
        self.terminal = None
        self.deaths = 0
        self.wrong_exits = 0
        self.landings = 0
        self.reward = 0.0

    def step(self):
        """Apply one temporal cost while the episode remains active."""
        if self.terminal is not None:
            return 0.0
        return self._add(self.config.step_cost)

    def landing(self, landmark_id, progress=None):
        """Score a confirmed landing without repeatable visit bonuses."""
        if self.terminal is not None or landmark_id is None:
            return 0.0
        value = None if progress is None else float(progress)
        if value is not None and not math.isfinite(value):
            raise ValueError('El progreso del aterrizaje debe ser finito')
        reward = 0.0
        self.landings += 1
        if landmark_id not in self.visited_ids:
            self.visited_ids.add(landmark_id)
            reward += self.config.new_flower
        if value is not None and (
            value > self.best_progress + self.config.progress_epsilon
        ):
            self.best_progress = value
            reward += self.config.progress_improvement
        elif value is not None and self.last_landing_progress is not None and value < (
            self.last_landing_progress - self.config.progress_epsilon
        ):
            reward += self.config.backtrack
        if value is not None:
            self.last_landing_progress = value
        return self._add(reward)

    def end(self, outcome, max_progress=0.0):
        """Apply one terminal reward and ignore duplicate terminal events."""
        if self.terminal is not None:
            return 0.0
        progress = float(max_progress)
        if not math.isfinite(progress):
            raise ValueError('El progreso máximo debe ser finito')
        values = {
            'death': self.config.death,
            'wrong_exit': self.config.wrong_exit,
            'success': self.config.success,
            'unknown': self.config.death,
            'timeout': 0.0,
        }
        if outcome not in values:
            raise ValueError(f'Resultado terminal no válido: {outcome}')
        self.terminal = outcome
        if outcome == 'death' or outcome == 'unknown':
            self.deaths += 1
        elif outcome == 'wrong_exit':
            self.wrong_exits += 1
        terminal_reward = values[outcome]
        if outcome in ('death', 'unknown', 'timeout'):
            progress_reward = min(
                self.config.max_progress_reward_cap,
                max(0.0, progress) * self.config.max_progress_reward,
            )
        else:
            progress_reward = 0.0
        return self._add(terminal_reward + progress_reward)

    def _add(self, amount):
        """Update and return the accumulated reward."""
        self.reward += float(amount)
        return float(amount)
