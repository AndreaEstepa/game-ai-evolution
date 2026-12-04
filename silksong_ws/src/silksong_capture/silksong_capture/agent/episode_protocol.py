import json
import math


EVENT_TYPES = frozenset(("start", "result"))
ACK_TYPES = frozenset(("started", "result_accepted", "rejected"))


def _is_finite_number(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def encode_event(event_type, run_id, episode_id, **values):
    if not isinstance(event_type, str) or event_type not in EVENT_TYPES:
        raise ValueError(f"Tipo de evento desconocido: {event_type}")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id debe ser una cadena no vacía")
    if (
        not isinstance(episode_id, int)
        or isinstance(episode_id, bool)
        or episode_id < 1
    ):
        raise ValueError("episode_id debe ser un entero positivo")

    event = {
        "type": event_type,
        "run_id": run_id,
        "episode_id": episode_id,
        **values,
    }
    if event_type == "result":
        fitness = event.get("fitness")
        if not _is_finite_number(fitness):
            raise ValueError("fitness debe ser finito")
        if not isinstance(event.get("outcome"), str) or not event["outcome"]:
            raise ValueError("outcome debe ser una cadena no vacía")
    return json.dumps(event, separators=(",", ":"), allow_nan=False)


def decode_event(payload):
    try:
        event = json.loads(payload)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError("Evento de episodio no es JSON válido") from error
    if not isinstance(event, dict):
        raise ValueError("Evento de episodio debe ser un objeto JSON")
    event_type = event.get("type")
    if not isinstance(event_type, str) or event_type not in EVENT_TYPES:
        raise ValueError("Tipo de evento de episodio no válido")
    run_id = event.get("run_id")
    episode_id = event.get("episode_id")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id debe ser una cadena no vacía")
    if (
        not isinstance(episode_id, int)
        or isinstance(episode_id, bool)
        or episode_id < 1
    ):
        raise ValueError("episode_id debe ser un entero positivo")
    if event_type == "result":
        fitness = event.get("fitness")
        if not _is_finite_number(fitness):
            raise ValueError("fitness debe ser finito")
        if not isinstance(event.get("outcome"), str) or not event["outcome"]:
            raise ValueError("outcome debe ser una cadena no vacía")
    return event


def encode_ack(ack_type, run_id, episode_id, **values):
    if not isinstance(ack_type, str) or ack_type not in ACK_TYPES:
        raise ValueError(f"Tipo de acuse desconocido: {ack_type}")
    if not isinstance(run_id, str) or not run_id:
        raise ValueError("run_id debe ser una cadena no vacía")
    if (
        not isinstance(episode_id, int)
        or isinstance(episode_id, bool)
        or episode_id < 1
    ):
        raise ValueError("episode_id debe ser un entero positivo")
    return json.dumps(
        {
            "type": ack_type,
            "run_id": run_id,
            "episode_id": episode_id,
            **values,
        },
        separators=(",", ":"),
        allow_nan=False,
    )


def decode_ack(payload):
    try:
        ack = json.loads(payload)
    except (json.JSONDecodeError, TypeError) as error:
        raise ValueError("Acuse de episodio no es JSON válido") from error
    if not isinstance(ack, dict):
        raise ValueError("Acuse de episodio debe ser un objeto JSON")
    if not isinstance(ack.get("type"), str) or ack["type"] not in ACK_TYPES:
        raise ValueError("Tipo de acuse de episodio no válido")
    if not isinstance(ack.get("run_id"), str) or not ack["run_id"]:
        raise ValueError("run_id debe ser una cadena no vacía")
    episode_id = ack.get("episode_id")
    if (
        not isinstance(episode_id, int)
        or isinstance(episode_id, bool)
        or episode_id < 1
    ):
        raise ValueError("episode_id debe ser un entero positivo")
    if ack["type"] == "rejected":
        if not isinstance(ack.get("reason"), str):
            raise ValueError("Un rechazo debe incluir reason")
    return ack
