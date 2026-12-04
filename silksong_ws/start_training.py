#!/usr/bin/env python3
"""Launch the ROS training nodes and stop them on a global F1 press."""

import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
import time


NODES = (
    ('screen_publisher', ()),
    ('evolutionary_agent', ()),
    ('game_control', ('--ros-args', '-p', 'reset_keys:=[f8]')),
    ('episode_manager', ()),
)

stop_requested = threading.Event()


def log(message):
    """Print an informational launcher message."""
    print(f'[launcher] {message}', flush=True)


def relay_output(name, process):
    """Relay one node's output with its executable name as a prefix."""
    for line in process.stdout:
        print(f'[{name}] {line.rstrip()}', flush=True)


def signal_process_group(process, signum):
    """Send a signal to a node and any child processes it spawned."""
    try:
        os.killpg(process.pid, signum)
    except ProcessLookupError:
        pass


def wait_for_exit(processes, timeout):
    """Wait for all processes to exit, up to the shared timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(
            process.poll() is not None
            for process in processes
        ):
            return
        time.sleep(0.1)


def stop_processes(processes):
    """Stop node process groups gracefully, escalating if necessary."""
    running = [process for process in processes if process.poll() is None]
    if not running:
        return

    log('Enviando SIGINT a todos los nodos...')
    for process in running:
        signal_process_group(process, signal.SIGINT)
    wait_for_exit(running, 8)

    running = [process for process in running if process.poll() is None]
    if running:
        log('Algunos nodos siguen activos; enviando SIGTERM...')
        for process in running:
            signal_process_group(process, signal.SIGTERM)
        wait_for_exit(running, 3)

    running = [process for process in running if process.poll() is None]
    if running:
        log('Forzando el cierre de los nodos restantes.')
        for process in running:
            signal_process_group(process, signal.SIGKILL)

    for process in processes:
        process.wait()


def main(argv=None):
    """Start all ROS nodes and stop them on F1 or a process signal."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--new-population",
        action="store_true",
        help="archive the current training checkpoint and start a fresh population",
    )
    options = parser.parse_args(argv)

    try:
        from pynput import keyboard
    except ImportError as error:
        print(
            f'[launcher] pynput no disponible ({error}); '
            'instálalo en el entorno Python activo.',
            file=sys.stderr,
        )
        return 1

    ros2 = shutil.which('ros2')
    if ros2 is None:
        print(
            '[launcher] No encuentro ros2 en PATH. '
            'Comprueba el entorno ROS 2.',
            file=sys.stderr,
        )
        return 1

    def on_press(key):
        if key == keyboard.Key.f1:
            log('F1 global detectada; deteniendo el entrenamiento...')
            stop_requested.set()
            return False
        return None

    listener = keyboard.Listener(on_press=on_press)
    processes = []
    output_threads = []
    status = 0

    try:
        try:
            listener.start()
            listener.wait()
        except Exception as error:
            log(f'No se pudo activar la tecla global F1: {error}')
            log('Ejecuta el lanzador en una sesión gráfica X11.')
            return 1

        log('F1 global activa. Pulsa F1 para detener todos los procesos.')
        log('Arrancando nodos ROS 2...')

        for executable, arguments in NODES:
            if stop_requested.is_set():
                break

            command = [ros2, 'run', 'silksong_capture', executable, *arguments]
            if executable == 'evolutionary_agent' and options.new_population:
                command.extend([
                    '--ros-args',
                    '-p',
                    'start_new_population:=true',
                ])
            try:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
            except OSError as error:
                log(f'No se pudo iniciar {executable}: {error}')
                status = 1
                break

            processes.append(process)
            output_thread = threading.Thread(
                target=relay_output,
                args=(executable, process),
                daemon=True,
            )
            output_thread.start()
            output_threads.append(output_thread)
            log(f'Iniciado {executable} (PID {process.pid}).')

            time.sleep(0.5)
            if process.poll() is not None:
                log(
                    f'{executable} terminó durante el arranque '
                    f'(código {process.returncode}).'
                )
                status = 1
                break

        if status == 0 and not stop_requested.is_set():
            log(
                'Todos los nodos están arrancados. '
                'Deja Silksong abierto y enfocado para el control.'
            )
            while not stop_requested.wait(0.2):
                exited = next(
                    (
                        process
                        for process in processes
                        if process.poll() is not None
                    ),
                    None,
                )
                if exited is not None:
                    name = NODES[processes.index(exited)][0]
                    log(
                        f'{name} terminó inesperadamente '
                        f'(código {exited.returncode}); parando el resto.'
                    )
                    status = 1
                    break
    except KeyboardInterrupt:
        log('Ctrl+C detectado; deteniendo el entrenamiento...')
    finally:
        listener.stop()
        stop_processes(processes)
        for output_thread in output_threads:
            output_thread.join(timeout=1)
        log('Todos los procesos han terminado.')

    return status


if __name__ == '__main__':
    raise SystemExit(main())
