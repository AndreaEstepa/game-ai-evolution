# Silksong capture and ROS 2 publisher

Este repositorio contiene una solución para capturar una región de la pantalla, procesar la imagen y publicar el resultado como un topic de ROS 2. La lógica se desarrolló primero en scripts de prueba y luego se integró en un paquete ROS 2 final llamado `silksong_capture`.

## Visión general

La arquitectura del proyecto tiene dos capas:

1. Prototipos de desarrollo en la carpeta [scripts](scripts)
2. Implementación final en el paquete ROS 2 [src/silksong_capture](src/silksong_capture)

La idea principal es la misma en ambos casos:

- capturar una ventana o una zona del monitor con `mss`
- convertir la imagen a un formato útil para OpenCV
- reducir resolución y aplicar filtros
- detectar elementos relevantes (por ejemplo, rojo) o contornos
- publicar la máscara resultante como un mensaje de imagen en ROS 2

## Estructura del proyecto

```text
silksong_ws/
├── README.md
├── config.json
├── scripts/
│   ├── capture_test.py
│   ├── image_processor.py
│   └── processor_test.py
├── templates/
├── src/
│   └── silksong_capture/
│       ├── config/
│       │   └── config.json
│       ├── silksong_capture/
│       │   ├── __init__.py
│       │   ├── image_processor.py
│       │   ├── screen_publisher.py
│       │   └── agent/
│       │       ├── observations.py
│       │       ├── network.py
│       │       ├── evolution.py
│       │       └── agent_node.py
│       ├── package.xml
│       ├── setup.py
│       └── test/
│           └── test_agent_core.py
└── build/
```

## Configuración general

La configuración del sistema está en [config.json](config.json) y también se replica en [src/silksong_capture/config/config.json](src/silksong_capture/config/config.json).

Dentro de la configuración se define:

- `monitor`: qué monitor de Windows/Linux se desea capturar
- `region`: rectángulo de la pantalla a observar
- `fps_limit`: límite de fotogramas por segundo
- `vision`: parámetros de OpenCV y detección de rojo

Ejemplo de parámetros relevantes:

- resolución reducida: 320x180
- umbral adaptativo: activado
- `blur`: 3
- `canny_low`: 80
- `canny_high`: 130
- `min_area`: 5
- `red_detection`: hue/valor mínimo para detectar rojo

Esto permite ajustar la sensibilidad de la detección sin cambiar el código.

## Scripts de desarrollo

### 1) [scripts/image_processor.py](scripts/image_processor.py)

Es el núcleo funcional del procesamiento de imagen. Aquí se encuentran las funciones:

- `reduce_resolution(frame, config)`
- `process_image(frame, config)`
- `detect_red(frame, config)`

Estas funciones convierten la imagen a escala de grises, reducen resolución, aplican desenfoque gaussiano, umbral adaptativo o fijo, obtienen bordes con Canny y generan una máscara de contornos. La detección de rojo usa HSV y filtra por rango de saturación y valor.

La lógica de este archivo es la base de la implementación final; el archivo dentro del paquete ROS 2 [src/silksong_capture/silksong_capture/image_processor.py](src/silksong_capture/silksong_capture/image_processor.py) es esencialmente la misma funcionalidad preparada para ser importada por el nodo ROS.

### 2) [scripts/capture_test.py](scripts/capture_test.py)

Este script es una prueba de captura directa de pantalla. Su objetivo es verificar que el monitor y la región definidos funcionen correctamente. Hace lo siguiente:

- carga la configuración desde [config.json](config.json)
- abre un `MSS()` para obtener la captura del monitor seleccionado
- ajusta la región sumando los offsets del monitor
- convierte la imagen a `BGR`
- muestra la imagen en una ventana OpenCV
- controla el framerate con `time.time()` y `cv2.waitKey()`

Es una comprobación visual sobre si la región capturada es la correcta antes de integrarla en ROS.

### 3) [scripts/processor_test.py](scripts/processor_test.py)

Es la prueba que consolida la captura + el preprocesado. Aquí se usa la lógica de [scripts/image_processor.py](scripts/image_processor.py) para:

- procesar cada frame con `process_image()`
- mostrar imágenes de salida: original, binaria, bordes, gris y máscara roja
- combinar la detección roja con los bordes para visualizar la respuesta final

En otras palabras, este archivo es el puente entre la prueba de captura y la versión final del nodo ROS, porque demuestra que la imagen procesada es útil para detección y visualización antes de publicarla en un topic.

## Implementación final: nodo ROS 2

### [src/silksong_capture/silksong_capture/screen_publisher.py](src/silksong_capture/silksong_capture/screen_publisher.py)

Este es el punto clave del proyecto. La clase `ScreenPublisher(Node)` se encarga de:

- inicializar el nodo ROS con nombre `screen_publisher`
- cargar configuración desde [src/silksong_capture/config/config.json](src/silksong_capture/config/config.json)
- crear un publicador del tipo `sensor_msgs/Image` sobre el topic `/vision/red_mask`
- publicar la umbralizacion binaria en `/vision/binary` para alimentar al agente
- usar un temporizador para ejecutar la captura y publicación a una frecuencia definida por `fps_limit`
- capturar la región definida con `MSS`
- transformar la imagen a BGR
- procesarla usando `detect_red()` y `process_image()`
- combinar `red_mask` con `edges`
- convertir el resultado a un mensaje de imagen `mono8` mediante `CvBridge`
- publicar el mensaje en ROS 2

El flujo real es:

```text
config.json
   ↓
MSS captura region
   ↓
OpenCV BGR conversion
   ↓
detect_red() + process_image()
   ├── binary -> CvBridge -> /vision/binary (entrada del agente)
   ├── bitwise_or(mask, edges) -> /vision/red_mask
   └── detecciones -> /vision/detections
```

### [src/silksong_capture/silksong_capture/image_processor.py](src/silksong_capture/silksong_capture/image_processor.py)

Este archivo es la versión del mismo módulo de procesamiento usado por el nodo final. No es un archivo independiente del proyecto; es la implementación integrada de la lógica desarrollada en [scripts/image_processor.py](scripts/image_processor.py).

Por tanto, la relación es:

- [scripts/image_processor.py](scripts/image_processor.py): versión original / prototipo
- [src/silksong_capture/silksong_capture/image_processor.py](src/silksong_capture/silksong_capture/image_processor.py): versión reutilizada y enlazada desde el nodo ROS

El archivo final `screen_publisher.py` importa exactamente estas funciones:

```python
from .image_processor import process_image, detect_red
```

## Agente evolutivo (baseline)

El publicador de visión también envía `/vision/detections` como `std_msgs/msg/String`.
El contenido JSON incluye la posición y orientación detectadas de Hornet y una lista
de flores con sus posiciones y puntuaciones. Los topics `/vision/red_mask` y
`/vision/binary` publican respectivamente la máscara de bordes/rojo y la imagen
binaria como `sensor_msgs/msg/Image`.

El ejecutable `evolutionary_agent` combina `/vision/detections` con la máscara
binaria de `/vision/binary` y publica acciones abstractas en `/agent/action`
(`std_msgs/msg/String`). La observación incluye 10 valores de detección y una
versión reducida de la máscara de 32x18 valores normalizados. Así la política
recibe contexto visual sin tener que aprender directamente de los 57.600 píxeles
de la imagen completa. Con los parámetros por defecto, la MLP recibe 586 valores
y elige entre siete acciones: neutral, izquierda, derecha, salto, izquierda+salto,
derecha+salto y abajo+ataque.

El baseline usa una población de 10 individuos, torneo de 3, 2 élites, cruce
uniforme y mutación gaussiana. Con `episode_manager`, cada individuo se evalúa
automáticamente en un episodio:

1. `episode_manager` inicia el episodio y vigila la captura y el límite de tiempo.
2. `game_control` consume `/agent/action` y envía las teclas al juego.
3. Al detectar éxito o timeout, el supervisor publica el fitness y solicita
   reiniciar el juego con F8; después inicia el siguiente episodio.

También se puede evaluar manualmente si `episode_manager` no está ejecutándose:
inicia `/agent/start_episode` y publica `/agent/fitness` al terminar, como en
el ejemplo siguiente.

El historial se guarda en `evolution_scores.csv` y la mejor política en
`best_policy.json`, relativos al directorio desde el que se ejecuta el nodo.
Los parámetros de población, mutación, dimensiones de imagen y rutas de salida
se pueden sobrescribir como parámetros ROS 2.

Ejemplo de evaluación manual, con el publicador de visión y el agente ya
ejecutándose:

```bash
ros2 topic echo /agent/action
ros2 topic pub --once /agent/start_episode std_msgs/msg/Bool "{data: true}"
# Al terminar el episodio, envía una puntuación: los valores mayores son mejores.
ros2 topic pub --once /agent/fitness std_msgs/msg/Float32 "{data: 1.0}"
```

Repite el proceso con el juego reiniciado para cada individuo. La generación
cambia automáticamente al registrar las 10 puntuaciones.

### Arranque conjunto en Linux/X11, sin Docker

Compila el workspace una vez si aún no lo has hecho:

```bash
cd silksong_ws
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install --packages-select silksong_capture
```

Abre Silksong desde Cogfly en su estado inicial y, desde una terminal de la
misma sesión gráfica X11, ejecuta:

```bash
./start_training.sh
```

El lanzador carga ROS 2 y el workspace, inicia `screen_publisher`,
`evolutionary_agent`, `game_control` (con reinicio F8) y `episode_manager`, y
marca la salida de cada nodo con su nombre. Pulsa **F1** desde cualquier
ventana para detener todos los procesos; también se admite Ctrl+C en la
terminal. Si un nodo falla, el lanzador detiene los demás. Silksong/Cogfly no
se arrancan ni se cierran desde este script. F1 global requiere Linux/X11 y
`pynput`; no se admite Wayland.

Durante el entrenamiento, `episode_manager` informa de episodios iniciados,
fitness y finalización en su salida. `evolutionary_agent` informa del individuo
y generación, y guarda `evolution_scores.csv` y `best_policy.json` en
`silksong_ws/`.

Pruebas del núcleo (sin ROS 2):

```bash
python3 -m unittest discover -s src/silksong_capture/test -p "test_agent_core.py"
```

## Control y episodios

El nodo `game_control` convierte `/agent/action` en eventos de teclado mediante
`pynput` (Windows y Linux con X11):

- izquierda/derecha: flechas del teclado;
- salto: `Z`;
- izquierda+salto / derecha+salto: flecha lateral + `Z` simultáneamente;
- abajo+ataque: flecha abajo + `X` simultáneamente;
- neutral: no pulsa ninguna tecla.

El nodo `episode_manager` inicia episodios de 30 segundos y detecta varios
fotogramas casi negros seguidos como posible transición o muerte. Solo registra
éxito y su bonificación cuando la escena estable posterior difiere claramente
de la escena inicial; si no confirma el cambio de sala, aplica una penalización
de `-100`. Además, solo confirma éxito si el movimiento horizontal estimado
antes del fundido indica avance hacia la derecha (la sala nueva entra por la
derecha y la anterior sale por la izquierda); un cambio en sentido contrario o
sin dirección confirmable también termina el intento como fracaso.
En timeout, puntúa el desplazamiento estimado respecto al mundo a partir del
movimiento de Hornet y de la cámara, dando más peso a subir que a avanzar a la
derecha. El progreso se normaliza y limita entre 0 y 1. La clasificación espera
cinco fotogramas tras el fundido; `scene_change_threshold` (por defecto, `0.25`)
ajusta cuánto debe diferir la imagen para confirmar otra sala. Tras el reinicio
con F8, ignora los fotogramas negros y espera cinco fotogramas visibles antes de
reanudar la evaluación (`reset_warmup_frames`).

En Linux, ejecuta `game_control` desde la misma sesión gráfica X11 que el juego,
con `DISPLAY` y los permisos de acceso al servidor X disponibles. Wayland no está
incluido en el soporte previsto; la inyección de teclado de `pynput` depende de
X11.

Para ejecutar los tres nodos principales:

```bat
ros2 run silksong_capture screen_publisher
ros2 run silksong_capture evolutionary_agent
ros2 run silksong_capture episode_manager
ros2 run silksong_capture game_control
```

Para reiniciar cada episodio en el mismo punto, instala
[DebugMod para Silksong](https://thunderstore.io/c/hollow-knight-silksong/p/hk_speedrunning/DebugMod/).
Se recomienda instalarlo con [Cogfly](https://ambershadow.dev/cogfly/download).
En el juego, crea un *savestate* en el punto inicial que quieres repetir y asigna
la función de cargar ese estado a `F8` desde el menú de teclas de DebugMod (abre
su interfaz con `F2`). El supervisor enviará `F8` al terminar cada episodio.

Ejecuta `game_control` con `reset_keys` configurado en `f8`:

```bat
ros2 run silksong_capture game_control --ros-args -p reset_keys:=[f8]
```

Importante: cargar un *savestate* de DebugMod sobrescribe el archivo de guardado
del juego y no tiene deshacer. Haz una copia de seguridad del guardado antes de
usarlo. `F8` solo funcionará si está asignado a cargar el estado en DebugMod.

## Package ROS 2

La estructura del paquete se define en:

- [src/silksong_capture/setup.py](src/silksong_capture/setup.py)
- [src/silksong_capture/package.xml](src/silksong_capture/package.xml)

Aquí se registran:

- el nombre del paquete: `silksong_capture`
- las dependencias ROS `rclpy`, `sensor_msgs`, `std_msgs`, `cv_bridge` y `ament_index_python`
- los entry points `screen_publisher` y `evolutionary_agent`

Esto permite ejecutar el nodo como un executable de ROS 2 con un comando como:

```bash
ros2 run silksong_capture screen_publisher
```

## Relación entre pruebas y implementación final

El desarrollo del proyecto sigue este patrón:

- [scripts/capture_test.py](scripts/capture_test.py): validación del acceso a la captura de pantalla
- [scripts/processor_test.py](scripts/processor_test.py): validación del preprocesado y la detección visual
- [scripts/image_processor.py](scripts/image_processor.py): funciones reutilizables de transformación y detección
- [src/silksong_capture/silksong_capture/screen_publisher.py](src/silksong_capture/silksong_capture/screen_publisher.py): integración final en ROS 2 con publicación de topic

La implementación final es, por tanto, una evolución de lo que se probó en los scripts: la misma lógica de visión, pero encapsulada en un nodo de ROS 2 que publica en `/vision/red_mask`.

## Cómo lanzar y probar el proyecto

### 1) Ejecutar los scripts de prueba con Python 3

Los prototipos de desarrollo se pueden ejecutar directamente desde la raíz del proyecto usando Python 3. Si existe un entorno virtual del proyecto, primero se activa:

```bash
cd /media/pegaso/4C22A6E222A6D06E2/I.Computadores/Robótica/silksong_ws
source .venv/bin/activate
python3 scripts/capture_test.py
```

Y para la prueba de procesamiento:

```bash
cd /media/pegaso/4C22A6E222A6D06E2/I.Computadores/Robótica/silksong_ws
source .venv/bin/activate
python3 scripts/processor_test.py
```

Si además quieres ejecutar pruebas unitarias o de validación con Python, se puede lanzar desde el paquete o desde la carpeta del proyecto usando `pytest`:

```bash
cd /media/pegaso/4C22A6E222A6D06E2/I.Computadores/Robótica/silksong_ws
source .venv/bin/activate
python3 -m pytest
```

En este repositorio, la lógica de visualización y detección se ha validado de manera manual con estos scripts antes de integrarlo en ROS 2.

### 2) Activar el entorno virtual y ejecutar el proyecto

La práctica recomendada es entrar al entorno virtual antes de lanzar cualquiera de los scripts o pruebas:

```bash
cd /media/pegaso/4C22A6E222A6D06E2/I.Computadores/Robótica/silksong_ws
source .venv/bin/activate
```

Una vez activo, puedes ejecutar cualquiera de los prototipos manualmente con `python3` como se mostró antes.

### 3) Lanzar la versión final con ROS 2

La implementación final se ejecuta como un nodo ROS 2 del paquete `silksong_capture`.

Primero se compila el workspace si hace falta:

```bash
cd /media/pegaso/4C22A6E222A6D06E2/I.Computadores/Robótica/silksong_ws
source /opt/ros/<distro>/setup.bash
colcon build
source install/setup.bash
```

Y después se lanza el publicador:

```bash
ros2 run silksong_capture screen_publisher
```

Esto empezará a capturar la región configurada, procesar la imagen y publicar el resultado en los topics:

```text
/vision/red_mask
/vision/detections
```

### 4) Ver la imagen publicada

En sistemas donde está instalado `rqt_image_view`, abre otra terminal y ejecuta:

```bash
source /opt/ros/<distro>/setup.bash
ros2 run rqt_image_view rqt_image_view
```

En `rqt_image_view`, selecciona `/vision/red_mask` para ver la máscara de
bordes/rojo o `/vision/binary` para ver la imagen binaria que recibe el agente.

En el entorno nativo de Windows con Pixi, el paquete `rqt_image_view` puede no estar disponible. Este workspace incluye un visor OpenCV que muestra el mismo topic:

```bat
ros2 run silksong_capture image_viewer
```

El visor muestra `/vision/red_mask` por defecto. Para inspeccionar la entrada
binaria del agente:

```bat
ros2 run silksong_capture image_viewer --ros-args -p image_topic:=/vision/binary
```

Para mostrar la captura en color:

```bat
ros2 run silksong_capture image_viewer --ros-args -p image_topic:=/vision/screen
```

Esto permite comprobar visualmente la captura y el procesamiento en tiempo real.

## Resumen

El proyecto es una arquitectura de visión por computador aplicada a una captura de pantalla. Comienza con pruebas artesanales en Python para validar la captura y la detección, y termina con un nodo ROS 2 que publica la máscara detectada para que otros nodos la consuman.

Los archivos clave son:

- [scripts/capture_test.py](scripts/capture_test.py)
- [scripts/processor_test.py](scripts/processor_test.py)
- [scripts/image_processor.py](scripts/image_processor.py)
- [src/silksong_capture/silksong_capture/image_processor.py](src/silksong_capture/silksong_capture/image_processor.py)
- [src/silksong_capture/silksong_capture/screen_publisher.py](src/silksong_capture/silksong_capture/screen_publisher.py)
- [src/silksong_capture/config/config.json](src/silksong_capture/config/config.json)

Si se quiere entender el proyecto completo, el orden recomendado es:

1. leer la configuración
2. revisar el procesamiento de imagen
3. estudiar los tests de desarrollo
4. terminar en el publicador ROS 2 final
