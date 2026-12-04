from pathlib import Path

from setuptools import find_packages, setup
package_name = 'silksong_capture'
template_names = [
    'standR.png',
    'standL.png',
    'standBinR.png',
    'standBinL.png',
    'flower.png',
    'flowerBin.png',
    'flowerRed.png',
    'exit_right.png',
    'exit_left.png',
]
template_paths = [
    '../../templates/' + name
    for name in template_names
    if Path('../../templates/' + name).is_file()
]

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', ['config/config.json']),
        ('share/' + package_name + '/templates',
            template_paths),
    ],
    install_requires=['setuptools', 'mss', 'numpy', 'opencv-python', 'pynput'],
    zip_safe=True,
    maintainer='pegaso',
    maintainer_email='pegasojuegos@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'screen_publisher = silksong_capture.screen_publisher:main',
            'image_viewer = silksong_capture.image_viewer:main',
            'evolutionary_agent = silksong_capture.agent.agent_node:main',
            'game_control = silksong_capture.agent.control_node:main',
            'episode_manager = silksong_capture.agent.episode_node:main',
        ],
    },
)
