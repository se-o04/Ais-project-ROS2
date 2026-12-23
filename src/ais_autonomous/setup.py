from glob import glob

from setuptools import find_packages, setup

NAME = 'ais_autonomous'
NODES = ['simulator', 'localization', 'vision', 'obstacle', 'planner', 'behavior',
         'controller', 'safety', 'yolo']

setup(
    name=NAME,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', [f'resource/{NAME}']),
        (f'share/{NAME}', ['package.xml']),
        (f'share/{NAME}/launch', glob('launch/*.py')),
        (f'share/{NAME}/config', glob('config/*.yaml')),
        (f'share/{NAME}/rviz', glob('rviz/*.rviz')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='se-o04',
    maintainer_email='se-o04@users.noreply.github.com',
    description='ROS2 자율주행 기본 스택',
    license='TODO: License declaration',
    entry_points={'console_scripts': [
        f'{n}_node = {NAME}.nodes.{n}_node:main' for n in NODES]},
)
