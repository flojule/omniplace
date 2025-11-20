from setuptools import find_packages, setup

package_name = 'OmniPlace'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/config', [
            'config/yolo.rviz',
            'config/best.pt',
        ]),
        ('share/' + package_name + '/launch', [
            'launch/yolo.launch.xml',
        ]),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Aravind Ramaswami',
    maintainer_email='aravindramaswami2030@u.northwestern.edu',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'yolo = OmniPlace.yolo:main',
            'callibration_node = OmniPlace.camera_callibration:main',
        ],
    },
)
