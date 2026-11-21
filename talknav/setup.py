from glob import glob

from setuptools import find_packages, setup

package_name = "talknav"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    package_data={"talknav.web": ["index.html"], "talknav.benchmark": ["commands.yaml"]},
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools", "PyYAML"],
    zip_safe=True,
    maintainer="TalkNav maintainer",
    maintainer_email="you@example.com",
    description="TalkNav: talk to a mobile robot. LLM planning with a safety validator, semantic map, Nav2 skills.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={"console_scripts": [
        "agent = talknav.nodes.agent_node:main",
        "sim_detector = talknav.nodes.sim_detector:main",
        "yolo_detector = talknav.nodes.yolo_detector:main",
        "chat = talknav.nodes.chat:main",
        "benchmark = talknav.benchmark.runner:main",
        "demo = talknav.demo:main",
    ]},
)
