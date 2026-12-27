from setuptools import setup, find_packages

setup(
    name="vector_vision",
    version="0.0.1",
    author="Yoav Rozov",
    description="Pipeline for creating a lookup table for FRC Apriltags",
    long_description="Pipeline for creating a lookup table for FRC Apriltags, uses NVIDIA Warp for GPU acceleration",
    packages=find_packages(include=["vector_vision", "vector_vision.*"]),
    package_data={"vector_vision": ["field_layouts/*.json"]},
    install_requires=["matplotlib", "numpy", "opencv-python", "PyYAML", "scipy", "warp-lang"],
    extras_require={"test": ["pytest"]},
    entry_points={"console_scripts": ["vector-vision=vector_vision.cli:main"]},
    python_requires=">=3.10",
)