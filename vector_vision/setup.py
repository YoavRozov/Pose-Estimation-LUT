from setuptools import setup, find_packages

setup(
    name="vector_vision",
    version="0.0.1",
    author="Yoav Rozov",
    description="Pipeline for creating a lookup table for FRC Apriltags",
    long_description="Pipeline for creating a lookup table for FRC Apriltags, uses NVIDIA Warp for GPU acceleration",
    packages=find_packages(),
    install_requires=[],
    python_requires=">=3.10",
)