from setuptools import find_packages, setup

setup(
    name="order-management-co-pilot",
    version="0.1.0",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
    python_requires=">=3.10",
)
