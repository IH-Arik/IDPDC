"""
Setup script for IDPDC package.
"""

from setuptools import setup, find_packages

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="idpdc",
    version="1.0.0",
    author="Research Team",
    author_email="research@example.com",
    description="Interpretable and Lightweight EfficientViT-Based Framework for Plant Disease Classification",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/IH-Arik/IDPDC",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Agriculture",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=6.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "jupyter>=1.0.0",
        ],
        "explainability": [
            "captum>=0.5.0",
            "grad-cam>=1.4.0",
        ],
        "analysis": [
            "scipy>=1.7.0",
            "plotly>=5.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "idpdc-train=src.cli.train:main",
            "idpdc-evaluate=src.cli.evaluate:main",
            "idpdc-predict=src.cli.predict:main",
        ],
    },
)
