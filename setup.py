"""
Setup script for SIGMA-VL package.
SIGMA-VL: SigLIP + Gemma Vision-Language Architecture
"""
from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="sigma-vl",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="SIGMA-VL: Vision-Language Models from Scratch - SigLIP + Gemma Architecture",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/imcoza/SIGMA-VL",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.10",
    install_requires=requirements,
    extras_require={
        "dev": [
            "pytest>=7.4.3",
            "pytest-cov>=4.1.0",
            "black>=23.12.0",
            "flake8>=6.1.0",
            "mypy>=1.7.1",
        ],
        "api": [
            "fastapi>=0.104.1",
            "uvicorn[standard]>=0.24.0",
            "python-multipart>=0.0.6",
        ],
        "quantization": [
            "bitsandbytes>=0.41.3",
        ],
    },
    entry_points={
        "console_scripts": [
            "sigma-vl-infer=inference_enhanced:main",
            "sigma-vl-train=train:main",
            "sigma-vl-api=api_server:main",
        ],
    },
)





