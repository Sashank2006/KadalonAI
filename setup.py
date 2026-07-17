from setuptools import setup, find_packages

setup(
    name="kadalonai",
    version="1.0.0",
    description="Underwater threat detection using image enhancement and deep learning",
    author="Sashank",
    author_email="your.email@example.com",
    url="https://github.com/Sashank2006/KadalonAI",
    packages=find_packages(),
    python_requires=">=3.8",
    install_requires=[
        "ultralytics>=8.4.95",
        "torch>=2.0.0",
        "opencv-python>=4.8.0",
        "numpy>=1.24.0",
        "matplotlib>=3.7.0",
        "pyyaml>=6.0",
    ],
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
)
