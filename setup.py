"""
setup.py for the CMB (Cross-Modal Concept Binding) package.
"""

from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

setup(
    name="cmb-anxiety",
    version="1.0.0",
    author="Rishi Raj, Dr. Muneeswaran Packiaraj",
    author_email="rishi_m240435cs@nitc.ac.in",
    description=(
        "Cross-Modal Concept Binding (CMB) Framework for "
        "Accessible Multimodal Anxiety Severity Assessment"
    ),
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/rishiraj/cmb-anxiety",
    packages=find_packages(exclude=["tests*", "examples*", "docs*"]),
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "numpy>=1.23.0",
        "scipy>=1.9.0",
        "scikit-learn>=1.1.0",
        "pyyaml>=6.0",
        "tqdm>=4.64.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.0",
            "pytest-cov",
            "black",
            "isort",
            "flake8",
        ],
        "viz": [
            "matplotlib>=3.5.0",
            "seaborn>=0.12.0",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
    ],
    keywords=[
        "multimodal learning",
        "anxiety assessment",
        "cross-modal attention",
        "affective computing",
        "mental health",
        "accessible healthcare",
    ],
)
