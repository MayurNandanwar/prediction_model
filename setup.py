from pathlib import Path
from setuptools import setup, find_packages

HERE = Path(__file__).parent.resolve()
README = (HERE / "README.md").read_text(encoding="utf-8") if (HERE / "README.md").exists() else ""

setup(
    name="wine-prediction",
    version="0.1.0",
    description="Wine quality prediction application",
    long_description=README,
    long_description_content_type="text/markdown",
    author="mayur",
    author_email="mnandanwar0@gmail.com",
    python_requires=">=3.11",

    # Only real Python packages (folders with __init__.py) are included.
    # mlruns/ is experiment-tracking output, so it is left out on purpose.
    packages=find_packages(include=["config", "config.*",
                                    "processing", "processing.*",
                                    "trained_model", "trained_model.*"]),

    # Include non-Python files (model artifacts, YAML configs) listed in MANIFEST.IN
    include_package_data=True,

    install_requires=[
        "numpy>=2.4",
        "pandas>=3.1",
        "scikit-learn>=1.9",
        "scipy>=1.17",
        "joblib>=1.6",
        "pyyaml>=6.0",
        "mlflow>=3.0",
    ],

    extras_require={
        "dev": ["pytest"], # remove if the app is not a web app
        "app": ["streamlit>=1.40"],
    },

    # Adjust "processing.main:main" to your real entry-point module and function.
    entry_points={
        "console_scripts": [
            "wine-train=trained_model.train:train_model",
            "wine-predict-one=trained_model.predict:predict_one_cli",
        ],
    },

    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
)
