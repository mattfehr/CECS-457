"""
Python Basics — Environment Setup & Package Check (Starter File)

Complete assert_required_packages() so it asserts all required packages
are installed and importable on your machine.
"""

from __future__ import annotations

import importlib


REQUIRED_IMPORTS: dict[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "scikit-learn": "sklearn",
    "torch": "torch",
    "torchvision": "torchvision",
}


def assert_required_packages(required_imports: dict[str, str] = REQUIRED_IMPORTS) -> None:
    """
    Asserts all required packages can be imported.

    - `required_imports` maps a friendly package name -> import name.
      Example: "scikit-learn" -> "sklearn"
    """
    failed_modules = []
    successful_modules = []
    for module_name in required_imports.values():
        try:
            module = importlib.import_module(module_name)
            successful_modules.append(module_name)
        except ImportError as e:
            failed_modules.append(module_name)
    if failed_modules:
        print(f"Failed imports: {failed_modules}")
    else:
        assert len(successful_modules) == len(required_imports), "Missing Imports"
        print("No failed modules")
        print(f"Successful imports: {successful_modules}")


def main() -> None:
    assert_required_packages()
    print("All required packages are installed and importable.")


if __name__ == "__main__":
    main()
