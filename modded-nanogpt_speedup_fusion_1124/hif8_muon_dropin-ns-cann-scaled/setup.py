from setuptools import find_namespace_packages, setup

setup(
    name="hif8-muon-dropin",
    version="0.2.4",
    description="Pangu Muon adapters and native-quantized fused HiF8+INT16 master codecs",
    python_requires=">=3.8",
    packages=find_namespace_packages(include=["hif8_muon_dropin*", "nano_gpt"], exclude=["*.__pycache__*"]),
    package_data={"nano_gpt": ["LICENSE", "README.md", "run.sh", "configs/*.json",
                               "archive/input_20261123/*.py"]},
    include_package_data=True,
    install_requires=["numpy", "sympy", "rich"],
    entry_points={"console_scripts": ["hif8-muon=hif8_muon_dropin.__main__:main"]},
)
