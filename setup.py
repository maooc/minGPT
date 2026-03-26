from setuptools import setup, find_packages

setup(
    name='minGPT',
    version='0.1.0',
    author='Andrej Karpathy, restructured by PyTorch Engineering',
    packages=find_packages(),
    description='A PyTorch re-implementation of GPT - restructured version',
    license='MIT',
    install_requires=[
        'torch>=2.0.0',
        'numpy>=1.21.0',
        'regex>=2022.10.31',
        'requests>=2.28.0',
        'PyYAML>=6.0',
        'tqdm>=4.64.0',
    ],
    extras_require={
        'dev': [
            'pytest>=7.0.0',
            'pytest-cov>=4.0.0',
        ],
        'transformers': [
            'transformers>=4.25.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'mingpt=main:main',
        ],
    },
    python_requires='>=3.8',
)
