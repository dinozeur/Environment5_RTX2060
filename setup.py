from setuptools import setup, find_packages

setup(
    name="gui-agents",
    version="0.3.1",
    description="A library for creating general purpose GUI agents using multimodal LLMs.",
    author="Simular AI",
    author_email="eric@simular.ai",
    packages=find_packages(),
    python_requires=">=3.9, <=3.12",
)

