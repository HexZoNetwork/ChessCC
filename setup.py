from setuptools import setup, Extension
import pybind11

chess_engine_module = Extension(
    'chess_engine',
    sources=['chess_engine.cpp'],
    include_dirs=[pybind11.get_include()],
    language='c++',
    extra_compile_args=['-std=c++11'],
)

setup(
    name='chess_engine',
    version='1.0',
    description='C++ Chess Engine Module',
    ext_modules=[chess_engine_module],
)
