import numpy as np
from picobuild import Extension, cythonize, find_packages, setup

_CYTHON_ARGS = [
    "-O3",
    "-march=native",
    "-Wno-unused-function",
    "-Wno-unused-variable",
]

extensions = cythonize(
    [
        Extension(
            "tv_research.indicators._ofif",
            ["src/tv_research/indicators/_ofif.pyx"],
            include_dirs=[np.get_include()],
            extra_compile_args=_CYTHON_ARGS,
            language="c",
        ),
        Extension(
            "tv_research.indicators._atr",
            ["src/tv_research/indicators/_atr.pyx"],
            include_dirs=[np.get_include()],
            extra_compile_args=_CYTHON_ARGS,
            language="c",
        ),
        Extension(
            "tv_research.sim._engine",
            ["src/tv_research/sim/_engine.pyx"],
            include_dirs=[np.get_include()],
            extra_compile_args=_CYTHON_ARGS,
            language="c",
        ),
        Extension(
            "tv_research.indicators._volume_profile",
            ["src/tv_research/indicators/_volume_profile.pyx"],
            include_dirs=[np.get_include()],
            extra_compile_args=_CYTHON_ARGS,
            language="c",
        ),
        Extension(
            "tv_research.sim._inventory_engine",
            ["src/tv_research/sim/_inventory_engine.pyx"],
            include_dirs=[np.get_include()],
            extra_compile_args=_CYTHON_ARGS,
            language="c",
        ),
    ],
    compiler_directives={
        "language_level": 3,
        "boundscheck": False,
        "wraparound": False,
        "cdivision": True,
        "nonecheck": False,
    },
)

if __name__ == "__main__":
    setup(
        packages=find_packages(where="src"),
        package_dir={"": "src"},
        ext_modules=extensions,
    )
