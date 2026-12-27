"""
Creates `references.toml`, the results of other libraries for a few small problems. `references.jl` compares RadonKA.jl with them.
The file is part of the repository, so Python is not required for the tests. To create it again:

    pip install numpy scipy scikit-image astra-toolbox        # or use the environment of benchmark/run.sh setup cpu
    python test/references.py

- ASTRA (projector `line`) calculates the intersection length of each ray with each pixel as RadonKA.jl. Both have to agree up to rounding errors.
- scikit-image and SciPy rotate the image with a linear interpolation, and sum it up. They only agree approximately, for a smooth image.
"""
from pathlib import Path

import astra
import numpy as np
import scipy
import skimage
from scipy.ndimage import rotate
from skimage.transform import iradon, radon

ANGLES = np.array([0.0, 0.3, 0.7853, 1.2, 1.9, 2.6, 3.5, 4.4, 5.9])
# image and detector for ASTRA. Distance of the source and the detector to the center for the fan beam
SIZE, N_DETECTOR, SOURCE, DETECTOR = (12, 17), 19, 30.0, 14.0
# smooth image: size, and amplitude, position and σ of Gaussians
N, BLOBS = 65, [(1.0, 6.0, 3.0, 5.0), (0.7, -11.0, 8.0, 4.0), (0.5, 3.0, -14.0, 6.0)]
FBP_ANGLES = np.linspace(0, np.pi, 120, endpoint=False)


def write(file, section, digits=8, **arrays):
    file.write(f"\n[{section}]\n")
    for name, value in arrays.items():
        value = np.asarray(value)
        number = lambda x: repr(float(f"{x:.{digits}g}"))
        row = lambda r: "[" + ", ".join(map(number, r)) + "]"
        text = number(value) if value.ndim == 0 else row(value) if value.ndim == 1 else "[" + ",\n  ".join(map(row, value)) + "]"
        file.write(f"{name} = {text}\n")


def astra_line(geometry, img, sinogram):
    volume = astra.create_vol_geom(*img.shape)
    if geometry == "parallel":
        projector = astra.create_projector("line", astra.create_proj_geom("parallel", 1.0, N_DETECTOR, ANGLES), volume)
    else:
        projection = astra.create_proj_geom("fanflat", 1.3, N_DETECTOR, ANGLES, SOURCE, DETECTOR)
        projector = astra.create_projector("line_fanflat", projection, volume)
    operator = astra.OpTomo(projector)
    return operator.FP(img), operator.BP(sinogram)


rng = np.random.default_rng(0)
img = rng.integers(0, 10, SIZE).astype(np.float32)
sinogram = rng.integers(0, 10, (len(ANGLES), N_DETECTOR)).astype(np.float32)

# 0 outside of the circle, up to rounding errors
x = np.arange(N) - N // 2
smooth = sum(a * np.exp(-((x[:, None] - x0) ** 2 + (x[None] - y0) ** 2) / (2 * s**2)) for a, x0, y0, s in BLOBS)

# All matrices are stored row by row. Shape of the sinograms: (angles, detector)
with open(Path(__file__).with_name("references.toml"), "w") as file:
    file.write(f"# Created by references.py with ASTRA {astra.__version__}, scikit-image {skimage.__version__}, SciPy {scipy.__version__}\n")
    write(file, "astra", angles=ANGLES, img=img, sinogram=sinogram, source=SOURCE, detector=DETECTOR, spacing=1.3)
    for geometry in ("parallel", "fan"):
        radon_img, backproject_sinogram = astra_line(geometry, img, sinogram)
        write(file, f"astra.{geometry}", radon=radon_img, backproject=backproject_sinogram)
    write(file, "smooth", angles=ANGLES, blobs=BLOBS, N=N, fbp_angles=FBP_ANGLES)
    write(file, "smooth.scikit-image", 5, radon=radon(smooth, np.rad2deg(ANGLES), circle=True).T,
          fbp=iradon(radon(smooth, np.rad2deg(FBP_ANGLES), circle=True), np.rad2deg(FBP_ANGLES), circle=True)[::4, ::4])
    write(file, "smooth.scipy", 5, radon=[rotate(smooth, -np.rad2deg(a), reshape=False, order=1).sum(axis=0) for a in ANGLES])
