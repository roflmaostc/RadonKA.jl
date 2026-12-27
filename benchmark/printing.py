"""
Tomographic volumetric printing with Dr.TVAM. `printing.jl` does the same for RadonKA.jl. Requires a NVIDIA GPU.

    python printing.py [full]

Each pattern of the projector consists of parallel rays with the size of one pixel, and the resin absorbs the light.
- index matched: the vial is within a bath with the same refractive index, so the rays are straight
- vial: glass vial in air. The rays are refracted

Prints the time to calculate the absorbed dose from the patterns ("print"), and the time for the gradient ("adjoint").
Reflections are neglected and nothing is scattered, so both programs simulate the same. Dr.TVAM either uses one ray through the center
of each pixel (regular), or random positions.
The dose of a smooth pattern is saved in `results/`, and compared by `printing.jl`.
"""
import sys
import time
from importlib.metadata import version

import drtvam  # selects the variant of Mitsuba
import numpy as np
import drjit as dr
import mitsuba as mi
from drtvam.geometry import geometries

N, NZ, N_ANGLES = (511, 100, 500) if "full" in sys.argv else (255, 16, 200)
N_GLASS = N_RESIN = 1.5
ABSORPTION = 1 / (0.7 * N)


def scene(kind):
    """returns the scene and the number of projector pixels"""
    radius = (N - 1) // 2 + 0.5
    medium = {"ior": N_RESIN, "extinction": ABSORPTION, "albedo": 0.0}
    if kind == "index matched":
        n_pixels = N
        vial = geometries["index_matched"]({"medium": medium, "r": radius, "height": 4.0 * NZ})
    else:
        # thickness of the glass: 2 % of N
        n_pixels = 2 * round(1.02 * N / 2) + 1
        vial = geometries["cylindrical"]({"medium": medium, "r_int": radius, "r_ext": radius + 0.02 * N, "ior": N_GLASS, "height": 4.0 * NZ})
    return mi.load_dict({
        "type": "scene",
        "projector": {"type": "collimated", "n_patterns": N_ANGLES, "resx": n_pixels, "resy": NZ, "pixel_size": 1.0,
                      "motion": "circular", "distance": 4.0 * N},
        "sensor": {"type": "dda", "to_world": mi.ScalarTransform4f().scale(mi.ScalarPoint3f(N, N, NZ)),
                   "film": {"type": "vfilm", "resx": N, "resy": N, "resz": NZ}},
    } | vial.to_dict()), n_pixels


def minimum_time(f):
    f(), f()
    times = []
    for _ in range(6):
        dr.sync_thread()
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return f"{1000 * min(times):.1f} ms"


print(f"({N}, {N}, {NZ}), {N_ANGLES} angles, Dr.TVAM {version('drtvam')}, Mitsuba {version('mitsuba')}\n")
print("| Geometry | Rays per pixel | Print | Adjoint |")
print("|----------|----------------|-------|---------|")
for kind in ("index matched", "vial"):
    s, n_pixels = scene(kind)
    regular, random = (mi.load_dict({"type": "volumeintegrator", "max_depth": 8, "rr_depth": 8, "transmission_only": True,
                                     "regular_sampling": is_regular}) for is_regular in (True, False))
    params = mi.traverse(s)
    key = "projector.active_data"

    # smooth pattern which is different for each angle, see `printing.jl`
    h = np.arange(n_pixels)[None] - (n_pixels - 1) / 2
    angles = 2 * np.pi * np.arange(N_ANGLES)[:, None] / N_ANGLES
    pattern = (1 + 0.6 * np.cos(18 * h / N + 3 * angles)) * np.exp(-(h / (0.35 * N)) ** 4)
    params[key] = mi.Float(np.repeat(pattern[:, None], NZ, 1).astype(np.float32).ravel())
    params.update()
    dose = mi.render(s, integrator=regular, spp=1).numpy()[..., 0]
    dose[NZ // 2].astype("<f4").tofile(f"results/drtvam_{kind.replace(' ', '_')}_{N}.dose")

    dr.enable_grad(params[key])
    params.update()
    ones = dr.ones(mi.TensorXf, (NZ, N, N, 1))
    dr.eval(ones)

    for name, integrator, spp in (("1, regular", regular, 1), ("1, random", random, 1), ("4, random", random, 4)):
        def forward():
            dr.eval(mi.render(s, integrator=integrator, spp=spp))
            dr.sync_thread()

        def adjoint():
            dr.clear_grad(params[key])
            integrator.render_backward(s, params, ones, sensor=s.sensors()[0], spp=spp)
            dr.eval(dr.grad(params[key]))
            dr.sync_thread()

        print(f"| {kind} | {name} | {minimum_time(forward)} | {minimum_time(adjoint)} |", flush=True)
