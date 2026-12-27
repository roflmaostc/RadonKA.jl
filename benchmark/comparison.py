"""
Benchmark of ASTRA, torch-radon, TIGRE and LEAP (GPU), and of ASTRA, scikit-image and SciPy (CPU). `comparison.jl` does the same for RadonKA.jl.

    python comparison.py gpu [full]        # torch-radon, ASTRA, TIGRE
    python comparison.py leap [full]
    python comparison.py cpu [full]

`run.sh` installs the libraries and runs everything. Libraries which are not installed are skipped.
Without `full`, small arrays are used. A size is skipped if it might need more than half of the free memory.

All GPU libraries get and return arrays which are already on the GPU, so no transfer between CPU and GPU is included.
Besides the time, the script prints
- error:    relative error of the sinogram of Gaussians with respect to the analytical solution. This also shows that the geometry is correct.
- mismatch: |<Ax, Ax> - <x, BAx>| / <Ax, Ax> for normally distributed x. 0 if the backprojection B is the adjoint of the projection A.
"""
import sys
import time

import numpy as np

FULL = "full" in sys.argv
# (N, Nz) for Nz images with the size (N, N). The same as in `common.jl`
SIZES = [(1920, 1), (512, 100)] if FULL else [(512, 1), (256, 32)]
CONE_SIZES = [(512, 100), (256, 256)] if FULL else [(128, 64)]
N_ANGLES = 500 if FULL else 200
ANGLES = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False).astype(np.float32)
# Gaussians: amplitude, x, y, σ. Relative to the size of the image
BLOBS = [(1.0, 0.1, 0.05, 0.05), (0.7, -0.2, 0.15, 0.03), (0.5, 0.05, -0.25, 0.08)]
# for the cone beam: amplitude, x, y (relative to N), z, σ (relative to Nz)
CONE_BLOBS = [(1.0, 0.1, 0.05, 0.1, 0.08), (0.7, -0.2, 0.15, -0.15, 0.05), (0.5, 0.05, -0.25, 0.05, 0.07)]


def fan(N):
    """distance of the source and the detector to the center, number of detector pixels"""
    return 2 * N, N, 2 * N


def phantom_cone(N, Nz):
    x, z = np.arange(N) - (N - 1) / 2, np.arange(Nz) - (Nz - 1) / 2
    g = lambda x, x0, s: np.exp(-((x - x0) ** 2) / (2 * (s * Nz) ** 2)).astype(np.float32)
    return sum(a * g(z, z0 * Nz, s)[:, None, None] * g(x, y0 * N, s)[:, None] * g(x, x0 * N, s) for a, x0, y0, z0, s in CONE_BLOBS)


def error_cone(sinogram, N, Nz):
    """sinogram: (angles, rows, columns). Only some angles are compared"""
    source, detector, n = fan(N)
    m = 2 * Nz
    every = slice(None, None, len(ANGLES) // 10)

    def analytical(sign, flip_u, flip_v, offset):
        α = (sign * ANGLES[every] + offset)[:, None, None]
        u = (np.arange(n) - (n - 1) / 2)[None, None] * (-1 if flip_u else 1)
        v = (np.arange(m) - (m - 1) / 2)[None, :, None] * (-1 if flip_v else 1)
        s, c, D = np.sin(α), np.cos(α), source + detector
        length = np.sqrt(D**2 + u**2 + v**2)
        result = 0
        for a, x0, y0, z0, σ in CONE_BLOBS:
            σ = σ * Nz
            # position in the rotated coordinate system: distance to the source along the axis, and the other two
            p, q, r = source - N * (x0 * c + y0 * s), N * (y0 * c - x0 * s), Nz * z0
            along = (p * D + q * u + r * v) / length
            result = result + a * np.sqrt(2 * np.pi) * σ * np.exp(-np.maximum(p**2 + q**2 + r**2 - along**2, 0) / (2 * σ**2))
        return result

    y = sinogram[every]
    candidates = (analytical(sign, flip_u, flip_v, k * np.pi / 2) for sign in (1, -1) for flip_u in (0, 1) for flip_v in (0, 1) for k in range(4))
    return min(np.linalg.norm(y - c) / np.linalg.norm(c) for c in candidates)


def phantom(N, Nz):
    x = np.arange(N) - (N - 1) / 2
    X, Y = np.meshgrid(x, x)
    img = sum(a * np.exp(-((X - x0 * N) ** 2 + (Y - y0 * N) ** 2) / (2 * (s * N) ** 2)) for a, x0, y0, s in BLOBS)
    return np.repeat(img[None].astype(np.float32), Nz, axis=0)


def analytical(N, geometry, sign, flip, offset):
    """Sinogram (angles, detector) for the different conventions of the libraries"""
    α = sign * ANGLES[:, None] + offset
    if geometry == "parallel":
        h = np.arange(N)[None] - (N - 1) / 2
        if flip:
            h = -h
    else:
        source, detector, n = fan(N)
        u = np.arange(n)[None] - (n - 1) / 2
        if flip:
            u = -u
        γ = np.arctan(u / (source + detector))
        h, α = source * np.sin(γ), α + γ
    return sum(a * np.sqrt(2 * np.pi) * s * N * np.exp(-(h - N * (x0 * np.cos(α) + y0 * np.sin(α))) ** 2 / (2 * (s * N) ** 2))
               for a, x0, y0, s in BLOBS)


def error(sinogram, N, geometry):
    candidates = (analytical(N, geometry, sign, flip, k * np.pi / 2) for sign in (1, -1) for flip in (0, 1) for k in range(4))
    return min(np.linalg.norm(sinogram - c) / np.linalg.norm(c) for c in candidates)


def enough_memory(N, Nz, gpu, cone=False):
    """False if more than half of the free memory of the computer or the GPU might be required"""
    # The cone beam has twice as many rows. There is no loop with copies, so fewer arrays are required
    required = 5 * 4 * (N**2 + 4 * N * N_ANGLES) * Nz if cone else 12 * 4 * (N**2 + 2 * N * N_ANGLES) * Nz
    with open("/proc/meminfo") as file:
        free = next(int(line.split()[1]) * 1024 for line in file if line.startswith("MemAvailable"))
    if gpu:
        import torch
        free = min(free, torch.cuda.mem_get_info()[0])
    if required < free / 2:
        return True
    print(f"Skip ({N}, {N}, {Nz}): requires up to {required / 2**30:.1f} GB, but only {free / 2**30:.1f} GB are free", file=sys.stderr)
    return False


def minimum_time(f, sync, budget=2):
    def call():
        t = time.perf_counter()
        f()
        sync()
        return time.perf_counter() - t

    warmup = call()
    if warmup > 20:
        return warmup
    times = [call()]
    while len(times) < 3 or (sum(times) < budget and len(times) < 50):
        times.append(call())
    return min(times)


def report(name, geometry, N, Nz, t_radon, t_back, err, mismatch):
    t_radon, t_back = (f"{1000 * t:.1f} ms" if t < 1 else f"{t:.2f} s" for t in (t_radon, t_back))
    print(f"| ({N}, {N}{'' if Nz == 1 else f', {Nz}'}) | {geometry} | {name} | {t_radon} | {t_back} | {err:.1e} | {mismatch:.1e} |", flush=True)


# ---------------------------------------------------------------------------------------------------
# Each function returns the projection and the backprojection. Shape of the image: (Nz, N, N)

def torch_radon_operators(N, Nz, geometry):
    """slices are the batch dimension"""
    import torch
    import torch_radon
    if geometry == "cone":
        source, detector, n = fan(N)
        volume = torch_radon.Volume3D()
        volume.set_size(Nz, N, N)
        radon = torch_radon.ConeBeam(n, torch.tensor(ANGLES, device="cuda"), source, detector, 2 * Nz, 1.0, 1.0, volume=volume)
        # shape of the sinogram (angles, rows, columns)
        return radon.forward, radon.backward, lambda y: y
    volume = torch_radon.Volume2D()
    volume.set_size(N, N)
    angles = torch.tensor(ANGLES, device="cuda")
    if geometry == "parallel":
        radon = torch_radon.ParallelBeam(N, angles, volume=volume)
    else:
        source, detector, n = fan(N)
        radon = torch_radon.FanBeam(n, angles, source, detector, det_spacing=1.0, volume=volume)
    # shape of the sinogram (Nz, angles, detector)
    return radon.forward, radon.backward, lambda y: y[0]


def torch_radon_half_operators(N, Nz, geometry):
    """The textures only store 16 bit. Numbers above 65504 overflow, so in general the arrays have to be scaled"""
    # 4 slices share one texture. For the cone beam it would be 4 volumes
    return torch_radon_operators(N, Nz, geometry) if geometry != "cone" and Nz % 4 == 0 else None


def astra_operators(N, Nz, geometry):
    import astra
    import astra.experimental as experimental
    import torch
    if geometry == "cone" or geometry == "parallel" and Nz > 1:
        volume = astra.create_vol_geom(N, N, Nz)
        if geometry == "cone":
            source, detector, n = fan(N)
            m = 2 * Nz
            projection = astra.create_proj_geom("cone", 1.0, 1.0, m, n, ANGLES, source, detector)
        else:
            m, n = Nz, N
            projection = astra.create_proj_geom("parallel3d", 1.0, 1.0, m, n, ANGLES)
        projector = astra.create_projector("cuda3d", projection, volume)
        sinogram = torch.empty((m, N_ANGLES, n), device="cuda")
        img = torch.empty((Nz, N, N), device="cuda")

        def forward(x):
            experimental.direct_FP3D(projector, x, sinogram)
            return sinogram

        def backward(y):
            experimental.direct_BP3D(projector, img, y)
            return img
        return forward, backward, lambda y: y.permute(1, 0, 2) if geometry == "cone" else y[0]

    # The fan beam geometry is only available in 2D
    volume = astra.create_vol_geom(N, N)
    if geometry == "parallel":
        n = N
        projection = astra.create_proj_geom("parallel", 1.0, N, ANGLES)
    else:
        source, detector, n = fan(N)
        projection = astra.create_proj_geom("fanflat", 1.0, n, ANGLES, source, detector)
    projector = astra.create_projector("cuda", projection, volume)
    sinogram = torch.empty((Nz, N_ANGLES, n), device="cuda")
    img = torch.empty((Nz, N, N), device="cuda")

    def forward(x):
        for i in range(Nz):
            experimental.direct_FP2D(projector, x[i], sinogram[i])
        return sinogram

    def backward(y):
        for i in range(Nz):
            experimental.direct_BP2D(projector, img[i], y[i])
        return img
    return forward, backward, lambda y: y[0]


def tigre_operators(projection_type):
    def operators(N, Nz, geometry):
        import tigre
        if geometry == "cone":
            source, detector, n = fan(N)
            geo = tigre.geometry(mode="cone", default=False)
            geo.DSO, geo.DSD = float(source), float(source + detector)
            geo.nVoxel = np.array([Nz, N, N])
            geo.dVoxel = np.ones(3)
            geo.sVoxel = geo.nVoxel * geo.dVoxel
            geo.nDetector = np.array([2 * Nz, n])
            geo.dDetector = np.ones(2)
            geo.sDetector = geo.nDetector * geo.dDetector
            geo.offOrigin, geo.offDetector, geo.accuracy = np.zeros(3), np.zeros(2), 0.5
            return (lambda x: tigre.Ax(x, geo, ANGLES, projection_type),
                    lambda y: tigre.Atb(y, geo, ANGLES, "matched"), lambda y: y)
        if geometry != "parallel":
            return None
        geo = tigre.geometry(mode="parallel", nVoxel=np.array([Nz, N, N]))
        # source and detector have to be outside of the image, by default they depend on the number of slices
        geo.DSO, geo.DSD = np.float32(N), np.float32(2 * N)
        # shape of the sinogram (angles, Nz, detector)
        return (lambda x: tigre.Ax(x, geo, ANGLES, projection_type),
                lambda y: tigre.Atb(y, geo, ANGLES, "matched"), lambda y: y[:, 0])
    return operators


def leap_operators(N, Nz, geometry):
    import torch
    from leapctype import tomographicModels
    leap = tomographicModels()
    leap.set_gpu(0)
    degrees = leap.setAngleArray(N_ANGLES, 360.0)
    m = Nz
    if geometry == "parallel":
        n = N
        leap.set_parallelbeam(N_ANGLES, m, n, 1.0, 1.0, 0.5 * (m - 1), 0.5 * (n - 1), degrees)
    elif geometry == "cone":
        source, detector, n = fan(N)
        m = 2 * Nz
        leap.set_conebeam(N_ANGLES, m, n, 1.0, 1.0, 0.5 * (m - 1), 0.5 * (n - 1), degrees, source, source + detector)
    else:
        source, detector, n = fan(N)
        leap.set_fanbeam(N_ANGLES, Nz, n, 1.0, 1.0, 0.5 * (Nz - 1), 0.5 * (n - 1), degrees, source, source + detector)
    leap.set_volume(N, N, Nz, 1.0, 1.0)
    sinogram = torch.empty((N_ANGLES, m, n), device="cuda")
    img = torch.empty((Nz, N, N), device="cuda")
    return lambda x: leap.project(sinogram, x), lambda y: leap.backproject(y, img), lambda y: y if geometry == "cone" else y[:, 0]


def benchmark_gpu(libraries):
    import torch
    # an error instead of a full GPU
    torch.cuda.set_per_process_memory_fraction(0.6)
    sync = torch.cuda.synchronize
    for sizes, geometries in ((SIZES, ("parallel", "fan")), (CONE_SIZES, ("cone",))):
        for (N, Nz), geometry in ((size, geometry) for size in sizes for geometry in geometries):
            if "cone" in sys.argv and geometry != "cone" or not enough_memory(N, Nz, True, geometry == "cone"):
                continue
            for name, operators in libraries:
                try:
                    ops = operators(N, Nz, geometry)
                except ImportError as e:
                    print(f"Skip {name}: {e}", file=sys.stderr)
                    continue
                if ops is None:
                    continue
                forward, backward, first_slice = ops
                dtype = torch.float16 if operators is torch_radon_half_operators else torch.float32
                x = torch.tensor(phantom_cone(N, Nz) if geometry == "cone" else phantom(N, Nz), device="cuda", dtype=dtype)
                y = first_slice(forward(x)).float().cpu().numpy()
                err = error_cone(y, N, Nz) if geometry == "cone" else error(y, N, geometry)
                del y
                # adjoint
                torch.manual_seed(0)
                x = torch.randn((Nz, N, N), device="cuda").to(dtype)
                y = forward(x).clone()
                a = torch.sum(y.double() ** 2).item()
                b = torch.sum(x.double() * backward(y)).item()
                report(name, geometry, N, Nz, minimum_time(lambda: forward(x), sync), minimum_time(lambda: backward(y), sync),
                       err, abs(a - b) / a)
                del x, y, forward, backward, ops
                torch.cuda.empty_cache()


def astra_cpu(kind):
    def operators(N, geometry):
        import astra
        volume = astra.create_vol_geom(N, N)
        if geometry == "parallel":
            projection = astra.create_proj_geom("parallel", 1.0, N, ANGLES)
            projector = astra.create_projector(kind, projection, volume)
        else:
            source, detector, n = fan(N)
            projection = astra.create_proj_geom("fanflat", 1.0, n, ANGLES, source, detector)
            projector = astra.create_projector(kind + "_fanflat", projection, volume)
        operator = astra.OpTomo(projector)
        return operator.FP, operator.BP
    return operators


def skimage_cpu(N, geometry):
    from skimage.transform import iradon, radon
    if geometry != "parallel":
        return None
    degrees = np.rad2deg(ANGLES)
    return (lambda x: radon(x, degrees, circle=True, preserve_range=True).T,
            lambda y: iradon(y.T, degrees, filter_name=None, circle=True, preserve_range=True) * (2 * N_ANGLES / np.pi))


def scipy_cpu(N, geometry):
    """The simplest implementation: rotate the image and sum it up. The backprojection is the same in reverse order"""
    from scipy.ndimage import rotate
    if geometry != "parallel":
        return None
    degrees = np.rad2deg(ANGLES)
    return (lambda x: np.stack([rotate(x, -d, reshape=False, order=1).sum(axis=0) for d in degrees]),
            lambda y: sum(rotate(np.broadcast_to(p, (N, N)), d, reshape=False, order=1) for p, d in zip(y, degrees)))


def benchmark_cpu():
    for N, Nz in SIZES:
        if not enough_memory(N, Nz, False):
            continue
        for geometry in ("parallel", "fan"):
            for name, operators in [("ASTRA (line)", astra_cpu("line")), ("scikit-image", skimage_cpu), ("SciPy", scipy_cpu)]:
                ops = operators(N, geometry)
                if ops is None:
                    continue
                forward, backward = ops
                y = forward(phantom(N, 1)[0])
                err = error(y, N, geometry)
                rng = np.random.default_rng(0)
                x = rng.standard_normal((N, N), dtype=np.float32)
                if geometry == "parallel" and name != "ASTRA (line)":
                    x *= np.hypot(*np.meshgrid(np.arange(N) - N // 2, np.arange(N) - N // 2)) < N // 2 - 1
                y = forward(x)
                a, b = np.sum(y.astype(float) ** 2), np.sum(x.astype(float) * backward(y))
                loop = lambda f, z: [f(z) for _ in range(Nz)]
                sync = lambda: None
                report(name, geometry, N, Nz, minimum_time(lambda: loop(forward, x), sync, 1),
                       minimum_time(lambda: loop(backward, y), sync, 1), err, abs(a - b) / a)


def print_versions():
    from importlib import metadata
    versions = []
    for package in ("torch_radon", "astra-toolbox", "tigre", "leapct", "scikit-image", "scipy", "torch", "numpy"):
        try:
            versions.append(f"{package} {metadata.version(package)}")
        except metadata.PackageNotFoundError:
            pass
    print(", ".join(versions) + f". {N_ANGLES} angles\n", flush=True)


if __name__ == "__main__":
    print_versions()
    print("| Array | Geometry | Library | Radon | Backprojection | Error | Adjoint mismatch |")
    print("|-------|----------|---------|-------|----------------|-------|------------------|")
    if "cpu" in sys.argv:
        benchmark_cpu()
    elif "leap" in sys.argv:
        benchmark_gpu([("LEAP", leap_operators)])
    else:
        benchmark_gpu([("torch-radon", torch_radon_operators), ("torch-radon (Float16)", torch_radon_half_operators), ("ASTRA", astra_operators),
                       ("TIGRE (Siddon)", tigre_operators("Siddon")), ("TIGRE (interpolated)", tigre_operators("interpolated"))])
