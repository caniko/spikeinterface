# SpikeInterface with Nix

The flake targets `x86_64-linux`, `aarch64-darwin`, and `x86_64-darwin` with
Python 3.13. Its packages are immutable virtual environments; run their
`bin/python` directly.

| System | Package | Dev shell | PyTorch |
| --- | --- | --- | --- |
| All | `spikeinterface` (`default`) | — | Not installed |
| All | `cpu` (`lupin-cpu`) | `cpu` (`default`) | CPU |
| Linux | `amd` (`rocm`, `lupin-amd`, `lupin-rocm`) | `amd` (`rocm`) | ROCm 7.2 |
| Linux | `nvidia` (`cuda`, `lupin-nvidia`, `lupin-cuda`) | `nvidia` (`cuda`) | CUDA 12.8 |
| macOS | `mps` (`lupin-mps`) | `mps` | Metal/MPS on supported hardware |

Apple Silicon uses the standard PyTorch wheel for both `cpu` and `mps`.
Intel macOS uses the nixpkgs source build because PyTorch does not publish
Intel macOS wheels for Python 3.13. Run the smoke test on the target Mac to
check that MPS is available:

```sh
nix develop .#mps -c python nix/smoke.py --device mps
```

`spykingcircus2`, `tridesclous2`, `simple`, `mountainsort5`, `kilosort4`, and
`vanillasort` are also available as packages and dev shells. These select CPU
when the sorter needs PyTorch; use `mkEnv` to select another backend.
MountainSort5 builds `isosplit6` from source because it has no Python 3.13 wheel.
DARTsort is not in this lock; it needs a separate extra for its dependency stack.
RT-Sort has no `rtsort` distribution on PyPI.

```sh
nix build .#lupin-amd
./result/bin/python nix/smoke.py cuda --motion
nix develop .#amd -c python nix/smoke.py cuda
```

Dev shells put the corresponding immutable environment on `PATH`; they do
not create a `.venv` or run `uv sync`. AMD uses the wheel's bundled ROCm
libraries and needs access to `/dev/kfd` and the GPU's render device. NVIDIA
needs a compatible host driver under `/run/opengl-driver/lib` on NixOS.
`nix flake check` runs the CPU smoke test; `nix build .#lupin-nvidia-check`
checks CUDA imports and ELF linkage without a GPU.
The NVIDIA environment does not ship NVSHMEM's optional distributed transport
dependencies (Open MPI/OpenSHMEM, PMIx, libfabric, and UCX); Lupin does not use them.

To run Lupin with GPU template matching on CUDA or ROCm:

```python
from spikeinterface.sorters import run_sorter

sorting = run_sorter(
    "lupin",
    recording,
    folder="lupin-output",
    job_kwargs={"n_jobs": 1},
    template_matching_kwargs={"engine": "torch", "torch_device": "cuda"},
)
```

Use `torch_device="cuda:1"` to select a specific GPU or `torch_device="mps"`
on a compatible Mac.

Other sorter stages are not moved to the GPU by this option. Add
`apply_motion_correction=True` to enable DREDGE.

## Downstream environments

With this flake available as `spikeinterface`, build an environment with
Lupin and HDF5 NWB support (including `stream_mode="remfile"` for remote NWB
URLs such as DANDI asset URLs):

```nix
spikeinterface.lib.x86_64-linux.mkEnv {
  name = "my-lupin-env";
  extras = ["lupin" "nwb" "amd"];
}
```

Use `spikeinterface.lib.${system}.mkEnv` on any supported system. Select one of
`cpu`, `amd`, or `nvidia` on Linux, or `cpu` or `mps` on macOS, when adding a
Torch-dependent sorter (`lupin`, `tridesclous2`, `kilosort4`, or `vanillasort`).
Pass `pkgs` optionally to use your own package set for the same system.
To refresh Python dependencies, run `uv lock --project nix` with Python 3.13
available; the upstream root `pyproject.toml` is not changed by the Nix setup.
