"""Run a synthetic two-microphone experiment with the CabinRIR CPU adapter."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New HDF5 output file")
    parser.add_argument("--driver", action="store_true", help="Seat the configured driver")
    parser.add_argument(
        "--device-mics",
        action="store_true",
        help="Place the two microphones on the first configured device",
    )
    parser.add_argument("--seed", type=int, default=37, help="Ray tracing seed (default 37)")
    parser.add_argument(
        "--source-normalization",
        choices=("pra", "green"),
        default="pra",
        help="Direct gain convention, 1/r (pra) or 1/(4πr) (green)",
    )
    args = parser.parse_args()

    try:
        from cabinrir.calibration.metrics import evaluate_rirs
        from cabinrir.geometry import load_cabin_spec
        from cabinrir.geometry.interior import build_cabin
        from cabinrir.rendering import device_positions
        from cabinrir.solvers.pra_adapter import simulate_rir
        from cabinrir.solvers.rir_tensor import save_hdf5
    except ImportError as exc:
        parser.error(
            f'{exc}. Install with python -m pip install -e ".[geometry,solvers-cpu,calibration]"'
        )

    try:
        preset = Path(__file__).resolve().parents[1] / "configs/vehicles/hatchback.json"
        spec = load_cabin_spec(preset)
        cabin = build_cabin(spec, seats=True, occupants=args.driver, seed=args.seed)
        # Hold energy coefficients fixed to isolate the geometry change.
        materials = {tag: {"absorption": [0.3] * 7, "scattering": 0.2} for tag in set(cabin.tags)}
        if args.device_mics:
            if spec.transducers is None or not spec.transducers.arbitrary_devices:
                raise ValueError("the example needs a configured device for --device-mics")
            offsets = [[-0.06, 0, 0], [0.06, 0, 0]]
            receivers = device_positions(spec.transducers.arbitrary_devices[0], offsets)
        else:
            receivers = [[0.785, 0.0, 0.90], [1.32, -0.55, 0.90]]
        result = simulate_rir(
            cabin.mesh.vertices,
            cabin.mesh.faces,
            cabin.tags,
            materials,
            source_positions=[[0.785, -0.55, 0.90]],
            receiver_positions=receivers,
            source_normalization=args.source_normalization,
            seed=args.seed,
        )
        result.metadata["cabin_spec"].update(
            configuration=spec.to_dict(), seats=True, occupants=args.driver
        )
        if args.device_mics:
            result.metadata["cabin_spec"]["receiver_device"] = {
                "arbitrary_device_index": 0,
                "offsets_m": offsets,
            }
        result.metadata["material_spec"]["description"] = "Uniform synthetic energy coefficients"
        result.metadata["descriptors"] = evaluate_rirs(result.rirs[0], result.sample_rate_hz)
        save_hdf5(args.output, result)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"Synthetic CPU baseline | {result.rirs.shape} at {result.sample_rate_hz} Hz | {args.output}"
    )


if __name__ == "__main__":
    main()
