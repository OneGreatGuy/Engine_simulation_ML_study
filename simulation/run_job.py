from pathlib import Path
import subprocess


def run_wave_solver(
    solver_file: str | Path,
    json_file: str | Path,
    wave_bat: str | Path = r"C:\Program Files\RealisSimulation\2025.1\bin\wave.bat",
    version: str = "2025.1",
) -> subprocess.CompletedProcess:
    solver_file = Path(solver_file)
    json_file = Path(json_file)
    wave_bat = Path(wave_bat)

    solver_arg = solver_file.stem if solver_file.suffix else str(solver_file)

    cmd = (
        f'"{wave_bat}" '
        f'-V {version} '
        f'{solver_arg} '
        f'-s --solver-configuration-json "{json_file}"'
    )

    result = subprocess.run(
        cmd,
        shell=True,
        capture_output=True,
        text=True,
        check=False,
    )

    return result