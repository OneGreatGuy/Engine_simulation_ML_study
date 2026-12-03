import json
from pathlib import Path


def make_wvm_job_json(
    wvm_file: str,
    wvmx_file: str,
    cpu_count: int = 2,
    generate_vectis_bc: bool = False,
    post_run_script: str = "true",
) -> dict:
    return {
        "wvm_file": wvm_file,
        "wvmx_file": wvmx_file,
        "cpu_count": cpu_count,
        "generate_vectis_bc": generate_vectis_bc,
        "post_run_script": post_run_script,
    }


def save_wvm_job_json(
    file_path: str | Path,
    wvm_file: str,
    wvmx_file: str,
    cpu_count: int = 2,
    generate_vectis_bc: bool = False,
    post_run_script: str = "true",
    indent: int = 2,
) -> Path:
    data = make_wvm_job_json(
        wvm_file=wvm_file,
        wvmx_file=wvmx_file,
        cpu_count=cpu_count,
        generate_vectis_bc=generate_vectis_bc,
        post_run_script=post_run_script,
    )

    file_path = Path(file_path).resolve()
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with file_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent)


    return file_path