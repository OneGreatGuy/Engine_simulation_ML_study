from pathlib import Path
import build_xml
import generate_csv
import generate_json
import run_job
import get_results


def start_new_job(
    num_rows: int = 10,
    template_csv: str | Path = "case_template.csv",
    template_wvm: str | Path = "engine_sim_stock_cp2_cams.wvm",
    output_csv: str | Path = "generated_cases.csv",
    output_wvm: str | Path = "output_only_new_cases.wvm",
    job_json: str | Path = "job.json",
    results_csv: str | Path = "results.csv",
    template_case_number: str | None = None,
    wvmx_file: str | Path = "engine_sim.wvmx",
    cpu_count: int = 12,
) -> dict:
    template_csv = Path(template_csv)
    template_wvm = Path(template_wvm)
    output_csv = Path(output_csv)
    output_wvm = Path(output_wvm)
    job_json = Path(job_json)
    results_csv = Path(results_csv)

    if wvmx_file is None:
        wvmx_file = template_wvm.with_suffix(".wvmx")
    wvmx_file = Path(wvmx_file)

    if not template_csv.exists():
        raise FileNotFoundError(f"Missing template CSV: {template_csv}")
    if not template_wvm.exists():
        raise FileNotFoundError(f"Missing template WVM: {template_wvm}")
    if not wvmx_file.exists():
        raise FileNotFoundError(f"Missing WVMX file: {wvmx_file}")

    generated_csv = generate_csv.generate_csv(
        num_rows=num_rows,
        template_csv=template_csv,
        output_csv=output_csv,
    )

    tree = build_xml.parse_xml(template_wvm)
    root = tree.getroot()
    model = build_xml.get_model(root)
    cases = build_xml.get_cases(model)
    template_case = build_xml.choose_template_case(cases, template_case_number)

    specs = build_xml.collect_field_specs(template_case)
    new_cases = build_xml.build_new_cases_from_csv(template_case, specs, generated_csv)
    build_xml.replace_all_cases(model, new_cases)

    output_wvm.parent.mkdir(parents=True, exist_ok=True)
    tree.write(
        str(output_wvm),
        encoding="UTF-8",
        xml_declaration=True,
        pretty_print=False,
    )

    saved_job_json = generate_json.save_wvm_job_json(
        file_path=job_json,
        wvm_file=str(output_wvm),
        wvmx_file=str(wvmx_file),
        cpu_count=cpu_count,
        generate_vectis_bc=False,
        post_run_script="true",
    )

    run_result = run_job.run_wave_solver(
        solver_file=output_wvm.stem,
        json_file=saved_job_json,
    )

    if run_result.returncode != 0:
        raise RuntimeError(
            f"WAVE job failed with return code {run_result.returncode}\n\n"
            f"STDOUT:\n{run_result.stdout}\n\n"
            f"STDERR:\n{run_result.stderr}"
        )

    parsed_results = get_results.process_out_file_and_append_results(results_csv)

    return {
        "generated_csv": generated_csv,
        "generated_wvm": output_wvm,
        "job_json": saved_job_json,
        "results_csv": results_csv,
        "new_case_count": len(new_cases),
        "run_result": run_result,
        "stdout": run_result.stdout,
        "stderr": run_result.stderr,
        "parsed_results": parsed_results,
    }


def run_forever():
    job_number = 0

    try:
        while True:
            job_number += 1
            print(f"\n=== Starting job {job_number} ===")

            try:
                result = start_new_job()
                print(result["stderr"])
            except Exception as e:
                print(f"Failed on job {job_number}: {e}")

    except KeyboardInterrupt:
        print("\nStopped by user.")


if __name__ == "__main__":
    run_forever()