# debug_submission_safe.py

import importlib.util
from basilisk_harness import load_pass_config

# 🔁 change this to your file name
SUBMISSION_FILE = "submission_v2.py"


def run_case(case_id):
    print("\n" + "="*60)
    print(f"CASE: {case_id}")
    print("="*60)

    # load official config (correct TLE, AOI, etc.)
    cfg = load_pass_config(case_id)

    # import your submission dynamically
    spec = importlib.util.spec_from_file_location("submission", SUBMISSION_FILE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # call your function EXACTLY like grader
    schedule = mod.plan_imaging(
        tle_line1=cfg.tle1,
        tle_line2=cfg.tle2,
        aoi_polygon_llh=cfg.aoi_polygon,
        pass_start_utc=cfg.pass_start,
        pass_end_utc=cfg.pass_end,
        sc_params=cfg.sc_params,
    )

    print("✔ Ran successfully")
    print(f"Frames planned: {len(schedule['shutter'])}")


if __name__ == "__main__":
    for case in ["case1", "case2", "case3"]:
        run_case(case)