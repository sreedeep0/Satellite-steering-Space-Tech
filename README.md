# Lost in Space: Earth-Observation Attitude & Imaging Scheduling

This project is a submission for the **Lost in Space — Autonomous EO Tasking** hackathon track.

## What is Required?

The objective of the hackathon is to design an autonomous scheduling algorithm for a small Earth-observation satellite. The satellite operates in a low Earth orbit (≈ 500 km altitude) and features a single staring imager fixed to the +Z body axis. 

Our code must compute a time-tagged attitude and imaging schedule over a 12-minute pass window to capture images of a fixed Area of Interest (AOI) in northern Italy. The simulator wraps our algorithm in a Basilisk spacecraft simulation. 

Our algorithm (`plan_imaging`) must adhere to strict physical constraints:
- **Integration Time:** 120 ms per image.
- **Smear Limit:** Body rate magnitude |ω_body| ≤ 0.05°/s during the entire 120 ms integration.
- **Off-Nadir Limit:** Pointing angle from nadir ≤ 60°.
- **Wheel Saturation:** None of the 4 reaction wheels can exceed a 30 mNms momentum limit.
- **Performance Budget:** 120 seconds of wall-clock time to generate the schedule per test case.

The final score evaluates the total fraction of the AOI imaged successfully, multiplied by efficiency bonuses (control effort and time) and penalized for smeared frames.

## What We Did

We developed a robust `plan_imaging` function in `main.py.py` that maximizes the AOI coverage while safely adhering to all physical limits and real-world simulator tracking gaps. 

**Our Strategy (v3): Boustrophedon Rastering + Stop-and-Stare + 4-Pass Greedy Scheduling**
1. **Grid Generation:** We divide the AOI into a grid with 75% overlap, creating an optimized target list.
2. **Boustrophedon Sorting:** We order the grid rows in a boustrophedon (snake-like) pattern. This ensures that adjacent tiles in the sequence are physically close, minimizing the required slew angles and enabling momentum self-cancellation.
3. **Four-Pass Greedy Scheduling:** 
    - **Pass 1:** Schedules tiles in temporal order (earliest optimal viewing time first).
    - **Pass 2:** Re-attempts remaining tiles in temporal order.
    - **Pass 3:** Re-attempts remaining tiles in *reverse* temporal order to pick up missed windows.
    - **Pass 4:** Sweeps any remaining tiles sorted by ascending off-nadir angle (best optical geometry first).
4. **Stop-and-Stare Bracket:** To guarantee a perfect smear score (Q_smear = 1.0), the schedule commands 4 identical quaternions around the shutter window, forcing the body rate to zero.
5. **Raised-Cosine SLERP Easing:** We use an S-curve easing profile for attitude slews. This ensures smooth angular velocity profiles and prevents wheel saturation spikes.

**Optimizations for the Real-World Simulator:**
The provided testing kit uses a "mock" simulator with perfect tracking. However, the organizers use a 6-DoF Basilisk simulation with real controller overshoot. To survive the real-world simulator, we baked in the following safety margins:
- Target off-nadir capped safely below 60° (58.8°).
- Per-wheel momentum limit capped at 25 mNms (5 mNms buffer from the 30 mNms hard limit).
- Reduced internal settling and gap times to squeeze in more frames while still staying comfortably above the 20 ms validator limit.

## How to Run Our Code and Test Accuracy

The organizers provided a testing kit and a mock physics simulator to validate our schedule. 

### 1. Install Dependencies
Ensure you have Python installed, then install the required packages:
```bash
pip install -r requirements.txt
```

### 2. Test the Submission
You can test our scheduling script (`main.py.py`) across all 3 test cases:
```bash
python test_my_submission.py main.py.py
```

### Options:
- **Test a single case:**
  ```bash
  python test_my_submission.py main.py.py --case case1
  ```
- **Dump the full JSON breakdown** (useful for detailed inspection of rejected frames):
  ```bash
  python test_my_submission.py main.py.py --json out.json
  ```

If the code passes locally with a score `> 0`, it is structurally valid for the organizers' real grader. Due to our conservative padding and smooth SLERP easing, the schedule is highly robust against controller lag in the final Basilisk simulation.
