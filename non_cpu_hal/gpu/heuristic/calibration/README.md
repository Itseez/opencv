Calibrating the accel GPU selection heuristic
=============================================

The heuristic (`../policy.hpp`) prices launches with an analytical model (`../model.hpp`) whose coefficients are
fitted per GPU architecture to measurements and shipped in `../profiles.hpp`. This folder measures, fits and writes
them. Nothing here runs inside OpenCV: the library ships the fitted rows only.

1. Build `bench.cpp` against an OpenCV build with the backend (CUDA or HIP), and list the cases. Training cases use
   640x480, 1080p and 4K with kernels of 3, 7 and 21 taps; held-out cases use 1280x720, 1000x750 and 2592x1944 with
   5, 9 and 15 taps, so the fit never sees them.

       calibrate.py cases cases.tsv

2. Dump what the heuristic prices for every case: every compiled variant under every candidate configuration, with
   the features the model uses (the policy's `dump` setting).

       bench dump cases.tsv dump/

3. Time every valid candidate: each is forced with a manual tuning, the rest of the operation left to the heuristic.
   Two passes, merged by their faster medians, keep run-to-run noise out of the reference times; on an integrated GPU,
   each case is warmed up first, as its first calls also allocate and settle the shared memory.

       calibrate.py plan cases.tsv dump/ plan.tsv
       bench measure plan.tsv meas1.tsv 10; bench measure plan.tsv meas2.tsv 10
       calibrate.py merge meas.tsv meas1.tsv meas2.tsv
       calibrate.py combos cases.tsv dump/ meas.tsv combos_plan.tsv     # two-pass blur: the best rows x columns
       bench measure combos_plan.tsv combos1.tsv 10; ...; calibrate.py merge combos.tsv combos1.tsv combos2.tsv

4. Fit the coefficients and the per-variant factors to the training cases (`fit` first checks that its copy of the
   model gives the C++ predictions), then keep the heuristic only for the kernels whose held-out regret is no worse
   than the defaults', in median and 95th percentile:

       calibrate.py fit cases.tsv dump/ meas.tsv combos.tsv cuda fit.json
       calibrate.py trust cases.tsv dump/ meas.tsv combos.tsv fit.json

5. Write the rows into `../profiles.hpp`, rebuild, and measure the shipped heuristic end to end against the default
   (plan lines with the policies `default`, `heuristic` and `heuristic:trust=all` and no tuning):

       calibrate.py profiles sm_89 cuda fit.json gaussianBlur,blurTiled,blurRows,blurCols,warpAffine
       bench measure e2e_plan.tsv e2e.tsv 10
       calibrate.py e2e cases.tsv dump/ meas.tsv combos.tsv e2e.tsv

Regret is a choice's measured time over the fastest measured candidate's, less one.
