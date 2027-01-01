# Quickstart

A first fit in about ten minutes, on synthetic data with a known answer, so you can see whether
the fit found it.

1. Start the program: `anisa-gui` (after activating its environment).
2. **File → Create test system → prolate** and choose an empty folder. Anisa writes six
   directions of synthetic data (`prolate_dir01.h5` …), the true model (`prolate.anisa.json`),
   a perturbed start (`prolate_start.anisa.json`) and `TRUTH.txt` with the answer, and opens the
   start.
3. Look at the **directions table**: each row is one measured cut, with the direction of Q in
   the sample frame (α_Q from the sample normal, ω_Q the azimuth). For your own data you enter
   these angles.
4. Press **Graph Model** to draw the starting model. It does not fit the data yet.
5. In the population tab, the parameters to vary already have **Fit?** ticked. Press **Fit**.
   While it runs the button reads *Cancel*. When it finishes, the status under the graph reads
   *Fit converged*, the *Fit Results* box shows χ²/dof ≈ 1, and each fitted value has its error
   (± std) beside it. Compare with `TRUTH.txt`.
6. Press **Calc. Uncertainty (MC)** for Monte-Carlo errors (10 refits of re-drawn data).
7. Open the **Anisotropy** tab: the model as the direction of Q is swept, with the measured cuts
   as points. This is the quickest check that the orientation distribution makes sense.
8. **Store in File** writes one results file (`*.anisa.h5`) with data, model curves,
   parameters and errors of all directions; **Save Project** keeps the setup (`*.anisa.json`).

Next: {doc}`../tools/main-window` explains every control; {doc}`../methods/model` the model.
