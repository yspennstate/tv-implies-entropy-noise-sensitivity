# Total-variation noise sensitivity implies entropy noise sensitivity

Zenodo: [doi:10.5281/zenodo.24715524](https://doi.org/10.5281/zenodo.24715524) (all versions).

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem)

## Summary
For any fixed finite probability law $\mu$ with smallest positive atom $m$, any $n \ge 1$, any refresh probability $\rho \in (0, 1)$, and any finite-valued map $f$ on $\Omega^n$, let $X = f(U)$ and $Y = f(V)$ where $U \sim \mu^{\otimes n}$ and $V$ resamples each coordinate independently with probability $\rho$. We prove the dimension-free inequality
$$I(X; Y) \le \delta + H(p)\,\delta^{\alpha_\rho}, \qquad \alpha_\rho = \frac{1 - (1 - \rho)^{m/2}}{2} > 0,$$
where $p$ is the common law of $X$ and $Y$ and $\delta = d_{\mathrm{TV}}(\mathcal{L}(X, Y), p \otimes p)$. Applied to the endpoint of a random walk on an infinite group generated as a semigroup by $\operatorname{supp}(\mu)$, this proves unconditionally that total-variation noise sensitivity implies entropy noise sensitivity without requiring homogeneous entropy (answering Benjamini and Brieussel, ALEA 2023, Section 8, item 4).

## Repository Contents
- `main.tex` / [`main.pdf`](main.pdf) — Complete manuscript with self-contained proofs, vector figures, symbol table, and provenance-backed AI disclosure.
- `figures/` — Vector PDF figures (`fig1_exponent_alpha_surface.pdf`, `fig2_mutual_info_vs_tv_bound.pdf`, `fig3_residual_kl_and_resampling.pdf`).
- `explore.py` — Exact rational convolutions on $\mathbb{Z}$ and the infinite dihedral group plus all 4140 cube partitions.
- `audit.py` — 120-digit arbitrary-precision verification of $\mathrm{AND}_n$ through $n = 512$ and residual KL bounds.
- `independent_audit.py` — Independent refresh-mask verification across 166133 checks up to 280 decimal digits.

## Reproducibility
```bash
python explore.py
python audit.py
python independent_audit.py
pdflatex main.tex && pdflatex main.tex
```
