# Discovery programs

These are the original numerical search programs, kept as a record of how the certificates were found. **The proof does not
depend on them.** To check the proof, run `certificate/verify.py`.

Code comments are in Turkish. Install the pinned packages with `pip install -r requirements.txt` and run the programs from
inside this folder, because they open their data files by relative path. The `.pkl` files are Python pickles. Only load
pickles from a source you trust.

| Programs | Purpose |
|---|---|
| `cglmp_qplex_kontrol.py` | Unbiased case: the example, the 81 local strategies and the first dual certificate |
| `npa_cglmp.py` | NPA levels Q1, Q1+AB and Q2, and membership of the qplex box |
| `genel_qplex.py`, `genel_stres.py` | Direct search over qplex models with arbitrary weights |
| `genel_q1_test.py` | Search for biased qplex boxes outside Q1 |
| `genel_kosul.py`, `genel_sdp.py`, `genel_homojen.py`, `genel_shor.py`, `genel_lasserre15.py`, `genel_alice_moment.py` | Relaxations tried for the general bound |
| `genel_alice.py`, `genel_dual.py` | The relaxation Ψ(μ) used in the paper, and its dual |
| `genel_bb.py`, `genel_bb_incelt.py`, `genel_bb_dogrula.py`, `genel_bb_cozucusuz.py` | Branch and bound for the outer region, refinement, and exact checks |
| `genel_yerel.py`, `genel_yerel2.py`, `genel_yerel3.py`, `genel_yildiz.py` | Attempts at a local certificate around the uniform point |
| `genel_yerel_tam.py` … `genel_yerel_tam4.py` | Exact versions of the local certificate. `tam4` is the final one |
| `q3.py` | Arithmetic in ℚ(√3) |
| `bb_*.pkl`, `yerel_*.pkl`, `q1_disi_ornek.npy` | Saved search results |
