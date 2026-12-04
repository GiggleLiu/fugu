# Survey: pushing ab initio heavy-atom Ritz tables toward spectroscopic precision

*Survey date: 2026-12-01. Scope: 2018-2026 atomic structure, explicitly correlated and transcorrelated quantum chemistry, direct quantum defect theory, tensor compression, neural quantum states, QMC, and hybrid physics-informed methods for heavy atoms ($Z = 37$ to $119$).*

## 1. First-principles reframe: the target is closer than it looked

My previous reply blurred two distinct experimental targets and overstated the gap for Rydberg-Rydberg physics by several orders of magnitude.

For a Rydberg state $E_n = -Z_{\mathrm{eff}}^2 R_M / (n - \delta)^2$, a short-range self-energy error shifts every bound level in a series by $\Delta E_n = [2 Z_{\mathrm{eff}}^2 R_M / (n^*)^3]\,\Delta\delta_0$. Taking the ratio between a high-$n$ Rydberg state and the ground state cancels $Z_{\mathrm{eff}}$ and $R_M$:

$$\frac{\Delta E(n_{\mathrm{Ryd}})}{\Delta E_{\mathrm{gs}}} = \left(\frac{n^*_{\mathrm{gs}}}{n^*_{\mathrm{Ryd}}}\right)^3.$$

| Atom / ion | Ground $n^*_{\mathrm{gs}}$ | $\Delta\delta_0$ per $1\text{ cm}^{-1}$ at ground state | Equivalent error at $n = 50$ | Equivalent error at $n = 70$ |
| :--- | :--- | :--- | :--- | :--- |
| Rb ($5s$) | $1.8048$ | $2.68 \times 10^{-5}$ | $1.41\text{ MHz}$ | $0.51\text{ MHz}$ |
| Cs ($6s$) | $1.8693$ | $2.98 \times 10^{-5}$ | $1.57\text{ MHz}$ | $0.57\text{ MHz}$ |
| Fr ($7s$) | $1.8278$ | $2.78 \times 10^{-5}$ | $1.46\text{ MHz}$ | $0.53\text{ MHz}$ |
| $\text{Ba}^+$ ($6s$) | $2.3324$ | $1.45 \times 10^{-5}$ | $3.04\text{ MHz}$ | $1.11\text{ MHz}$ |
| $\text{Ra}^+$ ($7s$) | $2.3159$ | $1.42 \times 10^{-5}$ | $2.98\text{ MHz}$ | $1.09\text{ MHz}$ |

This splits "MHz-precision Ritz tables" into two completely different regimes:

1. **Rydberg-Rydberg physics: microwave transitions ($nS \to nP$), Förster defects, $C_6$ interaction curves, Stark and Zeeman maps.** These do not depend on the ionization potential $I_P$. Reaching $\sim 1\text{ MHz}$ at $n = 70$ requires $\Delta\delta_0 \approx 3\text{ to }5 \times 10^{-5}$, which equals **$\sim 1\text{ to }2\text{ cm}^{-1}$ on the core scattering phase shift** (ground-state valence equivalent). That is only **$\sim 5\text{ to }10\times$ tighter** than today's pure ab initio world record, not $10^6\times$ away.
2. **Ground-to-Rydberg optical laser locking ($6s \to 70p$).** Here $\Delta I_P$ enters unsuppressed at $1\times$. Reaching $1\text{ MHz}$ ($3.3 \times 10^{-5}\text{ cm}^{-1}$) purely ab initio is blocked not just by electron correlation, but by nuclear physics itself.

---

## 2. World records and physical error budgets

### Pure ab initio world records on heavy atoms (2017-2026)

| System ($Z$) | Method | Theory minus experiment | Relative error | Reference |
| :--- | :--- | :--- | :--- | :--- |
| $\text{Ba}^+$ (56), $5d, 6p$ | Composite DC-CCSD(T) + CBS($L$) + $\Delta T$ + $\Delta(Q)$ + Gaunt + $\omega$-Breit + QED | $+0.7, +2.4, -9.8, -8.6\text{ cm}^{-1}$ | $0.014\%\text{ to }0.049\%$ | Skripnikov et al. 2021, DOI `10.1063/5.0068267`, arXiv `2109.13668` |
| $\text{Ra}^+$ (88), $7s$ IP; $6d, 7p$ | Composite DC-CCSD(T) + CBS($L$) + CCSDTQ(P) + Gaunt + QED | $+8.1\text{ cm}^{-1}$ (IP); $-8.1, -4.8, +16.9, +25.0\text{ cm}^{-1}$ | $0.010\%$ (IP) | Skripnikov 2021, DOI `10.1063/5.0053659`, arXiv `2110.13547` |
| Cs (55), $6s, 6p_{1/2}, 6p_{3/2}$ | All-order Feynman $\Sigma^{(\infty)}$ + Breit + QED (`ampsci`, no ladders) | $-11, +8, +6\text{ cm}^{-1}$ ($5d$: $+229\text{ cm}^{-1}$ without ladders) | $0.03\%\text{ to }0.04\%$ ($s,p$) | Roberts, Fairhall, Ginges 2023, DOI `10.1103/PhysRevA.107.052812`, arXiv `2211.11134` |
| Fr (87), $7s, 7p, 6d$ | All-order Feynman $\Sigma^{(\infty)}$ + Breit + QED (`ampsci`) | $-51, -1, -17, +44, +63\text{ cm}^{-1}$ | $0.01\%\text{ to }0.38\%$ | Roberts, Fairhall, Ginges 2023, arXiv `2211.11134` |
| Rb (37), $5s, 5p$ | All-order Feynman $\Sigma^{(\infty)}$ + Breit + QED (`ampsci`) | $\lesssim 5\text{ to }10\text{ cm}^{-1}$ | $0.01\%\text{ to }0.03\%$ | Roberts et al. 2023, arXiv `2211.11134` |
| Au (79), $6s$ IP and EA | Composite DC-CCSD(T)/CBS + up to CCSDTQP + Breit + QED | $+25\text{ to }28\text{ cm}^{-1}$ (IP); $-11\text{ to }-13\text{ cm}^{-1}$ (EA) | $0.034\%$ (IP) | Pašteka et al. 2017, DOI `10.1103/PhysRevLett.118.023002`; Pašteka et al. 2025, arXiv `2508.12751` |
| I (53) / At (85), EA | Composite DC-CCSD(T)/CBS + $\Delta T + \Delta Q$ + Breit + QED | $-32\text{ cm}^{-1}$ (I); $-14\text{ cm}^{-1}$ (At); budget $\pm 129\text{ cm}^{-1}$ | $0.07\%\text{ to }0.13\%$ | Leimbach et al. 2020, DOI `10.1038/s41467-020-17599-2`; Pašteka et al. 2025, arXiv `2508.12751` |
| Yb (70), closed-$4f$ low states | CI+all-order (`pCI`) + Breit + QED | $\sim 50\text{ to }200\text{ cm}^{-1}$ (open-$4f$ states degrade to $500\text{ to }1000+\text{ cm}^{-1}$) | $0.2\%\text{ to }0.8\%$ | Porsev et al. 2018, arXiv `1810.07771`; Cheung et al. 2025, arXiv `2410.06680` |
| E119 (119), $8s$ IP | SR-CCSD(T)/CBS + CCSDT(Q) + Gaunt + QED | $\pm 45.2\text{ cm}^{-1}$ formal uncertainty (tightest SHE budget) | $\pm 0.12\%$ | Saetgaraev et al. 2025, DOI `10.1103/PhysRevA.112.052805`, arXiv `2509.05509` |
| Heavy multivalence (`EXP-T`) | Full iterative FS-CCSDT ($1h0p, 2h0p$ sectors) | $40\text{ to }160\text{ cm}^{-1}$ ($3\text{ to }5\times$ better than FS-CCSD) | $0.1\%\text{ to }0.5\%$ | Oleynichenko & Zaitsevskii 2025, DOI `10.1063/5.0302990` |

### What actually dominates the remaining error budget

Decomposing the published budgets in Skripnikov 2021 (`Ba+`, `Ra+`), Pašteka et al. 2025 (`Au`, `I`, `At`, `In/Tl/Nh`, local copy at [2508.12751.md](file:///Users/liujinguo/agentic/fugu/.knowledge/2508.12751_relativistic-atomic-structure-calculations-in-support-of-spe.md)), and Saetgaraev et al. 2025 (`E119`) reveals a surprising hierarchy:

1. **Partial-wave and cusp truncation ($l_{\max}$), currently the #1 numerical bottleneck.**
   - In Pašteka et al. 2025 (Table 4.2, I and At EA), CBS extrapolation carries **$\pm 121\text{ cm}^{-1}$** uncertainty versus $\pm 32\text{ cm}^{-1}$ for post-CCSD(T) correlation and $\pm 24\text{ cm}^{-1}$ for Breit plus QED. In E119 (Saetgaraev 2025), high-$l$ basis truncation ($h, i$ functions) is **$35.5\text{ cm}^{-1}$**, again the single largest uncertainty. In $\text{Ba}^+$ and $\text{Ra}^+$, the raw high-$l$ CBS shift exceeds **$100\text{ to }123\text{ cm}^{-1}$**.
   - Relativistic physics makes this worse than textbook non-relativistic theory predicts. Ottschofski & Kutzelnigg (1997, DOI `10.1063/1.473663`) and Kutzelnigg (2008, DOI `10.1002/qua.21747`) proved that while the non-relativistic partial-wave residual decays as $l_{\max}^{-3}$, the leading **relativistic Dirac-Coulomb correlation increment decays only as $l_{\max}^{-1}$**. Li, Shao & Liu (2012, DOI `10.1063/1.3702631`) derived the exact 16-component ($LL, LS, SL, SS$) coalescence conditions and showed that scalar non-relativistic geminals miss the $\mathcal{O}(\alpha^2)$ Dirac singularities.
2. **Connected triples ($T_3$), quadruples ($T_4$), and RPA screening.**
   - Perturbative `(T)` shifts heavy $d$-adjacent systems by $300\text{ to }1430\text{ cm}^{-1}$, and often overshoots. Iterative $\Delta T = \text{CCSDT} - \text{CCSD(T)}$ frequently has the opposite sign ($-30\text{ cm}^{-1}$ in $\text{Ba}^+\ 6p$, $-122\text{ cm}^{-1}$ in Rn, $-200\text{ cm}^{-1}$ in Au). Quadruples $\Delta(Q)$ contribute $5\text{ to }125\text{ cm}^{-1}$, and post-$T_4$ uncertainty in E119 is $25.0\text{ cm}^{-1}$.
   - Notably, Feynman-diagrammatic $\Sigma^{(\infty)}$ in `ampsci` (infinite RPA screening bubbles plus hole-particle interaction in imaginary frequency, Dzuba-Flambaum-Ginges) already hits **$6\text{ to }11\text{ cm}^{-1}$ on Cs $6s, 6p$** in minutes without full CCSDTQ, failing mainly on $d$ states ($+229\text{ cm}^{-1}$ in Cs $5d$) where all-order ladder diagrams are missing (Dzuba 2008, DOI `10.1103/PhysRevA.78.042502`).
3. **Correlated Breit and QED cross-terms.**
   - Static Gaunt shifts valence levels by $16\text{ to }123\text{ cm}^{-1}$; frequency-dependent retardation is tiny ($0\text{ to }1\text{ cm}^{-1}$ in $\text{Ba}^+$, $-4\text{ cm}^{-1}$ in Au).
   - 1-loop QED is $-13.5\text{ cm}^{-1}$ ($\text{Rb }5s$), $-16\text{ cm}^{-1}$ ($\text{Cs }6s$), $-63\text{ cm}^{-1}$ ($\text{Ba}^+$), $-88\text{ to }-123\text{ cm}^{-1}$ ($\text{Ra}^+$), and $-208\text{ cm}^{-1}$ ($\text{Au }6s$). Applying Breit and QED only at the mean-field DHF level misses large correlation cross-terms: on Au IP, $\delta\text{CCSD}(\text{QED}) = -37\text{ cm}^{-1}$ and $\delta\text{CCSD}(\text{Breit}) = -23\text{ cm}^{-1}$ (Pašteka 2025, Table 4.1).
   - 2-loop bound-state QED scales at $\sim 1\%\text{ to }3\%$ of 1-loop QED (Yerokhin, Indelicato & Shabaev 2006/2008, DOI `10.1103/PhysRevLett.97.253004`, `10.1103/PhysRevA.77.062510`): $\sim 0.2\text{ to }0.5\text{ cm}^{-1}$ in Cs $6s$, $\sim 0.5\text{ to }1.5\text{ cm}^{-1}$ in $\text{Ba}^+$, $\sim 1\text{ to }3\text{ cm}^{-1}$ in $\text{Ra}^+$.
4. **Relativistic nuclear recoil (NMS + SMS).**
   - Formalized to all orders in $Z\alpha$ by Shabaev (1998) with a modern many-electron model-QED recoil operator by Anisimova et al. (2022, DOI `10.1103/PhysRevA.106.062823`). In heavy atoms ($Z \ge 55$), $1/M$ suppression keeps total recoil at **$0.02\text{ to }0.2\text{ cm}^{-1}$** (e.g., $^{133}\text{Cs}\ 6s \to 6p_{3/2}$: $+0.048\text{ cm}^{-1}$ NMS and $-0.024(14)\text{ cm}^{-1}$ SMS, Dzuba et al. 2005, DOI `10.1103/PhysRevA.72.022503`).
5. **The hard physical nuclear-structure wall (finite nuclear size and polarization).**
   - Even an exact many-body QED solver is bounded by the experimental uncertainty $\delta R_{\mathrm{rms}}$ in the nuclear charge radius (Angeli & Marinova 2013, DOI `10.1016/j.adt.2011.12.006`), giving $\delta\nu_{\mathrm{FNS}} = |F|\cdot 2 R_{\mathrm{rms}}\,\delta R_{\mathrm{rms}}$:
     - $^{133}\text{Cs}\ 6s$: **$62\text{ to }64\text{ MHz}$** ($0.0021\text{ cm}^{-1}$)
     - $^{138}\text{Ba}^+\ 6s$: **$138\text{ to }147\text{ MHz}$** ($0.0046\text{ to }0.0049\text{ cm}^{-1}$)
     - $^{197}\text{Au}\ 6s$: **$400\text{ to }500+\text{ MHz}$** ($\gtrsim 0.015\text{ cm}^{-1}$)
     - $^{212}\text{Fr}\ 7s$ (no muonic X-ray anchor): **$1.7\text{ to }5.4\text{ GHz}$** ($0.06\text{ to }0.18\text{ cm}^{-1}$)
     - $^{226}\text{Ra}^+\ 7s$: **$3\text{ to }10\text{ GHz}$** ($0.10\text{ to }0.34\text{ cm}^{-1}$)
     - Superheavies ($Z \ge 110$): **$1\text{ to }10\text{ cm}^{-1}$** ($30\text{ to }300\text{ GHz}$)
   - Nuclear polarization for valence $s$-states is far smaller: $0.1\text{ to }4\text{ kHz}$ in Cs, $\text{Ba}^+$, $\text{Yb}^+$ and tens of kHz in Fr, $\text{Ra}^+$ (Flambaum et al. 2021, DOI `10.1103/PhysRevA.103.032811`, arXiv `2102.00355`).
   - **Key consequence:** On ground-to-Rydberg optical frequencies, nuclear-radius uncertainty already forbids sub-MHz pure ab initio predictions for every heavy atom. On **Rydberg-Rydberg transitions at $n = 70$**, the $(n^*_{\mathrm{gs}}/70)^3 \sim 2 \times 10^{-5}$ factor shrinks $^{133}\text{Cs}$'s FNS wall to **$\sim 1\text{ kHz}$** and $^{226}\text{Ra}^+$'s wall to **$\sim 100\text{ kHz}$**.

---

## 3. Dead ends and honest ceilings (negative results, 2020-2026)

Before designing new methods, rule out approaches that hit provable walls on heavy atoms:

| Method family | Heaviest benchmark (2020-2026) | Best atomic accuracy | Why it fails for heavy-atom Ritz tables | Key citations |
| :--- | :--- | :--- | :--- | :--- |
| **Neural Quantum States** (FermiNet, Psiformer, LapNet, Orbformer, ZORANet, SATE) | Zn ($Z=30$) all-electron; Br ($Z=35$) with ECP | $191\text{ to }812\text{ cm}^{-1}$ (LapNet 3d IPs); $461\text{ to }1909\text{ cm}^{-1}$ (SATE); $\lesssim 350\text{ cm}^{-1}$ (ZORANet, $Z\le 18$) | $10^3\text{ to }10^4$ A100 GPU-h; $3\text{ to }10\text{ mHa}$ run-to-run variance on 3d atoms; **zero many-electron Dirac/X2C NQS exists** due to Brown-Ravenhall Dirac-sea collapse (Wang et al. 2025 is 1-particle only). | von Glehn 2023 (`2211.13672`); Li 2024 (`2307.08214`); Pfau 2024 (`10.1126/science.adn0137`); Wang 2025 (`2412.03090`); Wang 2026 (`10.1021/acs.jctc.5c01602`); Sereda 2026 (`2611.12002`) |
| **Real-space QMC (FN-DMC / FPSODMC) and any ECP method** | Sc-Zn, Ag, Au, Bi, Cs, Ba, lanthanides via ccECPs | **$300\text{ to }800\text{ cm}^{-1}$** low-lying MAD, **$1200\text{ cm}^{-1}$** global MAD | All-electron QMC scales as $O(Z^{5.5\text{ to }6.5})$ (Ceperley 1986; Ma 2005). Switching to even the world's best relativistic ccECPs imposes an **irreducible $300\text{ to }800\text{ cm}^{-1}$ transferability floor** on Cs, Ba, Au, plus $10\text{ to }50\text{ mHa}$ raw single-determinant fixed-node bias. **All-electron treatment is mandatory.** | Annaberdiyev 2020 (`1909.12453`); Wang 2022 (`2202.04747`); Madany et al. 2025 (`10.1063/5.0280459`, `2505.18100`) |
| **Relativistic F12 (PP-F12, R-MP2-F12)** | Ga-Rn ($Z\le 86$) via scalar PP-F12; 2e $\text{Rn}^{84+}$ for 4c MP2-F12 | 1-2 cardinal-number speedup inside scalar PP | **Zero all-electron 4c or spin-orbit X2C CCSD(T)-F12** exists through 2026; **zero f-block F12 basis sets** exist. Scalar geminals violate Li-Shao-Liu relativistic coalescence conditions and suffer DKH/X2C picture-change error. | Ten-no & Yamaki 2012 (`10.1063/1.4757415`); Semidalas & Martin 2023 (`10.1021/acs.jctc.3c00506`); Peterson & Hill 2024 (`10.1063/5.0195537`) |
| **ECG, Hylleraas, Correlated B-splines (C-BSBF)** | C ($N=6$) non-rel ECG; He ($N=2$) 4c DCB ECG and C-BSBF | $\pm 1\text{ kHz}$ on He ($n\le 102$); $0.01\text{ cm}^{-1}$ on B; $0.4\text{ to }0.9\text{ cm}^{-1}$ on C | Hard $N!$ antisymmetrization wall at $N=5\text{ to }6$ (non-rel) and $N=2$ (4c relativistic). | Strasburger 2019 (`10.1103/PhysRevA.99.052512`); Hornyák 2021 (`10.1103/PhysRevA.104.032809`); Ferenc & Mátyus 2023 (`2301.13477`); Bondy-Drake 2025 (`10.1103/PhysRevA.111.L010803`); Fang-Shi 2026 (`2510.27405`) |
| **4c-DMRG, 4c-TCCSD, 4C-iCIPT2, ph-AFQMC** | TlH, Au, actinide molecules, p-block atoms | $14\text{ to }200\text{ cm}^{-1}$ (4c-CASPT2, DMRG+PT, 3d AFQMC); few tens $\text{cm}^{-1}$ (`4C-iCIPT2` p-block SO) | Built for strong static correlation in active spaces; Gaussian orbital bases cannot resolve high-$n$ Rydberg tails, and dynamic core-valence correlation hits exponential determinant walls. | Battaglia 2018 (`10.1021/acs.jctc.7b01065`); Zhai & Chan 2022 (`10.1063/5.0107805`); Višňák 2024 (`2403.18473`); Zhang & Liu 2024 (`2407.10479`); Liu, Zhang, Ma 2026 (`2602.11866`) |
| **Fault-tolerant quantum computing (QPE)** | $\le 19$-qubit active-space demos | $605\text{ cm}^{-1}$ RMSD (18-qubit fine structure) | No classical crossover for single atoms with full $SO(3)$ symmetry (Lee et al. 2023). Tightening from chemical ($350\text{ cm}^{-1}$) to spectroscopic ($1\text{ cm}^{-1}$) precision multiplies $O(\lambda/\epsilon)$ Toffoli cost by **$350\times$** on top of multi-million physical qubits. | Lee et al. 2023 (`10.1038/s41467-023-37587-6`); Sugisaki 2023 (`2212.02058`); Sorathia 2025 (`2510.25675`); Zak 2026 (`2601.18898`) |
| **Raw additive cross-row homologous transfer** | Cs $\to$ Fr, Au $\to$ Rg, Tl $\to$ Nh | Unreliable across rows | Relativistic contractions, $d/f$ expansions, Breit, and QED scale nonlinearly with $Z$; shifts break whenever shell orderings change. | Pašteka et al. 2025 (`2508.12751`) |

---

## 4. Six genuinely innovative approaches

Every proposal below exploits a specific mathematical or physical structure that standard Gaussian quantum-chemistry pipelines miss, and maps onto `fugu`'s spherical 4-component B-spline/FE-DVR codebase ([all_order.rs](file:///Users/liujinguo/agentic/fugu/crates/fugu/src/dcb/all_order.rs), [seaton.rs](file:///Users/liujinguo/agentic/fugu/crates/fugu/src/seaton.rs)).

### Approach 1 (Pure ab initio, fastest path to ~5-15 cm⁻¹): Direct threshold Dyson self-energy $\Sigma^{(\infty)}(E=0, r, r')$ + ladders + multiscale QDT

**What is wrong with the naive workflow:** Computing 5 bound Rydberg states in a large B-spline cavity and fitting $\delta(E)$ mixes finite-box discretization errors with truncated virtual spaces.

**The idea:** Compute the nonlocal, energy-dependent Feynman-diagrammatic self-energy $\Sigma^{(\infty)}(E, r, r')$ directly at $E = 0$ and $E = -\epsilon$ inside a compact core box ($r \le 30\,a_0$):
- Sum the infinite RPA screening bubble chain and hole-particle interaction in imaginary frequency $i\omega$ (as in `ampsci`, Roberts-Fairhall-Ginges 2023), plus all-order ladder diagrams for $d$-states (Dzuba 2008), plus variational Breit and QED.
- Solve the radial Dirac-Brueckner integro-differential equation out to $r_m \approx 25\text{ to }30\,a_0$.
- Instead of matching to pure Coulomb Whittaker functions, match to **Fu-Gao multiscale QDT** analytic reference functions for $-1/r - \alpha_d/(2r^4)$ (Fu et al. 2016, DOI `10.1088/1367-2630/18/10/103016`; Fu, Zhou & Li 2025, DOI `10.1103/PhysRevResearch.7.043096`).

**Why it works:**
- Zero Rydberg-box error all the way to $n = \infty$.
- Fu-Gao multiscale QDT proved that once the long-range $-\alpha_d/(2r^4)$ tail is factored out analytically, the short-range $K^c(E)$ parameter stays nearly energy-independent from $E=0$ down to the ground state. Because closed-shell core dipole polarizability $\alpha_d$ is already accurate to $< 0.5\%$ purely ab initio via 4c RPA/CCSD, **the Ritz slopes $\delta_2$ and $\delta_4$ come out far more accurately than $\delta_0$**.
- For non-penetrating high-$l$ states ($f, g, h, \dots$), pure ab initio dynamic core polarizabilities already hit sub-MHz, provided you include **non-adiabatic core-motion corrections to $\alpha_q$** (Berl et al. 2020, arXiv `2004.08226`, showed non-adiabatic effects nearly double $\alpha_q$ in Rb $ng \to nh, ni$).
- **Expected pure ab initio accuracy:** $\sim 5\text{ to }15\text{ cm}^{-1}$ valence-equivalent ($\Delta\delta_0 \sim 1.5\text{ to }4.5 \times 10^{-4}$, or **$3\text{ to }9\text{ MHz}$** on Rydberg-Rydberg transitions at $n=70$) in minutes per atom.

---

### Approach 2 (True open research frontier): All-electron spherical X2C transcorrelated (`xTC`) coupled cluster in B-splines

**The unexploited gap in 2020-2026 literature:**
- Partial-wave cusp truncation is the #1 error source in heavy-atom ab initio spectroscopy.
- Normal-ordered transcorrelated coupled cluster (`xTC`, Christlmaier et al. 2023, arXiv `2304.07006`; non-iterative triples Mörchen-Reiher 2025, arXiv `2408.07858`) compresses 3-body TC integrals into effective 0-, 1-, and 2-body operators at $O(N^5)$, matching `cc-pV5Z` at `cc-pVTZ` cost.
- Yet **zero all-electron relativistic TC codes exist in 2026**. Two obstacles blocked quantum chemists: (i) the 4-component Dirac kinetic operator $c\boldsymbol{\alpha}\cdot\mathbf{p}$ is first-order in $\nabla$, so a scalar Jastrow transform $e^{-\tau} H e^{\tau}$ has no $-\frac{1}{2}\nabla^2\tau$ term to cancel $1/r_{12}$; (ii) existing heavy-atom TC (Simula, Filip & Alavi 2025, arXiv `2506.10429`, stopping at 3d metals Sc-Zn) relies on `ccECP` pseudopotentials and VMC-optimized Jastrow factors, inheriting both stochastic VMC noise and the $300\text{ to }800\text{ cm}^{-1}$ ECP wall.

**The innovative formulation built specifically for spherical B-splines:**
1. **Stay strictly all-electron via exact two-component `amfX2C` + QED** (or 4c deep core + `X2C` valence/outer-core). In `X2C`, the decoupled positive-energy kinetic operator IS second-order ($p^2/2 + O(p^4/c^2)$), so a scalar short-range Jastrow removes the dominant non-relativistic $l_{\max}^{-3}$ cusp across all outer-core and valence electron pairs ($v/c \ll 1$) with **zero ECP transferability error**.
2. **Replace VMC Jastrow optimization with Ten-no's universal Slater geminal** $f(r_{12}) = -\frac{1}{2\gamma}e^{-\gamma r_{12}}$ (Ten-no 2023, DOI `10.1063/5.0175337`, arXiv `2309.02811`) inside `xTC` normal ordering. That removes 100% of Monte Carlo noise.
3. **Exploit spherical 1D radial separability.** In spherical coordinates, the multipole expansion of $e^{-\gamma r_{12}}$ is exact and 1D via modified spherical Bessel functions $i_k(\gamma r_<)\,k_k(\gamma r_>)$: the exact same rank-1-per-$k$ semi-separable radial kernel structure that `fugu`'s `CoulombSpace` already Cholesky-factors (`G_w[k] = L_k L_k^T`) in [all_order.rs](file:///Users/liujinguo/agentic/fugu/crates/fugu/src/dcb/all_order.rs#L91-L115).
4. **Drop straight into projective CC.** Because `xTC` folds the 3-body interaction into modified 1-body and slightly non-Hermitian 2-body integrals, and coupled cluster is already projective (non-Hermitian), the modified `G_w[k]` kernels plug into `fugu`'s spherical-tensor CC solver without 6-index 3-body integral tensors.

**Honest technical risks to verify in a pilot:**
- Picture-change error on the two-electron commutator when applying $e^{-\tau} T_{\mathrm{X2C}} e^{\tau}$ to deep $1s/2s$ shells: mitigate by restricting the correlation factor smoothly to valence and outer-core shells (where $95\%$ of valence cusp error lives and $v/c \ll 1$), or applying a radial core cutoff.
- Residual relativistic $l_{\max}^{-1}$ spinor coalescence tail (Kutzelnigg 2008; Li-Shao-Liu 2012): small in amplitude ($\propto \alpha^2$ times the valence cusp), so extrapolate the small remaining $l_{\max}^{-1}$ tail analytically across $l_{\max} = 4, 5, 6$.
- **Payoff if it works:** Cuts basis truncation error at $l_{\max} = 4\text{ to }5$ from $\sim 100\text{ cm}^{-1}$ down to $\sim 1\text{ to }3\text{ cm}^{-1}$, and would be a genuinely novel, publishable method for all-electron relativistic atoms.

---

### Approach 3 (Algorithmic speedup for pure ab initio `CCSDT(Q)`): Spherical semi-separable radial kernels + Tucker/THC rank-reduced relativistic triples

**The unexploited gap:**
- To push pure ab initio monovalent heavy atoms from $\sim 100\text{ cm}^{-1}$ (`LCCSD`) to $\sim 1\text{ to }5\text{ cm}^{-1}$, you need iterative triples $T_3$ and perturbative quadruples `(Q)` plus correlated Breit and QED.
- Four recent tensor-compression breakthroughs have never been fused with spherical atomic symmetry:
  1. `fugu` already compresses radial Coulomb kernels $G_w[k]$ to low-rank Cholesky factors (`O(r_k N_v^3)` PP ladders).
  2. **Tucker-3 rank-reduced CCSDT** (Lesiuk 2020-2022, DOI `10.1021/acs.jctc.9b00985`) cuts full `CCSDT` from $O(N^8)$ to $O(N^6)$ with $< 0.1\text{ kJ/mol}$ error.
  3. **Rank-Reduced Relativistic CC** (Oleynichenko, Rumiantsev, Zaitsevskii & Eliav 2025, DOI `10.1063/5.0274403`, arXiv `2506.21133`) just brought Tucker compression to relativistic CC amplitudes.
  4. **THC-CCSD(T)** (Jiang, Turney & Schaefer 2023, DOI `10.1021/acs.jctc.2c00996`) cuts `(T)` from $O(N^7)$ to $O(N^5)$, and **Space-Time ISDF-THC** (Pimpel et al. 2026, arXiv `2611.26871`) cuts CCSD to $O(N^4)$ at $< 0.1\%$ correlation error.

**Why single atoms are the ideal target:**
- Angular-momentum selection rules ($6j/9j$ coupling) already sparsify atomic $T_3$ by $100\text{ to }1000\times$ relative to a 3D molecule.
- On a radial B-spline grid, smooth radial $T_3(n_1, n_2, n_3)$ blocks per $(\kappa_1, \kappa_2, \kappa_3)$ channel have tiny Tucker rank ($r \sim 8\text{ to }15$).
- **Combined with Approach 2 (spherical X2C-xTC)** plus variational 1-loop QED, Gaunt, and the Shabaev/Anisimova (2022) model recoil operator, full spherical relativistic `CCSDT(Q)` becomes a workstation calculation targeting **$1\text{ to }3\text{ cm}^{-1}$ purely ab initio** ($\Delta\delta_0 \sim 3\text{ to }9 \times 10^{-5}$, i.e., **$0.5\text{ to }2\text{ MHz}$** on Rydberg-Rydberg transitions at $n = 70$).

---

### Approach 4 (Zero-shot cross-element transfer, zero data on target atom): Isoelectronic GP emulation and dimensionless $\lambda_\kappa(Z)$ transfer

Where pure ab initio stops at $5\text{ to }30\text{ cm}^{-1}$, cross-element statistical transfer can cut residuals further **without any experimental measurement on the target atom**, provided you respect the physics:
- **Do not** subtract raw energy residuals across periodic-table rows.
- **Do** emulate along **isoelectronic sequences** (fixed core electron count $N$, varying $Z$: e.g., Rb I $\to$ Sr II $\to$ Y III $\to$ Zr IV; Cs I $\to$ Ba II $\to$ La III), where shell topology is invariant and residuals vary smoothly with $1/Z$. Dipti (2026, *Phys. Rev. A*, DOI `10.1103/wfb8-frj9`) demonstrated Gaussian Process emulation of relativistic atomic levels along the Cd-like isoelectronic sequence with calibrated Bayesian UQ.
- **Do** transfer **dimensionless scaling ratios** $\lambda_\kappa = \Sigma^{\mathrm{exact}}_\kappa / \Sigma^{\mathrm{ab\ initio}}_\kappa \in [0.98, 1.02]$ (Dzuba 2013, DOI `10.1103/PhysRevA.88.042516`) or H-like/muonic screening ratios (Roberts et al. 2022; Sanamyan et al. 2023, DOI `10.1103/PhysRevLett.130.053001`), because 4c DCB + QED already removes the nonlinear $Z\alpha$ relativistic growth.

**Honest boundary:** This is zero-shot transfer from neighboring elements, not strict ab initio. It gives a $2\text{ to }5\times$ reduction on clean closed-core sequences, but cannot guarantee $< 1\text{ cm}^{-1}$ blindly across $d/f$ level crossings.

---

### Approach 5 (Highest practical impact for uncataloged Ritz tables): 1-anchor differentiable Dirac-Brueckner + multiscale QDT (zero Rydberg data needed)

Look at *why* atoms like Fr, $\text{Ba}^+$, $\text{Ra}^+$, Au, Ag, Cu, In, Tl, or $\text{Hg}^+$ lack a Ritz table: nobody measured their $n = 20\text{ to }80$ microwave Rydberg spectrum, **even though their lowest valence levels ($6s, 6p, 7s, 7p$) are already known in NIST ASD to $\sim 0.01\text{ cm}^{-1}$**.

Three surveyed results snap together cleanly here:
1. **1-anchor correlation scaling (`ampsci`, Roberts et al. 2023; Grunefeld et al. 2019, arXiv `1907.02657`):** Adjusting a single dimensionless scale factor $\lambda_\kappa \approx 0.995\text{ to }1.003$ in ab initio $\Sigma^{(\infty)}_\kappa(E, r, r')$ to match just the **lowest valence level** per $\kappa$ collapses errors across all higher $ns, np$ states from $15\text{ to }200\text{ cm}^{-1}$ down to **$\le 1\text{ to }5\text{ cm}^{-1}$**.
2. **Why pure EFT fails where ab initio core + multiscale QDT succeeds:** Odell, Phillips & van Kolck (2023, *Phys. Rev. A* 108, 062817, arXiv `2307.13103`) showed that pure EFT ($-C_4/r^4$ + 1 contact LEC) fails by $\sim 50\%$ on deep bound states, so it cannot transport a ground-state anchor to threshold. Conversely, an **ab initio 4c $\Sigma^{(\infty)}_\kappa(E, r, r')$ core** already gets the radial exchange, relativistic contraction, QED, and long-range $-\alpha_d/(2r^4)$ tail right over the full energy span from $n_0$ to $E = 0$, so 1 deep-state anchor transports cleanly to threshold!
3. **End-to-end differentiable radial solver + Bayesian/MCMC UQ:** Following differentiable SCF (Kasim & Vinko 2021, DOI `10.1103/PhysRevLett.127.126403`), differentiable variable-phase scattering solvers (Awasthi et al. 2026, arXiv `2605.02264`), and MCMC MQDT (Kuroda, Peper & Thompson 2025, arXiv `2507.11487`), make `fugu`'s radial Dirac-Brueckner + `SeatonInterpolator` solver differentiable in $\lambda_\kappa$ and propagate posterior covariances onto $(\delta_0, \delta_2, \delta_4)$.

**What this yields with ZERO Rydberg spectroscopy:** Full Ritz tables $(\delta_0, \delta_2, \delta_4)$ for any unperturbed monovalent atom or ion with **$\Delta\delta_0 \sim 3 \times 10^{-5}\text{ to }1.5 \times 10^{-4}$**, translating to **$\sim 0.5\text{ to }3\text{ MHz}$** accuracy on high-$n$ ($n=70$) Rydberg-Rydberg transitions and Förster resonances, plus sub-MHz zero-anchor accuracy for all $l \ge 3$ series.

*(Cross-vocabulary confirmation from molecular spectroscopy: ExoMol/MARVEL, Tennyson et al. 2024 DOI `10.1016/j.jqsrt.2024.109083`, and Barnfield et al. 2026 arXiv `2604.16073` converged on the exact same principle: never learn raw term energies; refine a low-dimensional smooth physical residual on top of the exact long-range operator.)*

---

### Approach 6 (For perturbed divalent and lanthanide atoms like Sr, Yb, Ba, Ra, Er): NN-pruned relativistic `CI+all-order` R-matrix for threshold $K_{ij}(E)$

Single-channel Ritz tables break down whenever doubly-excited valence perturbers cross the Rydberg series (e.g., $4d6p$ or $5p^2$ in Sr, $4f^{13}5d6s6p$ in Yb). Standard `CI+all-order` (`pCI`, Cheung et al. 2025) cannot reach $n > 15$ directly in a finite cavity, while standard R-matrix (`BSR`/`DBSR`, Zatsarinny & Bartschat 2013; Sakaamini et al. 2021) lacks all-order core-valence correlation.

**The fusion:** Combine **Bilous, Cheung & Safronova's (2024, DOI `10.1103/PhysRevA.110.042818`, arXiv `2408.00477`) neural-network determinant pruning** ($3\times$ basis compression inside `pCI` preserving $\le 1\text{ to }5\text{ cm}^{-1}$ convergence) with a compact **eigenchannel R-matrix box** ($r_0 \approx 25\,a_0$) plus all-order $\Sigma^{(\infty)}$ core correlation to extract the **ab initio multichannel reactance matrix $K_{ij}(E)$** near threshold. Propagating $K_{ij}(E)$ through Seaton MQDT predicts perturber positions, channel mixing, and Landé $g$-factors across all $n$ ab initio, reducing any later experimental MQDT calibration (Peper et al. 2025, arXiv `2406.01482`; Vaillant et al. 2024, arXiv `2403.08742`) from 20+ blind free parameters to 2 or 3 diagonal channel shifts.

---

## 5. Summary comparison and decision matrix

| Approach | Experimental anchors on target atom | Target valence error (cm⁻¹) | High-$n$ ($n=70$) Rydberg-Rydberg error | Novelty / maturity | Fit for `fugu` |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Current `fugu dcb` (LCCSD, $l_{\max}=4$) | 0 (pure ab initio) | $100\text{ to }400\text{ cm}^{-1}$ | $50\text{ to }200\text{ MHz}$ | Shipped | Baseline |
| **1. Direct threshold $\Sigma^{(\infty)}(E=0)$ + ladders + Fu-Gao QDT** | 0 (pure ab initio) | $5\text{ to }15\text{ cm}^{-1}$ | **$3\text{ to }9\text{ MHz}$** | Proven physics, new direct-$E=0$ QDT fusion | **Immediate, high ROI** |
| **2. All-electron spherical X2C-xTC CC** | 0 (pure ab initio) | $1\text{ to }5\text{ cm}^{-1}$ (projected) | **$0.5\text{ to }3\text{ MHz}$** | **Open frontier / publishable breakthrough** | **High-reward R&D** |
| **3. Spherical Tucker/THC relativistic `CCSDT(Q)` + QED** | 0 (pure ab initio) | $1\text{ to }3\text{ cm}^{-1}$ | **$0.5\text{ to }2\text{ MHz}$** | Novel fusion of 2023-2026 tensor methods | Medium-term, pairs with #2 |
| **4. Isoelectronic GP / dimensionless $\lambda_\kappa(Z)$ transfer** | 0 on target (uses neighbors) | $2\text{ to }10\text{ cm}^{-1}$ | $1\text{ to }6\text{ MHz}$ | Clean statistical transfer | Good for SHE / uncataloged ions |
| **5. 1-anchor differentiable $\lambda_\kappa\Sigma^{(\infty)}$ + multiscale QDT** | 1 low-lying NIST level / $\kappa$ (0 Rydberg data) | **$1\text{ to }5\text{ cm}^{-1}$** | **$0.5\text{ to }3\text{ MHz}$** | Immediate engineering win | **Best practical Ritz generator today** |
| **6. NN-pruned `CI+all-order` R-matrix $\to K_{ij}(E)$** | 0 (or 2-3 channel shifts) | $20\text{ to }100\text{ cm}^{-1}$ (0-anchor); MHz (shifted) | Fixes perturber crossings | Active frontier for divalent/lanthanide atoms | Needed for Sr, Yb, Ra, Er |
