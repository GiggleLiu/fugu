---
source: "https://arxiv.org/abs/cond-mat/0101383"
type: "arxiv"
canonical_id: "cond-mat/0101383"
title: "Coupling of nonlocal potentials to electromagnetic fields."
authors: "S. Ismail-Beigi, E. Chang, S. Louie"
year: "2001"
venue: "Physical Review Letters"
arxiv_id: "cond-mat/0101383"
doi: "10.1103/PhysRevLett.87.087402"
full_text: yes
---

# Coupling of nonlocal potentials to electromagnetic fields.

**Authors:** S. Ismail-Beigi, E. Chang, S. Louie

**Citation:** Physical Review Letters, vol. 87 8, pp. 
          087402
        , 2001

**arXiv:** [cond-mat/0101383](https://arxiv.org/abs/cond-mat/0101383)

**DOI:** [10.1103/PhysRevLett.87.087402](https://doi.org/10.1103/PhysRevLett.87.087402)

## Abstract

Nonlocal Hamiltonians are used widely in first-principles quantum calculations; the nonlocality stems from eliminating undesired degrees of freedom, e.g., core electrons. To date, attempts to couple nonlocal systems to external electromagnetic (EM) fields have been heuristic or limited to weak or long wavelength fields. Using Feynman path integrals, we derive an exact, closed-form coupling of arbitrary EM fields to nonlocal systems. Our results justify and clarify the couplings used to date and are essential for systematic computation of linear and especially nonlinear responses.

## Full Text

## Coupling of Nonlocal Potentials to Electromagnetic Fields

Sohrab Ismail-Beigi, Eric K. Chang, and Steven G. Louie
Department of Physics, University of California, Berkeley, CA 94720, and
Materials Sciences Division, Lawrence Berkeley National Laboratory, Berkeley, CA 94720


October 27, 2018


Abstract


Nonlocal Hamiltonians are used widely in first-principles quantum calculations; the nonlocality stems
from eliminating undesired degrees of freedom, e.g. core electrons. To date, attempts to couple nonlocal
systems to external electromagnetic (EM) fields have been heuristic or limited to weak or long wavelength
fields. Using Feynman path integrals, we derive an exact, closed-form coupling of arbitrary EM fields
to nonlocal systems. Our results justify and clarify the couplings used to date and are essential for
systematic computation of linear and especially nonlinear response.


Theoretical study of the electronic response of quantum systems to electromagnetic (EM) probes is
central to understanding experimental results and what they imply about the structure of matter. It is now
possible to predict the response, from first principles, with sufficient accuracy to compare quantitatively
to experiment [1]. Nonlocal pseudopotentials are a key ingredient of many ab initio electronic structure
calculations as they eliminate the largely inert and thus physically unimportant core electrons. The price
paid is that the valence electrons feel a nonlocal atomic potential.
Hence, it is vital to know how electrons moving in nonlocal potentials couple to EM fields. Early work

[2] found the coupling within the effective-mass framework. To date, refs. [3, 4, 5] represent the only first
principles attempts to find the coupling, but with limited success. In ref. [3], the coupling terms involve
an integral of the field over an unspecified path. Path ambiguity, discussed below, is a central problem
that leads to non unique couplings and incorrect quantitative results. Ref. [4] stops at the formal level due
to operator ordering ambiguities, and an explicit, practical form of the coupling is given only for the long
wavelength (i.e. dipole) approximation. This treatment excludes the description of AC magnetic fields or,
more generally, spatially varying EM fields. Operator ordering problems also force the results of ref. [5] to
be limited to linear (i.e. weak) coupling.
Other attempts are also limited to linear coupling [6, 7] where physical intuition leads to replacing the
momentum by the velocity operator. When seeking nonlinear response, the coupling is either considered
only for longitudinal fields [8, 9] or only within the long wavelength (dipole) approximation [10].
Our work presents a rigorous derivation of an explicit, closed-form expression for the coupling of nonlocal
systems to arbitrary EM fields. The value of this result is several fold: e.g., having the correct coupling
is essential for accurate and systematic ab initio calculation of linear and nonlinear response. Aside from
first principles methods, many semi-empirical or phenomenological models use nonlocal Hamiltonians with
tight-binding like hopping terms. There have been only heuristic attempts to couple such systems to EM
fields [11]. Our results justify the assumed forms of previous couplings.
Although ab initio calculations involve interacting electrons, nonlocal potentials are one-body operators.
For clarity, we derive our results for a one-electron system. The results generalize directly to the interacting
case.
A main principle of electrodynamics is gauge-invariance. A particle in a local potential U (r) is governed
by the Hamiltonian H [ˆ] 0(ˆr, ˆp) = ˆp [2] /2m + U [ˆ] (ˆr). The standard prescription for the gauge-invariant coupling
uses the minimal substitution ˆp → Π [ˆ] ≡ pˆ − A [ˆ] (ˆr, t) (A is the vector potential). The coupled Hamiltonian is
HˆA(ˆr, ˆp) = ˆΠ [2] /2m + ˆU (ˆr) + q ˆφ(ˆr, t) (φ is the electrostatic potential). We use units where q/c = ¯h = 1 (q is
the particle’s charge and c the speed of light).


1


The problem of interest, however, has a nonlocal potential Vnl with Hamiltonian


Hˆ0 = pˆ [2] /2m + U [ˆ] (ˆr) + V [ˆ] nl, (1)

where Vnl(r, r [′] ) ≡⟨r|V [ˆ] nl|r [′] ⟩̸= 0 for r ̸= r [′] . Gauge-invariance demands that Vnl depend on A. A major
obstacle to finding H [ˆ] A is that Vnl(r, r [′] ) is not specified in terms of the canonical operators (ˆr, ˆp). Below,
we first rewrite Vnl in terms of (ˆr, ˆp), and then perform minimal substitution in an unambiguous manner to
find H [ˆ] A.
Starting with V [ˆ] nl, we perform a Weyl transformation to obtain an equivalent operator W [ˆ] of (ˆr, ˆp) [12]:




     -     Wˆ (ˆr, ˆp) = ds e [−][i][p][ˆ][·][s][/][2] Vnl ˆr + [s]



2




[s]

2 [,][ ˆ][r][ −] 2 [s]




e [−][i][p][ˆ][·][s][/][2] . (2)



It is straightforward to show that ⟨r|W [ˆ] (ˆr, ˆp)|r [′] ⟩ = ⟨r|V [ˆ] nl|r [′] ⟩. Thus V [ˆ] nl and W [ˆ] are the same operator. We
now have written the Hamiltonian without fields as


Hˆ0(ˆr, ˆp) = ˆp [2] /2m + ˆU (ˆr) + ˆW (ˆr, ˆp) . (3)


For the equivalent classical system, W(r, p) is a function of the numbers r and p given by

                 (r, p) = ds Vnl(r + s/2, r s/2) e [−][i][p][·][s] . (4)
W        
At this stage, we would like to employ the minimal substitution ˆp → Π [ˆ] in Eq. (3) to find the coupled
Hamiltonian H [ˆ] A. Unfortunately, the components of Π [ˆ] do not commute so that initially equivalent orderings
of operators in W [ˆ] lead to physically different couplings: e.g., ˆpxpˆy = ˆpypˆx but Π [ˆ] xΠ [ˆ] y ̸= Π [ˆ] yΠ [ˆ] x since

[ Π [ˆ] x, Π [ˆ] y] = iBz. Continuing along this line requires applying ordering postulates to the operators in W [ˆ]
before minimal substitution to guarantee unambiguous final results. Only for long wavelengths (i.e. spatially
uniform A) is the substitution unambiguous, and the results of [4, 10] are limited to this case. Similarly,
this same ordering issue forced the results in [5] be limited to first order in A.
An equivalent statement of the problem is that different evaluations of e [−][i][p][ˆ][·][s][/][2] in Eq. (2) correspond to
translating by s/2 along different paths. This path ambiguity is present in [3] where line integrals of A are
used. When A is constant, all paths give identical results. But once A has spatial variation, different paths
contribute different phases leading to non unique differing couplings.
To find the solution, we first consider the classical system governed by W(r, p). Minimal substitution is
well defined classically since p and r are commuting numbers. The classical coupled Hamiltonian is


A(r, p) = Π [2] /2m + U (r) + (r, Π) + φ(r, t) . (5)
H W

Next, the Feynman path-integral formulation provides the quantum evolution of a system by summing over
its classical dynamics. The propagation amplitude K between the two space-time points (r [′], 0) and (r, t) in
the operator formulation is given by [13]

                -                 - t                 K(r, t; r [′], 0) r T exp i dτ H [ˆ] A(τ ) r [′]
≡ ⟨ |            - 0 | ⟩

= δ(r r [′] ) it r H [ˆ] A(t) r [′] + O(t [2] ) . (6)
                     -                      - ⟨ | | ⟩

Now K also equals the result of the Feynman formulation where we sum over all classical trajectories in
phase space (r, p) weighted by each path’s action S [14]:

                  - ′                  K(r, t; r [′], 0) = D[r] D[p] e [iS], (7)

                  - t
S = dτ [p(τ ) ˙r(τ ) A(r(τ ), p(τ ))] . (8)

0                          - −H


The prime on the r path integral means that we only sum over paths where r(0) = r [′] and r(t) = r.


2


We seek the quantum Hamiltonian H [ˆ] A(t) which is the O(t) term in Eq. (6). Hence we will expand the
path integral of Eq. (7) to O(t) and extract H [ˆ] A(t).
We now use the fact that W(r, p) is generally bounded, i.e. |W(r, p)| < C for some number C. This is
true for atomic pseudopotentials Vnl(r, r [′] ) which are smooth and have compact support. Thus when t 0,
→
the contribution of the W term to S in Eq. (8) is O(t). Hence we need expand only to linear order in W:

K = Kloc + Knl,

               - ′                Kloc = D[r] D[p] e [iS][loc],

                - ′                 -                 Knl = i D[r] D[p] dτ (r, Π) e [iS][loc],

           - W

               
                                         Sloc = dτ [′][ �] p ˙r Π [2] /2m U (r) φ(r, τ [′] ) . (9)
                                          -                                           -                                           -                                           

The local propagator Kloc describes the textbook situation of a local potential and is given by

Kloc = δ(r − r [′] ) − it ⟨r|H [ˆ] loc|r [′] ⟩ + O(t [2] ), (10)

where H [ˆ] loc = Π [ˆ] [2] /2m + U [ˆ] + qφ [ˆ] . Thus, we concentrate on the nonlocal propagator Knl.
The local potential U + qφ depends only on r(τ ) and τ and not on p. Hence as t → 0, the contribution
to Sloc from U + qφ is O(t). We ignore this contribution to Knl since it leads to terms of O(t [2] ). However,
p scales as p ∼ (r − r [′] )/t = O(1/t) so expanding in t will fail for terms involving p. Thus we must perform
the p integral explicitly. At fixed r, we change variables from p to Π:




      - ′
dτ [′] A·r˙
Knl = i D[r] e [i] [�] Ξ, (11)

   



   -    dτ [′] [Π·r˙ −Π [2] /2m]
Ξ D[Π] dτ (r(τ ), Π(τ )) e [i][ �]
≡ W




  -  = dτ W r(τ ),

δ [−] r˙( [iδ] τ



δr˙(τ )



��
dτ [′] [Π·r˙−Π [2] /2m]
D[Π]e [i] [�]




   -   = dτ W r(τ ),
N δ [−] r˙( [iδ] τ



δr˙(τ )




e [im/][2] [�] dτ [′] r˙ [2] . (12)



Above, we use a functional derivative to pull W out of the Π integral. This allows us to perform the Gaussian
Π integral, which yields a normalization constant N .
Using the definition of W from Eq. (4), we have



2




 W r,

[−] δ [iδ] r˙



δr˙




- - = ds Vnl r + [s]




[s]

2 [,][ r][ −] 2 [s]




e [−][s][·][ δ] δ



δr˙
. (13)



The exponentiated functional derivative translates ˙r:




      -       -       - ′       Knl = i dτ ds D[r]Vnl r(τ ) + [s]

   - N 2




[s]

2 [,][ r][(][τ] [)][ −] 2 [s]



2




×



dτ [′] (m[˙r−sδ(τ [′] −τ )] [2] /2+A·r˙)
e [i] [�] (14)



Note that changing the order of the integrals does not change the final result. We now change variables, at
fixed s and τ, from r(τ ) to f (τ ) as follows:


r(τ [′] ) = f (τ [′] ) + [r [′] + s θ(τ [′]               - τ ) + (r − r [′]               - s)τ [′] /t] . (15)

where dθ(x)/dx = δ(x). This choice follows from the action of Vnl in Eq. (14): Vnl causes a transition
from r(τ ) − s/2 to r(τ ) + s/2 at time τ . We parameterize the paths as fluctuations f about a straight-line
path with a discontinuity of size s at time τ (term in brackets). With this choice, f obeys the conditions
f (0) = f (t) = 0.


3


Upon substituting f, we have




      -       -       -       Knl = i dτ ds D[f ]Vnl r(τ ) + [s]

   - N 2




[s]

2 [,][ r][(][τ] [)][ −] 2 [s]




×



dτ [′] (mf [˙] [2] /2+A·r˙)
e [im/][2(][r][−][r][′][−][s][)][2][/t][+][i] [�]



2



�The conditions ont f permit the Fourier expansion f (τ [′] ) = [�] n [f][n][ sin(][πnτ][ ′] - [/t][).] The kinetic integral is
0 [dτ][ ′][ ˙][f][ 2][ =][ π][2][/][2][ �] n [n][2][f] n [ 2][/t][. We now note that for any analytic function][ g][(][x][),] dx g(x)e [ix][2][/t] = √iπt[g(0) +



0 [dτ][ ′][f][ 2] [ π][2][/][2] n [n][2][f] n [ 2][/t][. We now note that for any analytic function][ g][(][x][),] dx g(x)e [ix] [/t] = iπt[g(0) +

O(t [2] )], so that within an integral we may set e [ix][2][/t] = √iπt[δ(x) + O(t [2] )]. Since Knl is already O(t) and we



O(t [2] )], so that within an integral we may set e [ix] [/t] = iπt[δ(x) + O(t [2] )]. Since Knl is already O(t) and we

ignore terms of O(t [2] ), we replace e [ix][2][/t] by √iπtδ(x) everywhere in the above integral: this applies to the

fn [2][/t][ as well as to the (][r][ −] [r][′][ −] [s][)][2][/t][ terms. Physically, fluctuations in][ f][ and][ s][ contribute a wildly oscillating]
large phase asTherefore, we set t → 0 so only the stationary phase contribution at f = 0, s = r − r [′], absorb all constants from the integrations into f = 0 and s = r − r [′] Nremains when [′], and arrive at t → 0.




       Knl = i [′] dτ e [i] [�] dτ [′] A· ˙x

   - N ×



2




, (16)



Vnl




x(τ, τ ) + [r][ −] [r][′]




[r][′], x(τ, τ )

2 - [r][ −] 2 [r][′]



x(τ, τ [′] ) r(τ [′] ) f =0,s=r−r′ = r [′] + (r r [′] ) θ(τ [′] τ ) .
≡ |    -    


Since we definedThe final hurdle involves evaluating dθ(x)/dx ≡ δ(x) and δ( [�] −dτx) = [′] A δ · ˙(xx in Eq. (16). We replace the), we have θ(0) = 1/2 so x(τ, τ δ() =x) appearing in ˙ r [′] + (r − r [′] )/x2. by any
smooth, non-negative function g(x) of compact support about x = 0 with width much smaller than t and
unit integral. We then replace θ(x) by G(x) where dG(x)/dx = g(x), so G increases monotonically from 0
to 1 in a width much smaller than t. The integral is then

          - t           - r



t  - r

0 dτ [′] A(x(τ, τ [′] ), τ [′] ) · ˙x(τ, τ [′] ) = r [′]



r [′] [A][(][x][, t][)][ ·][ d][x][ +][ O][(][t][2][)][ .]



We evaluate A at t since any explicit time dependence of A changes Knl by O(t [2] ), which is ignored. The
integral is then just along a straight line from r [′] to r.
After replacing the τ integral by t in Eq. (16), our nonlocal propagator is Knl =
it [′] Vnl(r, r [′] ) exp(i [�] r [r][′][ A][ ·][ d][x][) +][ O][(][t][2][). Recovery of the correct propagator for][ A][ = 0 requires][ N][ ′][ = 1.]

- N
Combining Knl with Kloc (Eq. (10)), we have as our central result the following gauge-invariant quantum
Hamiltonian



HˆA = (ˆp qA [ˆ] /c) [2] /2m + U [ˆ] + qφ [ˆ] + V [ˆ] nl [A] [,] (17)
      -      - r



r V [ˆ] nl [A] = Vnl(r, r [′] ) e
⟨ | [|][r][′][⟩]



iq - r
hc¯ [′]



r

r [′][ A][(][x][,t][)][·][d][x] (straight-line). (18)



In practice, we often use perturbation theory to compute response functions: we set H [ˆ] A = H [ˆ] 0 + H [ˆ] [int] and
work to a desired order in the interaction H [ˆ] [int] . We expand the above result to all orders in A:




[ + ˆ][A][ ·][ ˆ][p][)]

+ [q][2][ ˆ][A][2]
2mc 2mc [2]



HˆA = ˆH0 + q ˆφ
       - [q][(ˆ][p][ ·][ ˆ][A] 2mc [ + ˆ][A][ ·][ ˆ][p][)]




- r



nl [,]
2mc [2][ + ˆ][V][ int]




iq



¯hc



r V [ˆ] nl [int]
⟨ | [|][r][′][⟩] [=][ V][nl][(][r][,][ r][′][)]



�∞


k=1



1
k!



r �k

. (19)
r [′][ A][ ·][ d][x]



In relation to previous work, a coupling similar to Eq. (18) is given in Ref. [3] but only after the straight
line path is assumed with no justification. Refs. [4] and [10] both find a result equivalent to the special case
of Eq. (18) in the limit of spatially constant A. In Ref. [5], the linear term (k = 1) of Eq. (19) is derived
correctly, but attempts at finding a general expression for arbitrary A are stymied by operator ordering
problems.


4


### 40 30


### Diamond: LDA+RPA


### 20 10 0

|Col1|Col2|Col3|Col4|Col5|p<br>v|Col7|
|---|---|---|---|---|---|---|
||||||||
|||15|%−20%|%−20%|effect|effect|
||||||||
||||||||

### ω (eV)

Figure 1: Absorption spectrum for diamond: ε2(ω) vs. ω in eV. The dashed curve uses the momentum
operator, the solid curve uses the velocity operator.


We now apply our result to the case of linear optical response where the wavelength of A is much greater
than atomic dimensions and we set A constant over the nonlocal range of Vnl. For the Coulomb gauge
∇· A = φ = 0, the linear coupling is (k = 1 term of Eq. (19))

Hˆ1 [int] = A(t) qvˆ/c where ˆv i[ˆr, H [ˆ] 0]/¯h . (20)

            - [ˆ]            - ≡−

Here, ˆv = dˆr/dt is the velocity operator. This result justifies the intuition that A couples to the current
j = qv. For a local system v = p/m as expected. The difference between velocity and momentum has been
stressed when computing optical response [6, 8, 10, 15]. However, those works assume the long wavelength
limit or couple only to longitudinal fields. Our result is a direct demonstration that in the Coulomb gauge,
the coupling of electrons to long waves is via the velocity operator. To show the significance of nonlocality,
we perform ab initio pseudopotential density functional calculations [16]. Figure 1 shows the RPA absorption
spectrum, ε2(ω) with a 0.2 eV Lorentzian broadening, where either the momentum or velocity operator is
employed. The effect of nonlocality is 15% to 20%, non negligible when aiming for quantitative comparison
to experiment.
Next, we study electrons in a uniform magnetic field. Magnetic fields provide a novel application of our
result since A must vary spatially so that the usual long wavelength approximation is invalid. We calculate
the magnetic susceptibility χ = −∂ [2] E/∂ [2] B of atomic carbon and neon. We choose A = −B(0, 0, x + a):
the gauge center is offset from the ionic nucleus to simulate the realistic case when many atoms are present.
We choose a = 4 a.u. as a reasonable value. We use s and p Kleinmann-Bylander nonlocal projectors [16]
(p local) and compute χ following ref. [7]. Calculating χ requires the linear and quadratic couplings, both
of which have nonlocal terms. For linear coupling, using ˆv instead of ˆp/m has been advocated [7], whereas
the quadratic nonlocal term of Eq. (19) is truly novel. Table 1 shows results for χ when using various
possible couplings: (1) the traditional local coupling (ˆp − A [ˆ] ) [2] /2m; (2) the linear coupling is from Eq. (19)
but the quadratic coupling is the local A [ˆ] [2] /2m; (3) both linear and quadratic couplings are from Eq. (19);
(4) all-electron results excluding the contribution of the core 1s states. Method (1) is qualitatively incorrect
as it is not gauge-invariant. Using the correct linear coupling (method 2) greatly improves the quality of
the results. However, the inclusion of our novel nonlocal quadratic terms (method 3) yields χ in excellent
quantitative agreement with the desired all-electron results.
We emphasize that Eq. (18) gives the coupling to any order in A. This allows, for the first time, for direct


5


−χ 1 2 3 all-elec. expt[7]
C -40.1 16.9 12.80 12.85         Ne -62.4 6.15 7.76 7.75 7.2


Table 1: Negative of valence atomic magnetic suceptibility −χ in cm [3] /mole. See text for details.


and systematic calculation of high-order nonlinear responses without resort to longitudinal-only couplings

[8] or to the long wave limit for the transverse case [9, 10, 17].
Finally, our result bears directly on systems with generic nonlocal hopping terms, e.g. tight-binding
systems, where electrons hop from a localized state β on site R [′] to a state α at R with amplitude tαβ(R, R [′] ).
Our result shows that, in the extreme tight-binding limit, the EM coupling modifies the amplitude to become� tαβ(R, R [′] ) exp hc¯iq �RR [′][ A][ ·][ d][x] . This justifies the straight-line integral used in the Peierls substitution and

does not suffer from path ambiguity [11].
This work was supported by NSF grant #DMR-0087088 and by the Office of Energy Research, Office
of Basic Energy Sciences, Materials Science Division of the U.S. Department of Energy contract #DEAC03-76SF00098. We thank Kevin Mitchell and Andrew Charman for illuminating the importance of Weyl
transformations. Young-Gui Yoon provided helpful criticism of the ideas leading to this work. Computer
time was provided by the DOE at the Lawrence Berkeley National Laboratory’s NERSC center.

#### References


[1] See, e.g., articles in Quantum Theory of Real Materials, J. R. Chelikowsky and S. G. Louie, eds. (Kulwer
Academic Publishers, Norwell MA (1996)).


[2] J. M. Luttinger, Phys. Rev. 84, 814 (1951); J. M. Luttinger and W. Kohn, Phys. Rev. 97, 869 (1955);
W. Kohn, Phys. Rev. 115, 1460 (1959).


[3] A. M. Kolorev, Sov. J. Nuc. Phys. 6, 256 (1968).


[4] A. F. Starace, Phys. Rev. A 3, 1242 (1971).


[5] H. Zhong, Z. H. Levine, D. C. Allan, and J. W. Wilkins, Phys. Rev. B 48, 1384 (1993).


[6] S. Baroni and R. Resta, Phys. Rev. B 33, 7017 (1986); M. S. Hybertsen and S. G. Louie, Phys. Rev. B
35, 5602 (1987).


[7] F. Mauri and S. G. Louie, Phys. Rev. Lett. 76, 4246 (1996).


[8] Z. H. Levine and D. C. Allan, Phys. Rev. Lett. 63, 1719 (1989); Phys. Rev. B 42, 3567 (1990); 43, 4187
(1991); 44 12781 (1991).


[9] A. Dal Corso, F. Mauri, A. Rubio, Phys. Rev. B 53, 15638 (1996).


[10] R. Girlanda, A. Quattropani and P. Schwendimann, Phys. Rev. B 24, 2009 (1981); A. Quattropani and
R. Girlanda, Solid State Commun. 38, 1041 (1981); E. Piparo and R. Girlanda, Il Nuovo Cimento 14D,
679 (1992); R. Del Sole and R. Girlanda, Phys. Rev. B 48, 11789 (1993).


[11] M. Graf and P. Vogl, Phys Rev. B 51, 4940 (1995) and references therein.


[12] H. Weyl, Z. Phys. 46, 1 (1927); E. P. Wigner, Phys. Rev. 40, 749 (1932); M. M¨uller, J. Phys. A 32,
1035 (1999) and references therein.


[13] J. W. Negele and H. Orland, Quantum Many-particle Systems, Perseus Books, Reading (1998).


[14] A. M. Zagoskin, Quantum Theory of Many-Body Systems, Springer-Verlag, New York (1998).


6


[15] B. Adolph, V. I. Gavrilenko, K. Tenelsen, F. Bechstedt, and R. Del Sole, Phys. Rev. B 53, 9797 (1996).


[16] M. C. Payne, M. P. Teter, D. C. Allan, T. A. Arias, and J. D. Joannopoulos, Rev. Mod. Phys. 64, 1045
(1992), and references therein.


[17] G. F. Bertsch, J.-I. Iwata, A. Rubio, and K. Yabana, Phys. Rev. B 62, 7998 (2000).


7
