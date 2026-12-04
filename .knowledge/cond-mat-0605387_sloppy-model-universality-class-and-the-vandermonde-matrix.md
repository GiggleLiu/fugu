---
source: "https://arxiv.org/abs/cond-mat/0605387"
type: "arxiv"
canonical_id: "cond-mat/0605387"
title: "Sloppy-model universality class and the Vandermonde matrix."
authors: "J. Waterfall, Fergal P. Casey, Ryan N. Gutenkunst, K. S. Brown, C. Myers, P. Brouwer, V. Elser, J. Sethna"
year: "2006"
venue: "Physical Review Letters"
arxiv_id: "cond-mat/0605387"
doi: "10.1103/PhysRevLett.97.150601"
full_text: yes
---

# Sloppy-model universality class and the Vandermonde matrix.

**Authors:** J. Waterfall, Fergal P. Casey, Ryan N. Gutenkunst, K. S. Brown, C. Myers, P. Brouwer, V. Elser, J. Sethna

**Citation:** Physical Review Letters, vol. 97 15, pp. 
          150601
        , 2006

**arXiv:** [cond-mat/0605387](https://arxiv.org/abs/cond-mat/0605387)

**DOI:** [10.1103/PhysRevLett.97.150601](https://doi.org/10.1103/PhysRevLett.97.150601)

## Abstract

In a variety of contexts, physicists study complex, nonlinear models with many unknown or tunable parameters to explain experimental data. We explain why such systems so often are sloppy: the system behavior depends only on a few "stiff" combinations of the parameters and is unchanged as other "sloppy" parameter combinations vary by orders of magnitude. We observe that the eigenvalue spectra for the sensitivity of sloppy models have a striking, characteristic form with a density of logarithms of eigenvalues which is roughly constant over a large range. We suggest that the common features of sloppy models indicate that they may belong to a common universality class. In particular, we motivate focusing on a Vandermonde ensemble of multiparameter nonlinear models and show in one limit that they exhibit the universal features of sloppy models.

## Full Text

The sloppy model universality class and the Vandermonde matrix


Joshua J. Waterfall [1], Fergal P. Casey [2], Ryan N. Gutenkunst [1], Kevin S. Brown [3],
Christopher R. Myers [4], Piet W. Brouwer [1], Veit Elser [1], James P. Sethna [1]

1 Laboratory of Atomic and Solid State Physics, Cornell University, Ithaca, NY 14853, USA
2 Center for Applied Mathematics, Cornell University, Ithaca, NY 14853, USA
3 Department of Molecular and Cellular Biology,
Harvard University, Cambridge, MA 02138, USA and
4Cornell Theory Center, Cornell University, Ithaca, NY 14853, USA
(Dated: June 16, 2021)


In a variety of contexts, physicists study complex, nonlinear models with many unknown or
tunable parameters to explain experimental data. We explain why such systems so often are sloppy;
the system behavior depends only on a few ‘stiff’ combinations of the parameters and is unchanged as
other ‘sloppy’ parameter combinations vary by orders of magnitude. We contrast examples of sloppy
models (from systems biology, variational quantum Monte Carlo, and common data fitting) with
systems which are not sloppy (multidimensional linear regression, random matrix ensembles). We
observe that the eigenvalue spectra for the sensitivity of sloppy models have a striking, characteristic
form, with a density of logarithms of eigenvalues which is roughly constant over a large range. We
suggest that the common features of sloppy models indicate that they may belong to a common
universality class. In particular, we motivate focusing on a Vandermonde ensemble of multiparameter
nonlinear models and show in one limit that they exhibit the universal features of sloppy models.


PACS numbers: 02.30.Zz, 05.10.-a, 87.15.Aa, 87.16.Xa, 89.75.-k



Systems with many parameters are often sloppy. For
practical purposes their behavior depends only on a few
stiffly constrained combinations of the parameters; other
directions in parameter space can change by orders of
magnitude without significantly changing the behavior.
Given a suitable cost C(p) measuring the change in system behavior as the parameters p vary from their original values p [(0)] (e.g., a sum of squared residuals), the
stiff and sloppy directions can be quantified as eigenvalues and eigenvectors of the Hessian of the cost:�� Hij =
∂ [2] C/∂pi∂pj p [(0)][ .]

Figure 1 shows the eigenvalues of the cost Hessian for
many different systems; those in (a), (b), (c), (d) and
(h) are all sloppy. The sensitivity of model behavior to
changes along an eigenvector is given by the square root
of the eigenvalue—therefore the range in eigenvalues of
roughly one million for the sloppy models means that
one must change parameters along the sloppiest eigendirection a thousand times more than along the stiffest
eigendirection in order to change the behavior by the
same amount. Although anharmonic effects rapidly become important along sloppy eigendirections, a principal
component analysis of a Monte-Carlo sampling of lowcost states has a similar spectrum of eigenvalues [1]; the
sloppy eigendirections become curved sloppy manifolds
in parameter space. Similar sloppy behavior has been
demonstrated in fourteen systems biology models taken
from the literature [2, 3], and in three multiparameter
interatomic potentials fit to electronic structure data [4].
In these disparate models we see a common, peculiar behavior: the nth stiffest eigendirection is more important
than the (n+1)th by a roughly constant factor, giving a
total range of eigenvalues of typically over a million for



any model with more than eight parameters. We call systems exhibiting these characteristic features sloppy models.
This sloppiness has a number of important implications. In estimating prediction errors, sloppiness affects
both the estimation of statistical errors due to uncertainties in the experimental data [2, 3] and allows an estimation of systematic errors due to imperfections in the models (for example in interatomic potentials [4] and density
functional theory [7]). It makes extracting parameter values from fits to sloppy models ill-posed [2, 8]. Conversely,
it is much more efficient to improve the predictivity of a
model by fitting parameters to system behavior than by
designing experiments that precisely determine the individual parameter values [3]. Sloppy problems are also
better approached with optimization algorithms [9, 10]
(like the Levenberg–Marquardt and Nelder–Mead methods) which can adapt to widely diverging step sizes along
different parameter combinations.
Let us begin with the famously ill posed problem of
fitting a sum of exponentials to data [11, 12]. Consider a mixture of equal amounts of N radioactive elements whose decay signal is thus the sum of N exponentials with decay rates (γ1 [(0)][, . . ., γ] N [(0)][).] We define a cost function for general decay rates as C =
21 �0∞ [(][�] i [N] =1 [exp(][−][γ][i][t][)] [−] [�] i [N] =1 [exp(][−][γ] i [(0)] t)) [2] d log t (spacing the ‘data points’ equally in log time makes analyzing large ranges of decay constants convenient). Because
the decay constants are positive and can have a large
range of sizes, we use their logarithms as our parameters (pi = log γi), giving model sensitivity to relative
changes in the decay rates. The resulting Hessian is
Hij|p(0) = 2γi [(0)] γj [(0)] /(γi [(0)] + γj [(0)][)][2][.] For the twelve ra

2



0
10
-1
10
-2
10
-3
10
-4
10
-5
10
-6
10
-7
10
~~(a)~~ ~~(b)~~ ~~(c)~~ ~~(d)~~ ~~(e)~~ ~~(f)~~ ~~(g)~~ ~~(h)~~


FIG. 1: Eigenvalues giving the stiffness/sloppiness of various
models as parameters are varied. Each spectrum has been
shifted so that the largest eigenvalue is one. (a) Growth factor
signaling model (coupled nonlinear ODEs) for PC12 cells [2],
as the 48 parameters (rate and Michaels-Menten constants)
are varied. (b) Variational wave-function used in quantum
Monte-Carlo, as the Jastrow parameters (for electron-electron
coincidence cusps) are varied, (c) Radioactivity time evolution
for a mixture of twelve common radionuclides as the halflives γi are varied. The radionuclides are those available from
Perkin-Elmer [5] with half-lives less than 100 days. (Only the
first nine eigenvalues are shown.) (d) The same exponential
decay model as in (c) with 48 decay constants γi randomly
spread over a range of e [50] . (e) One random 48×48 matrix
in the Gaussian Orthogonal Ensemble (GOE) (not sloppy).
(f) A product of five random 48×48 matrices, illustrating the
random product ensemble (not sloppy, but ill conditioned).
(g) A plane in 48 dimensions fit to 68 data points, the same
number and data points as for the biology model in column (a)
(Wishart statistics, not sloppy). (h) A polynomial fit to data,
as the 48 monomial coefficients are varied (the Hilbert matrix [6], sloppy).


dionuclides described in the caption to Figure 1 (c), the
eigenvalues of the Hessian are each separated by nearly
one decade; the sloppiest mode has an eigenvalue a factor of 10 [10] smaller (less important) than the stiffest. This
is not the result of an inaccurate mathematical description, it is true for the correct model and parameters with
a complete complement of data. The origin of sloppiness
is not a simple lack of data where trivial overparameterization leads to unidentifiable parameters.


Unless the individual lifetimes are well separated, the
net radiation cannot be used to measure the lifetimes
reliably. The difficulty is that the signal is the sum of
many functions with similar shapes; one can generate
almost identical signals with wildly different values for
the parameters. Similarly, the sloppiness in more realistic
models is presumably due to the compensation of subsets
of parameters with similar effects. If we pick 48 lifetimes
whose logarithms are instead uniformly distributed over



a range of 2ǫ = 50 (largest/smallest ≈ e [50] ≈ 10 [21] ), the
density of levels and the variation in spacings between
neighboring levels in the new spectrum (Figure 1(d)) is
similar to that of the real-life models in 1(a) and (b).
While a large number of models are sloppy, not all
multiparameter models share this quality. The simplest
form of multiple linear regression, which is in essence fitting a plane through the origin to a cloud of points, is
not sloppy. The Hessian matrix for this type of model
is the sample covariance matrix of the data points and
is known as a Wishart matrix [13]. The eigenvalues of
a Wishart matrix are described by the Marˇcenko-Pastur
distribution [14] and an example is seen in Figure 1(g).
The classic ensembles of Random Matrix Theory [15, 16]
(Figure 1(e)) have uniform eigenvalue densities instead
of the exponentially large range characteristic of sloppy
systems. The ensemble of products of random matrices [17] (Figure 1(f)) does mimic the exponential spacing
of (singular) values but in this case the variance of level
spacings is proportional to the mean spacing. Toward
the end of this paper we will see that for sloppy models, in the limit of large spacings, the variance is instead
independent of the mean.
Why are so many models sloppy? We can gain insight
by considering fitting data for x ∈ [0, 1] with polynomials. If one considers the polynomials of order N to
be sums of monomials, y(x, p) = [�][N] i=0 [p][i][x][i][, the Hes-]
sian is Hij = 2AN = i+j2+1 [, the famously ill-conditioned]
Hilbert matrix (Figure 1(h)). Indeed, the coefficients of
the monomials are known to be poorly determined in
such polynomial fits [9]. Suppose we instead generate the
same polynomial fit, but parameterize our polynomial as
a sum of the appropriate shifted Legendre polynomials
y(x, p [′] ) = [�][N] i=0 [p] i [′][L][i][(][x][);][ L][0][ = 1,][ L][1][ =] √3(2x 1), L2 =



y(x, p [′] ) = i=0 [p] i [′][L][i][(][x][);][ L][0][ = 1,][ L][1][ =] 3(2x − 1), L2 =

√5(6x [2] 6x +1), . . . . The shifted Legendre polynomials



5(6x [2]  - 6x +1), . . . . The shifted Legendre polynomials
are orthonormal in the L [2] norm on [0, 1], and the Hessian
in the p [′] basis is the identity matrix. By changing our
parameterization from monomial coefficients p to coefficients p [′] in the appropriate orthonormal basis, our sloppiness is completely cured. The sloppiness is due to the
fact that the monomial coefficients (natural from many
perspectives) are a perverse set of coordinates from the
point of view of the behavior of the resulting polynomial.
We can quantify this by noting that the transformation
SN from the monomial basis to the orthonormal basis
(the coefficients of the shifted Legendre polynomials) has
a tiny determinant, and therefore the volume enclosed by
the monomial basis vectors shrivels and becomes greatly
distorted under the transformation. This determinant
can be found by noting that SN gives a Cholesky decomposition of the Hilbert matrix AN = SN [⊤][S][N][, and]

thus det SN = det AN = ( [�][N] i=1 [−][1][(][i][!))][2][/] ��2j=1N −1(j!)

[√]

[6]. Physically, the monomials all have roughly the same
shape (starting flat near zero, and rising sharply at the
end near one), and can be exchanged for one another,


while the orthogonal polynomials all have quite distinct
shapes. In nonlinear sloppy models the sloppiness is more
difficult to remove: (a) the transformation to unsloppy
parameters will be nonlinear away from the optimum,
often not even single-valued, (b) we may not have the insight or the ability to change parameterizations to those
natural for fitting purposes, and (c) often the natural
parameterization is determined by the science (as in biochemical rate constants, arbitrary linear combinations of
which are not biologically motivated).
What causes this even distribution of relative stiffnesses over so many decades of scales? To form strong
conclusions about sloppy models we must establish criteria sufficient to exclude the large variety of multiparameter systems that will not be sloppy. First, we specialize
to models where the cost is a sum of squared residuals C(p) = [�] m [r] m [2] [, where the sum may be continuous]
(e.g., an integral over time) and rm = ym(p) − dm is
the deviation of theory y(p) from the experimental datum dm; all of our examples of sloppy models are of this
type. Second, to avoid including systems where each parameter is the subject of a separate experiment isolating that component, we make the (strong) assumption
that all of the residuals rm(p) depend on the parameters p in a symmetric fashion (e.g., permuting p leaves
rm unchanged). This allows us to recast the residuals
into the basis of power sum polynomials of the parameters, rm(µ1, µ2, . . . ), µk = [�][N] i=1 [p] i [k][, which can also be]
viewed as the moments of the parameter distribution.
Third, we noticed that in fitting exponentials the compensable nature of different parameters increased when
they were restricted to smaller ranges; here we will assume that the parameters are all confined to a small range
pi ∈ [¯p ± ǫ]. Thus if we define ǫi = pi − p¯, the residuals
mentsrm(µ1 µ, µk2 =, . . . [�] ) can be written as functions of the mo- [N] i=1 [ǫ] i [k][.]
In general the Hessian is



3

det(V ) = [�] i<j [(][ǫ][i][ −] [ǫ][j][). As][ ǫ][ →] [0 this product is tiny,]
det(V ) = O(ǫ [N] [(][N] [−][1)][/][2] ). While the elements of A do,
in general, depend on the parameter values, they either
approach a constant or zero in this limit and we can see
that the determinant of H, det(H) = det(V ) [2] det(A) [2]

is smaller still. As we saw with the Hilbert matrix and
fitting monomials to data, transformation matrices with
very small determinants are a signature of sloppy models.
To show that the eigenvalues in our Vandermonde ensemble are evenly spread in logarithm, we will make use
of an apparent truth about matrices:

definite. LetConjecture 1 E Let ∈ R S [n][×] ∈ [n] Rbe diagonal with [n][×][n] be symmetric and positive Eii = ǫ [i][−][1] and
0 < ǫ ≪ 1. Then the mth largest eigenvalue of ESE is
O(ǫ [2(][m][−][1)] ) (less than some constant times ǫ [2(][m][−][1)] ).
We have two reasons to believe this conjecture is true.
(1) Treating the off-diagonal components of ESE as a
perturbation, the corrections to the mth eigenvalue are
of order ǫ [2(][m][−][1)] to all orders in perturbation theory, despite the fact that many of the perturbing elements are
large compared to the diagonal entries. (2) Extensive numerical tests show an even sharper result: the mth largest
eigenvalue, λm, is bounded above by the mth largest row
sum of EES for all ǫ, where the row sum for row k is

l [ǫ][2(][k][−][1)][|][S][kl][|][. This implies that][ λ][m][ ≤∥][S][∥][∞][ǫ][2(][m][−][1)][,]
and also (for ǫ = 1) implies the remarkable apparent
fact that the sorted eigenvalues of any symmetric positive
definite matrix are each bounded by their corresponding
sorted row sums. 

Motivated by numerical evidence that to leading order
in ǫ the eigenvectors of the Hessian are the right singular
vectors of the Vandermonde matrix, we shall transform
into that basis. We first bound the singular values of the
Vandermonde matrix. Conveniently, V V [⊤] has the form
necessary for Conjecture 1. The singular values of V
are the positive square root of the eigenvalues of V V [⊤] .
Factoring the appropriate power of ǫ from each row of
the Vandermonde matrix gives V = EX and V V [⊤] =
EXX [⊤] E where E is the same as in Conjecture 1 and
the elements of X are bounded by one. Equating XX [⊤]

with the matrix S in Conjecture 1, we conclude that the
eigenvalues of V V [⊤] scale as λm(V V [⊤] ) = (ǫ [2(][m][−][1)] ) and
O
thus σm(V ) = (ǫ [m][−][1] ).
O
We now transform the Hessian into this basis, and
again use Conjecture 1 to bound its eigenvalues. Starting with the decomposition H = V [⊤] A [⊤] AV, taking
the singular value decomposition of V = U ΣW [⊤], and
transforming the Hessian into the basis of the right
singular vectors of the V, we have W [⊤] HW = H˜ =
Σ [⊤] U [⊤] A [⊤] AU Σ. We know that Σii = O(ǫ [i][−][1] ). By construction the elements of A are well-behaved as ǫ → 0 and
since U is an orthogonal matrix its elements too cannot
diverge in this limit. This means that H [˜] ij = O(ǫ [i][+][j][−][2] ).
By Conjecture 1 we know that λi( H [˜] ) = (ǫ [2(][i][−][1)] ) and
O
since H [˜] is simply an orthogonal transformation of H,



∂rm ∂ [2] rm

+ rm
∂pj ∂pi∂pj




 Hij =

m




∂rm

∂pi




(1)



but for the correct model at the true parameters the cost
is zero, so rm = 0 ∀m and H = J [⊤] J with the Jacobian



Jmj = [∂r][m] =

∂pj



�K


k=1



∂rm

∂µk kǫj [k][−][1] = AmkVkj (2)



where Amk = ∂r∂µmk [k][,][ V][kj][ =][ ǫ] j [k][−][1], and K is the maxi
Hmum degree (possibly = J [⊤] J = V [⊤] A [⊤] AV ∞ . Here) to which we expand in V, the famous Vander- ǫ. Thus
monde matrix, is the heart of the sloppy model universality class. Reminiscent of random matrix theory ensembles, we are now interested in the Vandermonde ensemble of Hessians of the form V [⊤] A [⊤] AV . The Vandermonde matrix is well-known primarily because its determinant (for N = K) can be expressed analytically,


λi(H) = (ǫ [2(][i][−][1)] ). Rigorous universality is only exO
pected as the system size approaches infinity. Empirically we find, from studying a variety of models [3, 4, 7]
as well as subsystems of models (like PC12 in Figure 1
(a)) [18], that models with more than roughly eight parameters are often recognizably sloppy.
Do these results tell us anything about the statistics
of level spacings? Unless two parameters are strictly degenerate or the residuals are independent of a particular
moment of the parameter distribution, λi = liǫ [2(][i][−][1)] for
some non-zero coefficient li. The relative spacing between neighboring eigenvalues is si = log(λi/λi+1) =
log(li/li+1) 2 log ǫ. For a fixed model but an ensemble
     of random parameters, the distribution of coefficients li
has a finite width as ǫ → 0. Therefore the distribution of
si over the ensemble, normalized by 2 log ǫ such that the
average spacing is unity, goes to one with a width which
vanishes as ǫ → 0. This means that the whole system is
becoming not only more sloppy (larger spacing) but it is
becoming almost deterministically so (strong level repulsion). Figure 1 (c) is a clear depiction of this remarkably
strong level repulsion.
What is the link between the Vandermonde ensemble
at small ǫ and the behavior of real world sloppy models
(Figure 1 columns (a), (b)) and also the behavior at large
ǫ (column (d))? These systems share the roughly uniform
density of log-eigenvalues over many decades that is the
signature of sloppy models but do not exhibit strong level
repulsion. The real world models also do not share the
strict requirement that the residuals be perfectly symmetric functions of the parameters. We conjecture that
while not all of the parameters are interchangeable in real
world sloppy models, there are Vandermonde subsystems
lurking below the surface. Thus the fastest decay rates
in column (d) constitute one Vandermonde subsystem
and the slowest decay rates another. Indeed, the Poisson
statistics of level spacings when fitting exponential decays
from a wide range (e.g. 2ǫ = 50 as in (d)) can be reproduced by superimposing the spectra of several separate
experiments, each fitting decays from a narrower range
(e.g. 2ǫ = 3.5 as in (c)). Such a decomposition into Vandermonde subsystems is also illustrated by modifying the
net radiation model to include the initial amounts of the
elements as unknown parameters. Now the parameters
clearly separate into two classes – decay rates and initial
amounts. Each class alone fits the assumptions of the
Vandermonde ensemble, produces rigidly (strong level repulsion) sloppy spectra, and generates nearly equivalent
patterns of changes in the residuals. When mixed together however, the fact that parameters from one class
can not compensate for parameters of the other class destroys the correlations between levels and they do not
repel each other anymore. Similarly, a full many body
wave function in quantum Monte Carlo [19] decomposes
into the sloppy space of the Jastrow parameters in figure 1 (b) and a non-sloppy subspace of the Configuration



4


Interaction coefficients describing single-particle orbitals.


These results motivate algorithms for the decomposition of real world sloppy models into rigidly sloppy Vandermonde subspaces whose components are effectively redundant. Such a decomposition would be useful for three
separate reasons: a) explaining why a particular model
is sloppy overall, b) suggesting routes for model reduction and coarse graining by subsuming degrees of freedom
within Vandermonde systems, and c) prescribing changes
in parameters to alter specific aspects of model behavior.


Complex models from a wide array of scientific fields
are sloppy: they each have an exponentially large range of
sensitivities to changes in underlying parameter values.
This occurs because the parameters natural for experimental manipulation or human description are often a
severe distortion of the basis natural for describing system behavior. Far from being a deficiency, sloppiness is
in fact a saving grace of complex models—provided the
right combinations of parameters are known they provide nontrivial and well-constrained predictions despite
surprisingly unconstrained parameters overall. Understanding the origins and implications of sloppiness in its
various incarnations offers new, fundamental insights into
complex systems.


The authors thank R. Cerione, P. Flaherty, D. Schneider, and C. Umrigar for helpful discussions. We also
thank C. Umrigar for the variational quantum Monte
Carlo eigenvalues. JJW was supported by a DOE
Computational Science Graduate Fellowship. RNG was
supported by an NIH Molecular Biophysics Training
Grant, T32-GM-08267. CRM acknowledges support
from USDA-ARS project 1907-21000-017-05. This work
was supported by NSF grant DMR-0218475.


[1] K. Brown and J. Sethna, Phys Rev E 68, 021904 (2003).

[2] K. Brown, C. Hill, G. Calero, C. Myers, K. Lee,
J. Sethna, and R. Cerione, Phys Biol. 1, 184 (2004).

[3] R.N. Gutenkunst, J.J. Waterfall, F.P. Casey, K.S. Brown,
C.R. Myers and J.P. Sethna Submitted..

[4] S. Frederiksen, K. Jacobsen, K. Brown, and J. Sethna,
Phys. Rev. Letters 93, 165501 (2004).

[5] Radioactive Decay Tables, (2004),
[http://las.perkinelmer.com/content/TotallyRAD/](http://las.perkinelmer.com/content/TotallyRAD/)
pages/decaytables.html.

[6] D. Hilbert, Acta mathematica 18, 155 (1894).

[7] J. Mortensen, K. Kaasbjerg, S. Frederiksen, J. Norskov,
J. Sethna, and K. Jacobsen, Phys. Rev. Letters 95,
216401 (2005).

[8] K. Gadkar, J. Varner, and F. Doyle III, IEEE Systems
Biology 2, 17 (2005).

[9] W. H. Press, S. A. Teukolsky, W. T. Vetterling, and B. P.
Flannery, Numerical Recipes in C (Cambridge University
Press, New York, 1996), 2nd ed.

[10] F.P. Casey, J.J. Waterfall, R.N. Gutenkunst, C.R. Myers
and J.P. Sethna, Submitted.


[11] C. Lanczos, Applied Analysis (Prentice Hall, Inc., Englewood Cliffs, N. J., 1956).

[12] A. van den Bos and J. H. Swarte, IEEE Trans. Signal
Processing 41, 313 (1993).

[13] J. Wishart, Biometrika 20, 32 (1928).

[14] V. Marˇcenko and L. Pastur, Math USSR Sbornik 1, 457
(1967).

[15] M. L. Mehta, Random Matrices (Academic Press,
Boston, 1991).



5


[16] T. Guhr, A. M¨uller-Groeling and H. A. Weidenm¨uller,
Phys. Rep. 299, 189 (1998).

[17] C. Beenakker, Rev.Mod.Phys 69, 731 (1997).

[18] J.J. Waterfall, PhD Thesis, Cornell University, In preparation.

[19] P. Nightengale and C. Umrigar, eds., Quantum Monte
Carlo Methods in Physics and Chemistry (Kluwer Academic Publishers, Boston, 1999).
