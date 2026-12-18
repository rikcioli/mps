# =====================================================================
#  make_itargets.jl — infinite ground states (VUMPS, MPSKit) for the `h5` job of idriver.jl
#      julia make_itargets.jl                       # every target below that has no file yet
#      julia make_itargets.jl ising_g0.75           # only these (comma separated)
#      julia make_itargets.jl xxz_Jz2.5 -f          # overwrite
#  Writes <name>.h5 in STATES: A and B (left bond, site, right bond; odd and even sites) and
#  `maxrank`, the cut of the circuit state in the inversion.
#
#  Does not include rrules.jl on purpose: that file changes methods of MatrixAlgebraKit, which
#  TensorKit and MPSKit use too.
# =====================================================================

using MPSKit, HDF5, LinearAlgebra, Random, Printf
using MPSKit.TensorKit          # comes with MPSKit, no need to add it

const STATES = Sys.isapple() ? normpath(@__DIR__, "..", "mpsData", "data", "infinite", "states") * "/" :
                               "/home/PERSONALE/riccardo.cioli3/MyProject/Data/infinite/states/"

# ---------------------------------------------------------------- models
# Spin-1/2 operators (not Pauli matrices) and first state = up, as in the finite DMRG runs

spin(m) = TensorMap(ComplexF64.(m), ℂ^2, ℂ^2)
const Sx = spin([0 1; 1 0] / 2)
const Sy = spin([0 -im; im 0] / 2)
const Sz = spin([1 0; 0 -1] / 2)

"Hamiltonian on a cell of two sites from a bond term and the field terms on odd and even sites."
function cell_hamiltonian(bond, odd, even)
    chain = fill(ℂ^2, 2)
    return InfiniteMPOHamiltonian(chain, ((i, i + 1) => bond for i in 1:2)) +
           InfiniteMPOHamiltonian(chain, ((i,) => (odd, even)[i] for i in 1:2))
end

"H = −Σ SˣSˣ − g Σ Sᶻ − hL Σ Sˣ. Critical at g = 0.5 (hL = 0); below it two ground states, VUMPS picks one."
ising(g; hL = 0.0) = cell_hamiltonian(-(Sx ⊗ Sx), -g * Sz - hL * Sx, -g * Sz - hL * Sx)

"H = Σ [Jxy (SˣSˣ + SʸSʸ) + Jz SᶻSᶻ] − hs Σ (−1)^j Sᶻ_j, odd sites down for Jz, hs > 0."
xxz(Jz; Jxy = 1.0, hs = 0.05) = cell_hamiltonian(Jxy * (Sx ⊗ Sx + Sy ⊗ Sy) + Jz * (Sz ⊗ Sz), hs * Sz, -hs * Sz)

"Exact energy per site of `ising(g)` with hL = 0."
ising_energy(g; n = 20000) = -sum(sqrt(1 + 4g^2 - 4g * cos(π * (k - 0.5) / n)) for k in 1:n) / 4n

# ---------------------------------------------------------------- targets
# chi: bond dimension of the target; maxrank: that of the circuit state. Both as in the finite runs.

const TARGETS = [
    (name = "ising_g0.75",        H = ising(0.75),            chi = 10, maxrank = 20, exact = ising_energy(0.75)),
    (name = "ising_g0.75_hL0.81", H = ising(0.75; hL = 0.81), chi = 6,  maxrank = 10, exact = nothing),
    (name = "ising_g1.5",         H = ising(1.5),             chi = 6,  maxrank = 10, exact = ising_energy(1.5)),
    (name = "xxz_Jz2.5",          H = xxz(2.5),               chi = 24, maxrank = 36, exact = nothing),
    (name = "xxz_Jz5",            H = xxz(5.0),               chi = 13, maxrank = 24, exact = nothing),
]

# ---------------------------------------------------------------- ground states

function make_target(t; tol = 1e-11, maxiter = 2000)
    ψ0 = InfiniteMPS(fill(ℂ^2, 2), fill(ℂ^t.chi, 2))
    s  = @elapsed ((ψ, envs, info) = find_groundstate(ψ0, t.H, VUMPS(; tol, maxiter, verbosity = 0)))
    info.converged || @warn "$(t.name): VUMPS did not converge, gradient $(info.galerkin) after $(info.numiter) iterations"

    E  = real(expectation_value(ψ, t.H, envs)) / 2                          # per site
    sv = svdvals(convert(Array, ψ.C[1]))
    ev(O) = join([@sprintf("%+.5f", real(expectation_value(ψ, i => O))) for i in 1:2], " ")
    @printf("%s  chi %d  %d iterations, %.1f s, gradient %.0e\n", t.name, t.chi, info.numiter, s, info.galerkin)
    @printf("   energy per site %.12f%s\n", E, isnothing(t.exact) ? "" : @sprintf("  (minus exact: %.1e)", E - t.exact))
    @printf("   Sx (odd, even) %s   Sz %s\n   smallest Schmidt value %.1e\n", ev(Sx), ev(Sz), minimum(sv))

    f = STATES * t.name * ".h5"
    h5open(f * ".tmp", "w") do io
        io["A"] = convert(Array, ψ.AR[1])
        io["B"] = convert(Array, ψ.AR[2])
        io["maxrank"] = t.maxrank
    end
    mv(f * ".tmp", f; force = true)
end

function main()
    force = "-f" in ARGS
    names = filter(a -> !startswith(a, "-"), ARGS)
    names = isempty(names) ? [t.name for t in TARGETS] : String.(split(names[1], ','))
    for n in names
        any(t -> t.name == n, TARGETS) || error("unknown target \"$n\", choose from $(join([t.name for t in TARGETS], ", "))")
    end
    mkpath(STATES)
    for t in TARGETS
        t.name in names || continue
        !force && isfile(STATES * t.name * ".h5") && (println(t.name, " exists, kept"); continue)
        Random.seed!(1)
        make_target(t)
    end
end

abspath(PROGRAM_FILE) == @__FILE__() && main()
