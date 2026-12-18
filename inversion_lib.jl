include("rrules.jl")
include("optFunctions.jl")
using ITensors, ITensorMPS
using OptimKit
using Zygote
using LinearAlgebra
using JLD2
using HDF5
using Distributed
using Printf
using Random: Random
#using LaTeXStrings
#using Plots

const IOLOCK = ReentrantLock()
save_locked(path, obj)  = lock(IOLOCK) do; save_object(path, obj); end
load_locked(path)       = lock(IOLOCK) do; upgrade(load_object(path)); end

#using Logging
#Logging.disable_logging(Logging.Warn)

Base.@kwdef mutable struct InversionInstructions
    maxrank::Union{Nothing, Int} = nothing
    maxerror::Union{Nothing, Float64} = nothing
    atol::Float64 = 1e-10
    maxiter::Int = 1000000
    gradtol::Float64 = 1e-8
    # value-based stop: relative decrease of the cost -ln F over the last n_conv-iteration window (≈ the error when it is ≪ 1)
    # (err_reltol = 0 switches the value criterion off entirely, absolute floor included)
    err_reltol::Float64 = 1e-3
    n_checkpoint::Int = 1000
    # every n_snapshot iterations (counted over the whole history of the depth, resumes
    # included) keep the circuit as N<N>_T<tau>_snap_it<iter>.jld2; 0 = no snapshots
    n_snapshot::Int = 0
    skip_outer::Bool = false
    m::Int = 5                                      
    Σε_max::Float64 = 1e-2
    c_ref::Float64 = Inf                             
    ρ0::Float64 = 1.0
    ρ::Float64 = 1.0
    λ0::Float64 = 1.0
    λ::Float64 = 1.0                                
    outer_iters::Int = 25
    inner_maxiter::Int = 10000
    inner_gradtol::Float64 = 1e-5
    ρ_growth::Float64 = 2.0
    # per-gate ranks (arrU order): gate i is cut at max(maxrank, gate_maxranks[i]); gates past
    # the end of the list (e.g. the layer added at the next depth) at maxrank. Filled by the
    # degeneracy check and carried to the next depth with the instructions.
    gate_maxranks::Vector{Int} = Int[]
    # every degen_check iterations (0 = never) look at the cut of every gate cut at its rank,
    # with g the relative gap between the last kept and the first discarded value and w the
    # weight of the latter (relative). The cut is degenerate if g < degen_gap and w/g > degen_score:
    # it splits a near-degenerate pair carrying enough weight for the cost to jump there. That
    # gate's rank is raised to the first cut above that is not degenerate even at degen_score/100
    # (at most rankcap), and the optimisation restarts from that point (see RankRaise).
    degen_check::Int = 500
    degen_gap::Float64 = 1e-2
    degen_score::Float64 = 1e-6
    rankcap::Int = 100
    # the gates the circuit is made of (see GateInfo): a folder is only run with its own gates.
    # Files written before this field existed read as :legacy, and the gates are then told by the circuit saved.
    gates::Symbol = :unitary
    # gates that need it (gaussian): every n_rewrap iterations, if some parameters drifted to where they are
    # badly conditioned, rewrap them and start L-BFGS again (0 = never)
    n_rewrap::Int = 1000
end

# copy for a mutable struct (field-by-field)
# (arrays copied too, so a copy's gate_maxranks can be changed on its own)
Base.copy(x::InversionInstructions) = InversionInstructions(
    ((v = getfield(x, f); v isa AbstractArray ? copy(v) : v) for f in fieldnames(InversionInstructions))...)

# Instruction files whose fields differ from the current struct (written before a
# field existed, or with fields since removed) come back from JLD2 as a
# ReconstructedMutable: rebuild a real InversionInstructions from them, dropping
# unknown fields and giving missing ones their default.
upgrade(x) = x
function upgrade(x::JLD2.ReconstructedMutable{:InversionInstructions})
    kw = Dict{Symbol,Any}(k => getproperty(x, k) for k in propertynames(x)
                          if hasfield(InversionInstructions, k))
    haskey(kw, :gates) || (kw[:gates] = :legacy)          # see saved_gates
    return InversionInstructions(; kw...)
end


function entropy!(psi::MPS, b::Integer)  
    orthogonalize!(psi, b)
    indsb = uniqueinds(psi[b], psi[b+1])
    U, S, V = svd(psi[b], indsb)
    SvN = 0.0
    for n in 1:dim(S, 1)
      p = S[n,n]^2
      SvN -= p * log2(p)
    end
    return SvN
end

function spectrum(psi::MPS, b::Integer)
    orthogonalize!(psi, b)
    indsb = uniqueinds(psi[b], psi[b+1])
    U, S, V = svd(psi[b], indsb)

    spec = diag(Matrix{Float64}(S, inds(S)))
    return spec
end

function H_spin(sites, Jx::Real, Jy::Real, Jz::Real, hx::Real, hy::Real, hz::Real)
    os = OpSum()
    N = length(sites)
    for j=1:N-1
        os += Jx,"Sx",j,"Sx",j+1
        os += Jy,"Sy",j,"Sy",j+1
        os += Jz,"Sz",j,"Sz",j+1
        os += hx,"Sx",j
        os += hy,"Sy",j
        os += hz,"Sz",j
    end
    os += hx,"Sx",N
    os += hy,"Sy",N
    os += hz,"Sz",N

    H = MPO(os, sites)
    return H
end

function H_XY(sites, g::Real, hx::Real)
    return H_spin(sites, -(1+g), -(1-g), 0., hx, 0., 0.) 
end

function H_heisenberg(sites, Jx::Real, Jy::Real, Jz::Real, hx::Real, hz::Real)
    return H_spin(sites, Jx, Jy, Jz, hx, 0., hz)
end

function initialize_gs(H::MPO, sites; nsweeps = 5, maxdim = [10,20,100,100,200], cutoff = 1e-15, linkdims=2, kwargs...)
    psi0 = random_mps(ComplexF64, sites; linkdims=linkdims)
    energy, psi = dmrg(H,psi0;nsweeps,maxdim,cutoff,kwargs...)
    return energy, psi
end

function XY(N::Int)
    sites = siteinds("S=1/2", N)
    Hamiltonian = H_XY(sites, 0.0, 0.5)
    energy, psi0 = initialize_gs(Hamiltonian, sites; nsweeps = 10, cutoff = 1e-12, maxdim = [10,50,100,100,100,100,100,100,100,100])
    return energy, psi0
end

function ising(N::Int)
    sites = siteinds("S=1/2", N; conserve_szparity=true)
    H = H_spin(sites, -1., 0., 0., 0., 0., -0.75)
    psi0 = MPS(sites,"Up")

    E0, psi = dmrg(H, psi0; nsweeps=20, maxdim=[20,60,100,200,200],
               cutoff=1e-12, noise=[1e-6,1e-8,1e-10,0.0])
    return E0, psi
end

function H_xxz(sites; Jxy=1.0, Jz=2.5, hs=0.0, hz=0.0)
    N = length(sites)
    os = OpSum()
    for j in 1:N-1
        os += Jxy/2, "S+", j, "S-", j+1
        os += Jxy/2, "S-", j, "S+", j+1     # same coefficient => Hermitian
        os += Jz,    "Sz", j, "Sz", j+1
    end
    for j in 1:N
        os += -hs*(-1)^j, "Sz", j           # STAGGERED — this is what was missing
        os += hz,         "Sz", j
    end
    return MPO(os, sites)
end


"Ground state of the XXZ chain of N sites (Jz = 2.5, staggered field 0.05), by DMRG from the Néel state `neel` (odd, even sites)."
function XXZ(N::Int; neel = ("Up", "Dn"))
    sites = siteinds("S=1/2", N; conserve_qns=true)
    H = H_xxz(sites; Jxy=1.0, Jz=2.5, hs=0.05)
    psi0 = MPS(sites, [isodd(n) ? neel[1] : neel[2] for n=1:N])

    E0, psi = dmrg(H, psi0; nsweeps=20, maxdim=[20,60,100,200,200],
               cutoff=1e-12, noise=[1e-6,1e-8,1e-10,0.0])
    return E0, psi
end

g_from_xi(ξ::Real) = tanh(1 / (2ξ))
xi_from_g(g::Real) = 1 / abs(log((1 - g) / (1 + g)))

function correlated_mps(sites::Vector{<:Index}, g::Number;
                        L = Matrix(1.0I, 2, 2), R = Matrix(1.0I, 2, 2),
                        normalize::Bool = true)
    N = length(sites)
    N >= 2 || error("Need N ≥ 2")
    all(dim.(sites) .== 2) || error("All site indices must have dimension 2")
    D = 2
    T = promote_type(typeof(g), eltype(L), eltype(R), Float64)

    A = zeros(T, D, 2, D)                # A[a, i, b] = (A^{i-1})_{ab}
    A[:, 1, :] = [0 0; 1 1]              # A^0
    A[:, 2, :] = [1 g; 0 0]              # A^1

    links = [Index(D, "Link,l=$j") for j in 1:(N - 1)]
    psi = MPS(N)
    psi[1] = ITensor(T.(L), sites[1], links[1])
    for j in 2:(N - 1)
        psi[j] = ITensor(A, links[j - 1], sites[j], links[j])
    end
    psi[N] = ITensor(T.(R), links[N - 1], sites[N])

    normalize && normalize!(psi)
    return psi
end

correlated_mps_xi(sites, ξ::Real; kwargs...) = correlated_mps(sites, g_from_xi(ξ); kwargs...)


"""
Thrown by `invert_maxrank` when the gradient norm stops changing without the run
having converged. In practice this is the optimizer pinned on a truncation cut
whose last kept and first discarded singular values have become degenerate
(see diagnose_cut.jl): the cost jumps there and the SVD-adjoint gradient is
meaningless. `continue_inversion(...; adapt)` catches it and raises `maxrank`.
"""
struct GradientFreeze <: Exception
    N::Int
    tau::Int
    niter::Int
    gradnorm::Float64
    spread::Float64
    n_stall::Int
    maxrank::Int
end

Base.showerror(io::IO, e::GradientFreeze) = print(io,
    "GradientFreeze: gradient norm frozen (spread=$(e.spread)) over the last $(e.n_stall) iterations ",
    "at N=$(e.N), tau=$(e.tau), iter=$(e.niter), gnorm=$(e.gradnorm), maxrank=$(e.maxrank), but NOT converged. ",
    "Likely an exact spectral degeneracy at the truncation cut made the SVD-adjoint gradient singular.")


"""
Thrown by `invert_maxrank` when the degeneracy check raised the rank of some gates: the
point is already saved as a checkpoint with the new ranks (both instruction files updated),
so the caller only has to resume, which also restarts L-BFGS.
"""
struct RankRaise <: Exception
    N::Int
    tau::Int
    niter::Int
    gates::Vector{Int}
    old::Vector{Int}
    new::Vector{Int}
    err::Float64
    gradnorm::Float64
end

Base.showerror(io::IO, e::RankRaise) = print(io,
    "RankRaise: N=$(e.N) tau=$(e.tau) iter=$(e.niter): ranks raised at gates ",
    join(["$g:$o->$n" for (g, o, n) in zip(e.gates, e.old, e.new)], " "))

"The rank each of the `nU` gates is cut at (see `gate_maxranks` in InversionInstructions)."
gate_ranks(instr, nU) = [max(instr.maxrank, get(instr.gate_maxranks, i, instr.maxrank)) for i in 1:nU]

"""
    cut_gap_weight(sf, p) -> (g, w)

At a cut after `p` of the singular values `sf`: the relative gap g between the last kept
and the first discarded value, and the weight w of the latter relative to the total.
Nothing discarded: (Inf, 0).
"""
function cut_gap_weight(sf, p)
    (p < length(sf) && sf[p] > 0 && sf[p+1] > 0) || return (Inf, 0.0)
    return ((sf[p] - sf[p+1]) / sf[p], sf[p+1]^2 / sum(abs2, sf))
end

"""
True if the cut after `p` splits a near-degenerate pair (g < `gap`) carrying enough weight
(w/g > `score`) for the truncated cost to jump there: the jump is ~w and the gradient error ~w/g.
"""
function degenerate_cut(sf, p, score, gap)
    g, w = cut_gap_weight(sf, p)
    return g < gap && w / g > score
end

"The first rank above `p` (at most `rankcap`) whose cut is not degenerate even at `score`/100; `p` if none."
function raised_rank(sf, p, score, gap, rankcap)
    for q in p+1:min(rankcap, length(sf))
        degenerate_cut(sf, q, score / 100, gap) || return q
    end
    return p
end

"""
Check the cut of every gate cut at its rank in `ranks`; return `gate => new rank` for those
whose cut is degenerate (see `degenerate_cut`, `raised_rank`). Only gates cut at their rank
are looked at: a cut set by atol carries no weight to speak of, and a rank change would not
move it. Gates with no clean cut up to `rankcap` are left alone, with a warning the first
time (gates in `warned` are not warned again).
"""
function find_rank_raises(arrU, zeromps, trunc, ranks; score, gap, rankcap, warned = Set{Int}())
    raises = Dict{Int,Int}()
    cb = (i, sf, p) -> begin
        if p == ranks[i] && ranks[i] < rankcap && degenerate_cut(sf, p, score, gap)
            q = raised_rank(sf, p, score, gap, rankcap)
            if q > p
                raises[i] = q
            elseif !(i in warned)          # once per gate (per call of the caller that owns `warned`)
                push!(warned, i)
                @warn "gate $i: degenerate cut at rank $p, no clean cut up to rankcap = $rankcap"
            end
        end
    end
    apply_brickwork(arrU, zeromps; trunc, maxranks = ranks, cut_callback = cb)
    return raises
end

"Log the rank raise `e` and report it."
function log_rank_raise(pathname, e::RankRaise, instr; logfile = nothing)
    note = "gate ranks " * join(["$g:$o->$n" for (g, o, n) in zip(e.gates, e.old, e.new)], " ")
    log_depth_event(pathname, e.N; tau = e.tau, event = "rank_raise", maxrank = instr.maxrank,
                    atol = instr.atol, niter = e.niter, err = e.err, gradnorm = e.gradnorm, logfile, note)
    @info "N=$(e.N) tau=$(e.tau) iter $(e.niter): $note; restarting L-BFGS"
end


const DEPTHLOG_HEADER = "timestamp,N,tau,event,maxrank,atol,niter,err,gradnorm,time_s,note"

"""
Append one row to `<pathname>N<N>_depths.csv` (or to `logfile`): a record of the
parameters each depth actually ran with, and of every freeze and the maxrank
change it caused. One file per N, so workers sharing a directory never write the
same file; parallel runs (one worker per depth) use one file per depth instead.
"""
function log_depth_event(pathname, N; tau, event, maxrank, atol, niter = "", err = "",
                         gradnorm = "", time = "", note = "", logfile = nothing)
    path = something(logfile, pathname * "N$(N)_depths.csv")
    fmt(x) = x isa AbstractFloat ? string(round(x; sigdigits = 6)) : string(x)
    row = join(fmt.([Libc.strftime("%Y-%m-%d %H:%M:%S", Base.time()), N, tau, event,
                     something(maxrank, ""), atol, niter, err, gradnorm, time, note]), ",")
    fresh = !isfile(path) || filesize(path) == 0
    open(path, "a") do io
        fresh && println(io, DEPTHLOG_HEADER)
        println(io, row)
    end
end


### THE GATES

"""
The depth-1 warm start: the layer preparing the best product-state approximation
of `psi`, with a little noise (0.01) to help escape the saddle point there.
"""
function warm_start_layer(psi::MPS)
    N = length(psi)
    orthogonalize!(psi, 1)
    psi_cut = move_center(psi, N; trunc=(maxrank=1,), normalize=true)
    # Extract the U_start from the truncated mps
    U_start = to_layer(psi_cut)

    # We add some random noise to help escaping the saddle point
    Vs = skew([randn(ComplexF64, 4, 4) for _ in eachindex(U_start)])
    newU = [retract(Matrix{ComplexF64}(I, (4,4)), V, 0.01)[1] for V in Vs]
    return newU .* U_start
end

"""
    GateInfo

The kind of 2-qubit gates a circuit is made of: how they are parametrised, optimised and started. The circuit is
a vector `x` with one entry per gate (its parameters: a matrix, angles, ...), in the order of `apply_brickwork`.

- `name`         stored in the instructions (field `gates`): a folder is only run with the gates it was started with
- `key`          the field of the saved files holding `x` (they also hold the matrices as `arrU`)
- `toMatrices`   x -> the gate matrices, for `apply_brickwork` (differentiable). It must be a named function: an
                 anonymous one, sent to a worker process, is rebuilt there in a form Zygote corrupts (BoundsError)
- `project`      (x, gradient from Zygote) -> its projection on the tangent space at x, the gradient L-BFGS uses
- `retract`, `inner`, `transport!`, `isometrictransport`   the geometry of the parameters, for OptimKit
- `rewrap`       x -> the same circuit with better conditioned parameters, `identity` if there is nothing to do.
                 Every `n_rewrap` iterations (instructions), if it changes x, L-BFGS starts again from the rewrapped x
- `identity_gate` the parameters of the identity gate, the point the near-identity gates are drawn around
- `random_gate`  rng -> the parameters of a random gate
- `parallel_noise` the size of the gates (around the identity) the parallel starts are padded with: 0 = exact identities
- `warm_start`   the depth-1 layer: `warm_start(ψ::MPS)` and `warm_start(ψ::iMPS, states)`

Random moves of a gate (`perturb_gate`, `near_identity`) are `retract` along a random direction, a Gaussian
matrix projected on the tangent space (`random_tangent`).

`UnitaryGates` (here) and `GaussianGates` (GFidelity/gaussian_lib.jl).
"""
Base.@kwdef struct GateInfo
    name::Symbol
    key::Symbol
    toMatrices::Function
    project::Function
    retract::Function
    inner::Function
    transport!::Function
    isometrictransport::Bool
    rewrap::Function
    identity_gate::Any
    random_gate::Function
    parallel_noise::Float64
    warm_start::Function
end

Base.show(io::IO, G::GateInfo) = print(io, "GateInfo(:", G.name, ")")

"A random direction at the gate `x`: a Gaussian matrix of its shape, projected on the tangent space."
random_tangent(G::GateInfo, x, rng = Random.default_rng()) = G.project([x], [randn(rng, eltype(x), size(x))])[1]

"The gate `x` moved by ~`σ` in a random direction."
perturb_gate(G::GateInfo, x, σ, rng = Random.default_rng()) =
    G.retract([x], [random_tangent(G, x, rng)], Float64(σ))[1][1]

"A gate ~`σ` from the identity."
near_identity(G::GateInfo, σ = 0.01, rng = Random.default_rng()) = perturb_gate(G, G.identity_gate, σ, rng)

"The gate the parallel starts are padded with: the identity, moved by `parallel_noise` if that is not 0."
pad_gate(G::GateInfo) = G.parallel_noise == 0 ? copy(G.identity_gate) : near_identity(G, G.parallel_noise)

"Does `G.rewrap` change some gate of `x` (by more than 1e-6 relative)?"
rewrap_changes(G::GateInfo, x) = any(norm(b - a) > 1e-6 * (1 + norm(a)) for (a, b) in zip(x, G.rewrap(x)))

"Haar-random unitary, as `random_unitary` but with the random numbers of `rng`."
function random_unitary(rng::Random.AbstractRNG, N::Int)
    x = (randn(rng, N, N) + randn(rng, N, N) * im) / sqrt(2)
    f = qr(x)
    diagR = sign.(real(diag(f.R)))
    diagR[diagR .== 0] .= 1
    return f.Q * diagm(diagR)
end

"General 2-qubit unitaries, optimised on the unitary manifold (optFunctions.jl)."
const UnitaryGates = GateInfo(
    name = :unitary, key = :arrU,
    toMatrices = identity,
    project = project,
    retract = retract, inner = inner, transport! = transport!, isometrictransport = true,
    rewrap = identity,
    identity_gate = Matrix{ComplexF64}(I, 4, 4),
    random_gate = rng -> Matrix{ComplexF64}(random_unitary(rng, 4)),
    parallel_noise = 0.0,                                 # exact identities: see prepare_parallel
    warm_start = warm_start_layer)

"The gates by name (`gates` in the instructions, in the tasks of the parallel runs)."
const GATES = Dict{Symbol,GateInfo}()
register_gates!(G::GateInfo) = (GATES[G.name] = G)
register_gates!(UnitaryGates)

gateinfo(name::Symbol) = haskey(GATES, name) ? GATES[name] :
    error("no gates called :$name are loaded (:gaussian gates come with GFidelity/gaussian_lib.jl)")
"The gates of a task of the parallel runs: its field `gates`, :unitary if it has none."
task_gates(t) = gateinfo(get(t, :gates, :unitary))

"The fields of a saved file that hold the circuit `x` of gates `G`."
circuit_fields(G::GateInfo, x) = G.key === :arrU ? (arrU = x,) : NamedTuple{(G.key, :arrU)}((x, G.toMatrices(x)))

"The fields of a saved result that hold its circuit (whatever its gates)."
circuit_part(r) = r[Tuple(k for k in (:thetas, :arrU) if haskey(r, k))]

"""
The gates of a saved depth, from its instructions; for files written before the instructions recorded them
(`gates = :legacy`), from the parameters in the result (`thetas` only in the gaussian ones).
"""
saved_gates(instr, result) = instr.gates !== :legacy ? instr.gates : haskey(result, :thetas) ? :gaussian : :unitary

function check_gates(G::GateInfo, instr, result, what)
    g = saved_gates(instr, result)
    g === G.name || error("$what holds a circuit of :$g gates, it cannot be run with :$(G.name) gates " *
                          "(pass $(g === :gaussian ? "GaussianGates" : "UnitaryGates"))")
    return g
end

"A depth that was never run, starting from the circuit `x`."
fresh_depth(G::GateInfo, N, tau, x) = merge((N = N, tau = tau), circuit_fields(G, x),
    (gradnorm = Inf, numfg = 0, normgradhistory = Matrix{Float64}(undef, 0, 2), time = 0.0, converged = false, finished = false))


### THE TARGET STATE
#
# What invert_maxrank needs to know about the target, here for a finite MPS; the methods for an
# infinite one are in iinversion_lib.jl.

"N in the file names: the number of sites (0 for an infinite MPS)."
file_N(ψ::MPS) = length(ψ)
default_maxrank(ψ::MPS) = maxlinkdim(ψ)
ngates(ψ::MPS, tau::Int) = n_unitaries(length(ψ), tau)
"Gates of layer `t`."
layer_gates(ψ::MPS, t::Int) = n_unitaries_layer(length(ψ), t)
run_label(ψ::MPS, tau) = "N=$(length(ψ)) tau=$tau"

"The state the circuit acts on: |0...0> for a finite chain."
function start_state(ψ::MPS, pathname)
    z = MPS(siteinds(ψ), ["0" for _ in 1:length(ψ)])
    orthogonalize!(z, 1)
    return z
end

"The cost -log|<ψ|U ϕ0>| + the norm lost in the truncations, for the gates `arrU`."
function circuit_cost(ψ::MPS, ϕ0, arrU; trunc, maxranks)
    ϕ, Snorms = apply_brickwork(arrU, ϕ0; trunc, maxranks)
    return -log(abs(sproduct(ψ, ϕ))) - sum(log.(Snorms))
end

"(overlap term, norm lost in the truncations): their sum is the cost."
function overlap_costs(ψ::MPS, ϕ0, arrU; trunc, maxranks)
    ϕ, Snorms = apply_brickwork(arrU, ϕ0; trunc, maxranks)
    return (-log(abs(sproduct(ψ, ϕ))), -sum(log.(Snorms)))
end


### INVERSION

"""
    invert_maxrank(G::GateInfo, ψ, tau, pathname; resuming = false, err_reltol = nothing, sequential = true)
    invert_maxrank(ψ, tau, pathname; ...)                   # UnitaryGates

Optimise the depth-`tau` circuit of gates `G` saved in `pathname`, for the target `ψ` (an MPS, or an infinite
MPS with iinversion_lib.jl). Stops on `maxiter`, `gradtol` or the windowed value criterion (`err_reltol`, from the
instructions unless given here). With `sequential = true` (depth-by-depth runs) it writes the instructions of depth
`tau + 1` when done; parallel runs pass `sequential = false`, as every depth has its own.

On the way: a checkpoint every `n_checkpoint` iterations, a snapshot every `n_snapshot`, the ranks of the gates
whose cut splits a near-degenerate pair raised every `degen_check` (`RankRaise`), a `GradientFreeze` if the
gradient stops changing, and for gates that need it (gaussian) the parameters rewrapped every `n_rewrap`.
"""
function invert_maxrank(G::GateInfo, ψ, tau::Int, pathname::String; resuming = false, err_reltol = nothing,
                        sequential = true)
    N = file_N(ψ)
    base = pathname * "N$(N)_T$(tau)"
    plainpath, ckptpath = base * "_instructions.jld2", base * "_checkpoint_instructions.jld2"
    instr = load_locked(resuming ? ckptpath : plainpath)
    err_reltol = something(err_reltol, instr.err_reltol)
    isnothing(instr.maxrank) && (instr.maxrank = default_maxrank(ψ))
    maxrank = instr.maxrank
    trunc = (maxrank = maxrank, atol = instr.atol)
    ϕ0 = start_state(ψ, pathname)
    nU = ngates(ψ, tau)
    ranks = gate_ranks(instr, nU)            # the rank each gate is cut at (raised by the degeneracy check)
    label = run_label(ψ, tau)

    savefile = load_locked(base * ".jld2")
    instr.gates = check_gates(G, instr, savefile, base * ".jld2")
    x0 = get(savefile, G.key, nothing)
    isnothing(x0) && (x0 = [G.random_gate(Random.default_rng()) for _ in 1:nU])
    length(x0) == nU || error("$(base).jld2 holds $(length(x0)) gates, a depth-$tau circuit has $nU")
    prior_hist::Matrix{Float64} = savefile.normgradhistory
    prior_time::Float64 = get(savefile, :time, 0.0)
    n_prior = size(prior_hist, 1)            # iterations done before this call (snapshot numbering)

    cost_function = x -> circuit_cost(ψ, ϕ0, G.toMatrices(x); trunc, maxranks = ranks)
    fg = x -> begin
        func, grad = withgradient(cost_function, x)
        return func, G.project(x, grad[1])
    end
    overlaps(x) = overlap_costs(ψ, ϕ0, G.toMatrices(x); trunc, maxranks = ranks)
    gnorm(x, g) = sqrt(G.inner(x, g, g))

    hist = Float64[]                         # cost and |g| of every iteration of this call
    niter() = length(hist) ÷ 2
    t_start = Base.time()
    elapsed() = prior_time + (Base.time() - t_start)

    # save x as the checkpoint the next resume starts from, with instructions `ck_instr`
    function write_checkpoint(x, f, g, n, ck_instr)
        overlap_cost = overlaps(x)
        err = -expm1(-sum(overlap_cost))
        ckpt = merge((N = N, tau = tau), circuit_fields(G, x),
                     (gradmin = g, gradnorm = gnorm(x, g), normgradhistory = vcat(prior_hist, permutedims(reshape(copy(hist), 2, :))),
                      cost = f, overlap_cost = overlap_cost, err = err, time = elapsed(), converged = false, finished = false))
        save_locked(base * ".jld2", ckpt)
        ck = copy(ck_instr)
        ck.maxiter = max(ck_instr.maxiter - n, 1)
        save_locked(ckptpath, ck)
        return err
    end

    # --- rank raises: the gates whose cut splits a near-degenerate pair (see find_rank_raises) ---
    degen_warned = Set{Int}()
    function check_ranks(x)
        instr.degen_check > 0 || return nothing
        raises = find_rank_raises(G.toMatrices(x), ϕ0, trunc, ranks; score = instr.degen_score,
                                  gap = instr.degen_gap, rankcap = instr.rankcap, warned = degen_warned)
        isempty(raises) && return nothing
        new_ranks = copy(ranks)
        for (i, q) in raises; new_ranks[i] = q; end
        # the plain instructions too, the next depth and a restart read those
        plain = copy(load_locked(plainpath)); plain.gate_maxranks = new_ranks
        save_locked(plainpath, plain)
        return sort!(collect(keys(raises))), new_ranks
    end

    # save this point with the new ranks and leave: the caller (continue_inversion, run_depth) resumes from it
    function raise_and_restart(x, f, g, n, (gates, new_ranks))
        new_instr = copy(instr); new_instr.gate_maxranks = new_ranks
        err = write_checkpoint(x, f, g, n, new_instr)
        throw(RankRaise(N, tau, n, gates, ranks[gates], new_ranks[gates], err, gnorm(x, g)))
    end

    # at the start of a depth (not on a resume) the circuit inherited from the previous one may already cut
    # through near-degenerate pairs, where the cost has kinks that can stop L-BFGS before the periodic check
    # (every degen_check iterations) ever runs: raise those ranks now
    if !resuming
        raises0 = check_ranks(x0)
        if !isnothing(raises0)
            gates0, new_ranks0 = raises0
            note = "start of depth: gate ranks " * join(["$i:$(ranks[i])->$(new_ranks0[i])" for i in gates0], " ")
            ranks .= new_ranks0                       # in place: the cost closures see the new ranks
            instr.gate_maxranks = copy(new_ranks0)
            log_depth_event(pathname, N; tau, event = "rank_raise", maxrank, atol = instr.atol, niter = 0, err = NaN, gradnorm = NaN, note)
            @info "$label: $note"
        end
    end

    # === value-based (windowed) convergence: relative decrease of the cost over n_conv iterations ===
    # Tested on the cost f = -ln F (+ norm loss), not on the infidelity err = -expm1(-f): for err ≪ 1 the two
    # are the same, but when err ≈ 1 (e.g. random MPS at shallow depth) a real decrease of f changes err by
    # almost nothing relative to err, and a test on err would stop every depth at its first check.
    n_conv         = 1000
    err_floor_atol = 1e-13                   # also stop if the absolute change is below the arithmetic floor
    n_stall, stall_atol = 100, 1e-14
    converged_by_value, last_val, rewrap_now = Ref(false), Ref(NaN), Ref(false)

    function checkpoint_finalize!(x, f, g, _)
        gn = gnorm(x, g)
        push!(hist, f, gn)
        n = niter()                          # OptimKit's counter starts again after a rewrap, this one does not

        # before the stall block, so that a value-converged run is not flagged as stuck
        if err_reltol > 0 && n % n_conv == 0
            Δ = last_val[] - f               # > 0 if the cost decreased; NaN the first time: no test is true
            (abs(Δ) < err_floor_atol || (Δ ≥ 0 && Δ / abs(f) < err_reltol)) && (converged_by_value[] = true)
            last_val[] = f
        end

        if n % n_stall == 0 && n >= n_stall
            recent = @view hist[end-2n_stall+2:2:end]
            spread = maximum(recent) - minimum(recent)
            if spread <= stall_atol && !(gn <= instr.gradtol || converged_by_value[])
                save_locked(base * "_gradbreak.jld2", merge((N = N, tau = tau, niter = n, gradnorm = gn), NamedTuple{(G.key,)}((x,)),
                                                            (cost = f, spread = spread, n_stall = n_stall, stall_atol = stall_atol)))
                throw(GradientFreeze(N, tau, n, gn, spread, n_stall, maxrank))
            end
        end

        # snapshot: the circuit at this iteration, in its own file (f is its cost)
        itg = n_prior + n
        if instr.n_snapshot > 0 && itg % instr.n_snapshot == 0
            save_locked(base * "_snap_it$(itg).jld2", merge((N = N, tau = tau, iter = itg), circuit_fields(G, x),
                                                           (cost = f, err = -expm1(-f), gradnorm = gn, time = elapsed())))
        end

        if n % instr.n_checkpoint == 0
            err = write_checkpoint(x, f, g, n, instr)
            @info "checkpoint: $label iter=$n gradnorm=$gn err=$err"
        end

        # degeneracy check: raise the rank of the gates whose cut splits a near-degenerate pair,
        # save this point with the new ranks and restart from it
        if instr.degen_check > 0 && n > 0 && n % instr.degen_check == 0
            raises = check_ranks(x)
            isnothing(raises) || raise_and_restart(x, f, g, n, raises)
        end

        G.rewrap !== identity && instr.n_rewrap > 0 && n % instr.n_rewrap == 0 && (rewrap_now[] = rewrap_changes(G, x))
        return x, f, g
    end

    hasconverged = (x, f, g, normg) -> (converged_by_value[] || rewrap_now[] || normg < instr.gradtol)

    @show tau

    x, f, g = x0, NaN, nothing
    numfg = 0
    opt_hist = Matrix{Float64}(undef, 0, 2)  # OptimKit's history: the first row is the starting point
    t_opt = @elapsed while true
        rewrap_now[] = false
        algorithm = LBFGS(instr.m; maxiter = max(instr.maxiter - niter(), 1), gradtol = instr.gradtol, verbosity = 2)
        x, f, g, nfg, h = optimize(fg, x, algorithm;
                                   retract = G.retract, transport! = G.transport!,
                                   isometrictransport = G.isometrictransport, inner = G.inner,
                                   finalize! = checkpoint_finalize!, hasconverged = hasconverged)
        numfg += nfg
        opt_hist = isempty(opt_hist) ? h : vcat(opt_hist, h[2:end, :])
        # go on only if it was stopped for the rewrap
        (rewrap_now[] && !converged_by_value[] && gnorm(x, g) > instr.gradtol && niter() < instr.maxiter) || break
        x = G.rewrap(x)
    end

    final_gnorm = isempty(opt_hist) ? gnorm(x, g) : opt_hist[end, 2]
    converged = converged_by_value[] || (final_gnorm <= instr.gradtol)   # value criterion counts

    # L-BFGS stopped without converging (typically "linesearch made no progress" at a kink of the truncated
    # cost, where a kept and a discarded singular value nearly cross): look for such cuts now instead of
    # finishing the depth, exactly as the periodic check does. Each raise increases ranks (up to rankcap),
    # so this cannot loop forever.
    if !converged
        raises_end = check_ranks(x)
        if !isnothing(raises_end)
            @info "$label: L-BFGS stopped unconverged (|g| = $final_gnorm); degenerate cuts found, raising ranks"
            raise_and_restart(x, f, g, niter(), raises_end)
        end
    end
    x = G.rewrap(x)                          # the next depth starts from well conditioned parameters

    overlap_cost = overlaps(x)
    err = -expm1(-sum(overlap_cost))
    finished = true
    @show err, converged, finished

    save_locked(base * ".jld2", merge((N = N, tau = tau), circuit_fields(G, x),
        (gradmin = g, gradnorm = final_gnorm, numfg = numfg, normgradhistory = vcat(prior_hist, opt_hist),
         cost = f, overlap_cost = overlap_cost, err = err, converged = converged, finished = finished, time = prior_time + t_opt)))

    if sequential
        new_instr = copy(instr)
        resuming && isfile(plainpath) && (new_instr.maxiter = load_locked(plainpath).maxiter)
        save_locked(pathname * "N$(N)_T$(tau+1)_instructions.jld2", new_instr)
    end
    return
end

invert_maxrank(ψ, tau::Int, pathname::String; kwargs...) = invert_maxrank(UnitaryGates, ψ, tau, pathname; kwargs...)


"""
    prepare_start(G::GateInfo, psi::MPS, pathname; kwargs...)
    prepare_start(psi::MPS, pathname; kwargs...)            # UnitaryGates

Write depth 1 of a sequential run: the warm start of gates `G` and instructions built from `kwargs`.
"""
function prepare_start(G::GateInfo, psi::MPS, pathname::String; kwargs...)
    N = length(psi)
    x = G.warm_start(psi)
    save_locked(pathname*"N$(N)_T1_instructions.jld2", InversionInstructions(; gates = G.name, kwargs...))
    save_locked(pathname*"N$(N)_T1.jld2", fresh_depth(G, N, 1, x))
end

prepare_start(psi::MPS, pathname::String; kwargs...) = prepare_start(UnitaryGates, psi, pathname; kwargs...)


"""
    continue_inversion(G::GateInfo, ψ, maxtau, pathname; adapt = nothing)
    continue_inversion(ψ, maxtau, pathname, invertFunction; adapt = nothing)     # UnitaryGates

Run the next piece of work (start the next depth, or resume the current one), for a finite or an infinite MPS.
Every finished depth is appended to `N<N>_depths.csv`. Returns `:done` once depth `maxtau` is finished.

A `RankRaise` is logged and the next call resumes from the point it saved. `adapt = (step = 5, max = 40)` turns a
`GradientFreeze` into a maxrank increase: the gradbreak point becomes a checkpoint, maxrank grows by `step`
(for this depth and, through the copied instructions, all later ones) and the next call resumes from there.
Past `max` the freeze is rethrown.
"""
function continue_inversion(G::GateInfo, ψ, maxtau::Int, pathname::String; adapt = nothing,
                            invert = (G, ψ, tau, path; kw...) -> invert_maxrank(G, ψ, tau, path; kw...))
    N = file_N(ψ)
    pattern = Regex("^N$(N)_T(\\d+)\\.jld2\$")
    taus = [parse(Int, m.captures[1]) for f in readdir(pathname)
            for m in [match(pattern, f)] if !isnothing(m)]
    isempty(taus) && error("No saved checkpoint files found in $pathname for N=$N")
    last_tau = maximum(taus)

    result = load_locked(pathname*"N$(N)_T$(last_tau).jld2")
    ipath = pathname*"N$(N)_T$(last_tau)_instructions.jld2"
    isfile(ipath) && check_gates(G, load_locked(ipath), result, pathname*"N$(N)_T$(last_tau).jld2")

    if get(result, :finished, true)  # default true for old files w/o the field
        if last_tau < maxtau
            tau = last_tau+1
            @info "Depth $last_tau finished (converged=$(get(result,:converged,true))). " *
                "Adding a layer, continuing at depth $(tau)."
            x = vcat(result[G.key], [near_identity(G) for _ in 1:layer_gates(ψ, tau)])
            save_locked(pathname*"N$(N)_T$(tau).jld2", fresh_depth(G, N, tau, x))
            resuming = false
        else
            @info "Required maxtau already reached for this state"
            return :done
        end
    else
        tau = last_tau
        resuming = !isinf(result.gradnorm)
        resuming && @info "Depth $tau interrupted mid-solve (gradnorm=$(result.gradnorm)). Resuming."
    end

    try
        invert(G, ψ, tau, pathname; resuming = resuming)
    catch e
        if e isa RankRaise
            log_rank_raise(pathname, e, load_locked(pathname*"N$(N)_T$(tau)_checkpoint_instructions.jld2"))
            return :continue
        end
        (e isa GradientFreeze && adapt !== nothing) || rethrow()
        raise_maxrank_after_freeze!(pathname, e, adapt) || rethrow()
        return :continue
    end

    done  = load_locked(pathname*"N$(N)_T$(tau).jld2")
    instr = load_locked(pathname*"N$(N)_T$(tau+1)_instructions.jld2")   # a copy of what ran
    log_depth_event(pathname, N; tau, event = "finished", maxrank = instr.maxrank, atol = instr.atol,
                    niter = size(done.normgradhistory, 1), err = get(done, :err, ""),
                    gradnorm = done.gradnorm, time = get(done, :time, ""),
                    note = "converged=$(get(done, :converged, "")) err_reltol=$(instr.err_reltol)")
    return :continue
end

continue_inversion(ψ, maxtau::Int, pathname::String, invertFunction::Function; adapt = nothing) =
    continue_inversion(UnitaryGates, ψ, maxtau, pathname; adapt,
                       invert = (G, ψ, tau, path; kw...) -> invertFunction(ψ, tau, path; kw...))


"""
Turn the point where `invert_maxrank` froze into a checkpoint with a larger
maxrank, so that the next `continue_inversion` resumes from it. Returns false
(leaving everything untouched) if the new maxrank would exceed `adapt.max`.

Resuming from the frozen point rather than the last checkpoint keeps all the
progress: there the degenerate pair is split by the cut, and with the larger
maxrank both values are kept, so the cost is smooth again.
"""
function raise_maxrank_after_freeze!(pathname, e::GradientFreeze, adapt; logfile = nothing)
    N, tau, old = e.N, e.tau, e.maxrank
    new = old + adapt.step
    base  = pathname * "N$(N)_T$(tau)"
    gb    = load_locked(base * "_gradbreak.jld2")
    prev  = load_locked(base * ".jld2")
    plain = load_locked(base * "_instructions.jld2")
    err  = -expm1(-gb.cost)
    info = (; tau, maxrank = old, atol = plain.atol, niter = e.niter, err,
              gradnorm = e.gradnorm, time = get(prev, :time, 0.0))

    if new > adapt.max
        log_depth_event(pathname, N; info..., event = "freeze", logfile,
                        note = "maxrank $old: limit $(adapt.max) reached - giving up")
        return false
    end

    # keep the evidence; a later freeze at the same depth must not overwrite it
    mv(base * "_gradbreak.jld2", base * "_gradbreak_chi$(old).jld2"; force = true)

    # The resume reads the checkpoint instructions (it may not exist yet, if the
    # freeze came before the first checkpoint). The plain file is raised too, so
    # that restart_from_depth and later depths never fall back to the old value.
    ckpt_path = base * "_checkpoint_instructions.jld2"
    ckpt = copy(isfile(ckpt_path) && !isinf(prev.gradnorm) ? load_locked(ckpt_path) : plain)
    ckpt.maxrank  = new
    plain = copy(plain)
    plain.maxrank = new
    save_locked(base * "_instructions.jld2", plain)
    save_locked(ckpt_path, ckpt)

    # gradnorm finite => continue_inversion takes the resume path. The history
    # between the last checkpoint and the freeze is lost; the time is too.
    save_locked(base * ".jld2",
                merge((N = N, tau = tau), circuit_part(gb), (gradnorm = gb.gradnorm,
                 normgradhistory = prev.normgradhistory, cost = gb.cost, err = err,
                 time = get(prev, :time, 0.0), converged = false, finished = false)))

    log_depth_event(pathname, N; info..., event = "freeze", logfile, note = "maxrank $old -> $new")
    @warn "N=$N tau=$tau: gradient froze at maxrank=$old (iter $(e.niter)); resuming with maxrank=$new"
    return true
end


"""
    restart_from_depth(G::GateInfo, psi, depth_start, depth_max, pathname; kwargs...)
    restart_from_depth(psi, depth_start, depth_max, pathname, invertFunction; kwargs...)   # UnitaryGates

Discard every saved depth ≥ `depth_start`, build a fresh instruction set for
`depth_start` from the one used at `depth_start - 1` with `kwargs` overridden,
and run up to `depth_max`.

    restart_from_depth(UnitaryGates, psi, 7, 12, pathname; n_checkpoint=500)
"""
function restart_from_depth(G::GateInfo, psi, depth_start::Int, depth_max::Int, pathname::String;
                            invert = (G, ψ, tau, path; kw...) -> invert_maxrank(G, ψ, tau, path; kw...), kwargs...)
    N = file_N(psi)
    depth_start >= 2 || error("depth_start must be ≥ 2; use prepare_start for depth 1")

    prev = load_locked(pathname*"N$(N)_T$(depth_start-1).jld2")
    get(prev, :finished, true) ||
        error("depth $(depth_start-1) is not marked finished; finish or resume it first")
    check_gates(G, load_locked(pathname*"N$(N)_T$(depth_start-1)_instructions.jld2"), prev,
                pathname*"N$(N)_T$(depth_start-1).jld2")

    # 1. delete results, instructions, checkpoints and gradbreaks for tau ≥ depth_start
    pattern = Regex("^N$(N)_T(\\d+)(_instructions|_checkpoint_instructions|_gradbreak(_chi\\d+)?|_snap_it\\d+)?\\.jld2\$")
    for f in readdir(pathname)
        m = match(pattern, f)
        isnothing(m) && continue
        parse(Int, m.captures[1]) >= depth_start && rm(pathname*f)
    end

    # 2. seed depth_start from the *plain* instructions of depth_start-1
    #    (the plain file always holds the full maxiter, never a resume remainder)
    instr = copy(load_locked(pathname*"N$(N)_T$(depth_start-1)_instructions.jld2"))
    for (k, v) in kwargs
        hasfield(InversionInstructions, k) || error("InversionInstructions has no field :$k")
        setproperty!(instr, k, v)   # setproperty!, not setfield!, so values get converted
    end
    save_locked(pathname*"N$(N)_T$(depth_start)_instructions.jld2", instr)
    @info "restarting at depth $depth_start with $((; kwargs...))"

    # 3. run
    while continue_inversion(G, psi, depth_max, pathname; invert) != :done
    end
    return
end

restart_from_depth(psi, depth_start::Int, depth_max::Int, pathname::String, invertFunction::Function; kwargs...) =
    restart_from_depth(UnitaryGates, psi, depth_start, depth_max, pathname;
                       invert = (G, ψ, tau, path; kw...) -> invertFunction(ψ, tau, path; kw...), kwargs...)

"""
    edit_ongoing_simulation!(pathname, N; kwargs...)

Change parameters of a depth that was interrupted mid-solve. Kill the
run first, then call this, then resume with `continue_inversion`.

Picks whichever instructions file the resume will actually read: the
checkpoint one if a checkpoint was written before the kill, the plain
one if the run died before reaching its first checkpoint.

    edit_ongoing_simulation!(pathname, 20; n_checkpoint=500)
"""
function edit_ongoing_simulation!(pathname::String, N::Int; kwargs...)
    isempty(kwargs) && error("nothing to change")

    pattern = Regex("^N$(N)_T(\\d+)\\.jld2\$")
    taus = [parse(Int, m.captures[1]) for f in readdir(pathname)
            for m in [match(pattern, f)] if !isnothing(m)]
    isempty(taus) && error("no saved results in $pathname for N=$N")
    tau = maximum(taus)

    result = load_locked(pathname*"N$(N)_T$(tau).jld2")
    get(result, :finished, true) &&
        error("depth $tau is finished, nothing is mid-solve — " *
              "use restart_from_depth to redo it with different parameters")

    # exactly the choice continue_inversion / invert_maxrank make on resume
    resuming = !isinf(result.gradnorm)
    path = resuming ? pathname*"N$(N)_T$(tau)_checkpoint_instructions.jld2" :
                      pathname*"N$(N)_T$(tau)_instructions.jld2"

    instr = load_locked(path)
    for (k, v) in kwargs
        hasfield(InversionInstructions, k) || error("InversionInstructions has no field :$k")
        setproperty!(instr, k, v)   # setproperty!, not setfield!, so values get converted
    end
    save_locked(path, instr)
    @info "updated $((; kwargs...)) in $path (tau=$tau, resuming=$resuming)"
    return instr
end


# =====================================================================
#  Parallel inversion: every depth of a state optimised independently, at once
# =====================================================================
#
# Instead of growing one circuit depth by depth, every depth tau = 1…maxdepth
# starts from the same warm start (the prepare_start layer followed by tau-1 exact
# identity layers) and is optimised on its own worker. After the job's time is up,
# parallel_status shows the depth-vs-error curve from the checkpoints, and
# continue_parallel gives chosen depths more iterations.
#
# A task is a NamedTuple as in driver.jl:
#   label    for the log
#   N        chain length
#   outdir   where the files go. NOT a depth-by-depth run directory: the file
#            names are the same (N<N>_T<tau>.jld2, ...) but mean something else
#   h5       the state: read if the file exists, otherwise built from `make`
#   make     nothing or (:corr, ξ)
#   prepare  kwargs for InversionInstructions (maxrank, maxiter, err_reltol, ...)
#   gates    optional, the name of the gates (see GateInfo): :unitary if not given
# Per depth: N<N>_T<tau>.jld2 (+ _instructions, _checkpoint_instructions,
# _gradbreak) and the log N<N>_T<tau>_log.csv. Per state: the warm start
# N<N>_warmstart.jld2, shared by all its depths (also by ones added later).
#
# Call these on the master, after the workers are started and have this file
# loaded (see driver_parallel.jl). With no workers, pmap runs everything on the master.

"Load (or build and save) the state of a task, as a dense MPS."
function task_state(t)
    if isfile(t.h5)
        psi = h5open(f -> read(f, "psi", MPS), t.h5, "r")
    elseif t.make === nothing
        error("$(t.h5) does not exist and task \"$(t.label)\" has no recipe to build it")
    elseif t.make[1] === :corr
        psi = correlated_mps_xi(siteinds("Qubit", t.N), t.make[2])
        h5open(f -> write(f, "psi", psi), t.h5, "w")
    else
        error("unknown recipe $(t.make)")
    end
    length(psi) == t.N || error("$(t.h5) holds an MPS of length $(length(psi)), expected $(t.N)")
    return dense(psi)
end

"""
    prepare_parallel(G::GateInfo, psi, depths, pathname; kwargs...) -> depths added
    prepare_parallel(psi, depths, pathname; kwargs...)                # UnitaryGates

Write the starting point of every depth in `depths` that has no file yet: the
warm start of the state (drawn once and kept in N<N>_warmstart.jld2) followed by
tau-1 identity layers (`pad_gate`: exact identities for unitaries), with instructions
built from `kwargs`. Existing depths are never touched, so calling it again only adds depths.
"""
function prepare_parallel(G::GateInfo, psi::MPS, depths, pathname::String; kwargs...)
    N = length(psi)
    todo = [tau for tau in depths if !isfile(pathname * "N$(N)_T$(tau).jld2")]
    isempty(todo) && return todo
    wpath = pathname * "N$(N)_warmstart.jld2"
    isfile(wpath) || save_locked(wpath, G.warm_start(psi))
    warm = load_locked(wpath)
    instr = InversionInstructions(; gates = G.name, kwargs...)
    for tau in todo
        nid = n_unitaries(N, tau) - length(warm)
        x   = append!(copy(warm), pad_gate(G) for _ in 1:nid)   # not vcat: an empty comprehension is a Vector{Any}
        save_locked(pathname * "N$(N)_T$(tau)_instructions.jld2", instr)
        save_locked(pathname * "N$(N)_T$(tau).jld2", fresh_depth(G, N, tau, x))
    end
    return todo
end

prepare_parallel(psi::MPS, depths, pathname::String; kwargs...) = prepare_parallel(UnitaryGates, psi, depths, pathname; kwargs...)

"""
    run_depth(G::GateInfo, psi, tau, pathname; adapt = nothing) -> Symbol
    run_depth(psi, tau, pathname; adapt = nothing)                   # UnitaryGates

Run one depth of a parallel inversion until it stops (maxiter, gradtol or
err_reltol), resuming from its last checkpoint if it was interrupted. A depth
that is already finished is left alone (`continue_parallel` reopens it). With
`adapt = (step, max)` a GradientFreeze raises maxrank, as in continue_inversion.
"""
function run_depth(G::GateInfo, psi::MPS, tau::Int, pathname::String; adapt = nothing)
    N = length(psi)
    base = pathname * "N$(N)_T$(tau)"
    logfile = base * "_log.csv"
    while true
        result = load_locked(base * ".jld2")
        get(result, :finished, false) && return :already_finished
        try
            invert_maxrank(G, psi, tau, pathname; resuming = !isinf(result.gradnorm), sequential = false)
        catch e
            if e isa RankRaise
                log_rank_raise(pathname, e, load_locked(base * "_checkpoint_instructions.jld2"); logfile)
                continue
            end
            (e isa GradientFreeze && adapt !== nothing) || rethrow()
            raise_maxrank_after_freeze!(pathname, e, adapt; logfile) || rethrow()
            continue
        end
        done  = load_locked(base * ".jld2")
        instr = load_locked(base * "_instructions.jld2")
        log_depth_event(pathname, N; tau, event = "finished", maxrank = instr.maxrank, atol = instr.atol,
                        niter = size(done.normgradhistory, 1), err = get(done, :err, ""),
                        gradnorm = done.gradnorm, time = get(done, :time, ""), logfile,
                        note = "converged=$(get(done, :converged, "")) err_reltol=$(instr.err_reltol)")
        return :finished
    end
end

run_depth(psi::MPS, tau::Int, pathname::String; adapt = nothing) = run_depth(UnitaryGates, psi, tau, pathname; adapt)

"Run (task, tau) pairs on the workers, most expensive first; report and return the outcome of each."
function run_depth_pairs(pairs; adapt = nothing)
    pairs = sort(collect(pairs); by = p -> p[1].N * p[2], rev = true)
    results = pmap(pairs; on_error = identity) do (t, tau)
        s = @elapsed status = run_depth(task_gates(t), task_state(t), tau, t.outdir; adapt)
        (status, s)
    end
    for ((t, tau), r) in zip(pairs, results)
        r isa Exception ? @error("$(t.label) T=$tau failed", exception = r) :
                          @info("$(t.label) T=$tau: $(r[1]) in $(round(r[2] / 3600; digits = 2)) h")
    end
    return [(label = t.label, tau = tau, result = r) for ((t, tau), r) in zip(pairs, results)]
end

"""
    refine_depths!(t, source, targets) -> Vector{String}

Restart the parallel depths `targets` of task `t` from the latest circuit of depth `source`
(its final circuit, or its last checkpoint if it is still running). A shallower target t < s
keeps the first n_unitaries(N, t) gates, i.e. the source with its last s - t layers removed
(output side, so the brickwork parity is untouched); a deeper target gets s - t exact identity
layers appended (`pad_gate` of the task's gates, as prepare_parallel pads), so it starts at the source's error. The per-gate
ranks of the source (gate_maxranks, from the instructions its circuit ran with) are carried
over gate by gate, truncated or padded with the target's maxrank.

Each target's previous files (its .jld2, instructions, checkpoint instructions, snapshots,
gradbreak) are moved to `<outdir>/refine_backup/T<t>_<timestamp>/` (its _log.csv is copied
there and kept, with a "refine" event appended), a copy of the source depth's files (no
snapshots) goes to `<outdir>/refine_backup/T<s>_source_<timestamp>/`, and one row per target is
appended to `<outdir>/refine_backup/refines.csv` (errors and iterations of the source, of the
previous target circuit and of the new start; see refine_compare); then the target is written as a depth that
was never started, with its old plain instructions (maxrank, budget, ...) and the carried
ranks, so run_depth starts it from this circuit. The source itself is not touched (it simply
continues). Run on the master, with no worker running these depths.
"""
function refine_depths!(t, source::Int, targets)
    N, out = t.N, t.outdir
    G = task_gates(t)
    sbase = out * "N$(N)_T$(source)"
    isfile(sbase * ".jld2") || error("$(t.label): source depth $source has no files")
    rs = load_locked(sbase * ".jld2")
    splain = load_locked(sbase * "_instructions.jld2")
    check_gates(G, splain, rs, sbase * ".jld2")
    xs = rs[G.key]
    nUs = n_unitaries(N, source)
    length(xs) == nUs || error("$(t.label): T$source circuit has $(length(xs)) gates, expected $nUs")
    sinstr = (!get(rs, :finished, false) && isfile(sbase * "_checkpoint_instructions.jld2")) ?
             load_locked(sbase * "_checkpoint_instructions.jld2") : splain
    sranks = gate_ranks(sinstr, nUs)
    ψ = dense(task_state(t))
    z = MPS(siteinds(ψ), ["0" for _ in 1:N]); orthogonalize!(z, 1)
    stamp = Libc.strftime("%Y%m%d-%H%M%S", time())
    notes = String[]
    broot = out * "refine_backup/"; mkpath(broot)
    # a copy of the source depth as it was when it was used (it keeps running and changing)
    sdir = broot * "T$(source)_source_$(stamp)/"; mkpath(sdir)
    for f in filter(f -> occursin(Regex("^N$(N)_T$(source)(\\.jld2|_.+)\$"), f), readdir(out))
        occursin("_snap_it", f) || cp(out * f, sdir * f; force = true)
    end
    manifest = broot * "refines.csv"
    isfile(manifest) || open(io -> println(io, "timestamp,N,target,source,source_err,source_iters,prev_err,prev_iters,start_err,backup"), manifest, "w")
    serr, sits = get(rs, :err, NaN), size(rs.normgradhistory, 1)
    for tau in sort(collect(targets))
        tau == source && continue
        base = out * "N$(N)_T$(tau)"
        nU = n_unitaries(N, tau)
        x = tau < source ? xs[1:nU] : append!(copy(xs), pad_gate(G) for _ in 1:(nU - nUs))
        plain = copy(isfile(base * "_instructions.jld2") ? load_locked(base * "_instructions.jld2") : splain)
        mr = something(plain.maxrank, sinstr.maxrank)
        plain.gate_maxranks = [i <= nUs ? sranks[i] : mr for i in 1:nU]
        # error of the new starting circuit, with the ranks it will run with
        ϕ, Sn = apply_brickwork(G.toMatrices(x), z; trunc = (maxrank = mr, atol = plain.atol), maxranks = gate_ranks(plain, nU))
        err_new = -expm1(log(abs(sproduct(ψ, ϕ))) + sum(log.(Sn)))
        rold = isfile(base * ".jld2") ? load_locked(base * ".jld2") : nothing
        err_old = rold === nothing ? NaN : get(rold, :err, NaN)
        if rold !== nothing && isnan(err_old)        # a circuit that never ran (e.g. refined before): compute it
            iold = isfile(base * "_instructions.jld2") ? load_locked(base * "_instructions.jld2") : plain
            ϕo, Sno = apply_brickwork(G.toMatrices(rold[G.key]), z;
                                      trunc = (maxrank = something(iold.maxrank, mr), atol = iold.atol),
                                      maxranks = gate_ranks(iold, length(rold[G.key])))
            err_old = -expm1(log(abs(sproduct(ψ, ϕo))) + sum(log.(Sno)))
        end
        its_old = rold === nothing ? 0 : size(rold.normgradhistory, 1)
        # back up the previous files of this depth
        olds = filter(f -> occursin(Regex("^N$(N)_T$(tau)(\\.jld2|_.+)\$"), f), readdir(out))
        if !isempty(olds)
            bdir = out * "refine_backup/T$(tau)_$(stamp)/"; mkpath(bdir)
            for f in olds
                f == "N$(N)_T$(tau)_log.csv" ? cp(out * f, bdir * f; force = true) : mv(out * f, bdir * f; force = true)
            end
        end
        save_locked(base * "_instructions.jld2", plain)
        save_locked(base * ".jld2", fresh_depth(G, N, tau, x))
        how = tau < source ? "removed the last $(source - tau) layer(s)" : "appended $(tau - source) identity layer(s)"
        note = "refined from T$source ($how): start err $(round(err_new; sigdigits = 4)), previous err $(round(err_old; sigdigits = 4))" *
               (isempty(olds) ? "" : "; old files in refine_backup/T$(tau)_$(stamp)/")
        log_depth_event(out, N; tau, event = "refine", maxrank = mr, atol = plain.atol, err = err_new,
                        logfile = base * "_log.csv", note)
        open(manifest, "a") do io
            println(io, join([Libc.strftime("%Y-%m-%d %H:%M:%S", time()), N, tau, source, serr, sits, err_old, its_old, err_new,
                              isempty(olds) ? "" : "refine_backup/T$(tau)_$(stamp)/"], ","))
        end
        push!(notes, "T$tau: $note")
    end
    return notes
end

"""
    refine_compare(pathname, N; io = stdout)

For every refine recorded in `<pathname>/refine_backup/refines.csv` (N only): the error the
target depth had before (its backed-up circuit), the error it started from, and the error it
has now (its live file), plus the best of the two circuits; a target refined several times
appears once per refine. Returns the rows as NamedTuples.
"""
function refine_compare(pathname::String, N::Int; io = stdout)
    manifest = pathname * "refine_backup/refines.csv"
    isfile(manifest) || return NamedTuple[]
    rows = NamedTuple[]
    lines = readlines(manifest)
    for l in lines[2:end]
        c = split(l, ",")
        parse(Int, c[2]) == N || continue
        tau = parse(Int, c[3]); src = parse(Int, c[4])
        prev, start = parse(Float64, c[7]), parse(Float64, c[9])
        f = pathname * "N$(N)_T$(tau).jld2"
        r = isfile(f) ? load_locked(f) : nothing
        now = r === nothing ? NaN : get(r, :err, NaN)
        its = r === nothing ? 0 : size(r.normgradhistory, 1)
        isnan(now) && r !== nothing && isinf(r.gradnorm) && (now = start)     # not started yet: still at its start
        best = isnan(now) ? "previous" : (isnan(prev) || now < prev) ? "refined" : "previous"
        push!(rows, (when = c[1], tau = tau, source = src, prev_err = prev, prev_iters = parse(Int, c[8]),
                     start_err = start, now_err = now, now_iters = its, best = best, backup = c[10]))
    end
    isempty(rows) && return rows
    println(io, "  refines (refine_backup/refines.csv):")
    println(io, "    when                 T   from  previous err (iters)   start err   now err (iters)      best")
    for x in rows
        @printf(io, "    %-19s  %2d   T%-3d  %.4e (%7d)    %.3e   %.4e (%7d)   %s\n", x.when, x.tau, x.source,
                x.prev_err, x.prev_iters, x.start_err, x.now_err, x.now_iters, x.best)
    end
    return rows
end

"""
    run_parallel_tasks(tasks; adapt = nothing)

The common runner. Besides the fields above, every task carries its own `depths`,
`mode` and `settings` (a NamedTuple of InversionInstructions fields):
  :start     prepare the depths without files (with `settings` as their
             instructions), then run them all: unfinished depths resume from
             their last checkpoint, finished ones are skipped
  :run       run the existing depths only, preparing nothing
  :continue  reopen the depths with `settings` as overrides (see reopen_depth!),
             then run them
  :refine    first restart every depth except `t.refine` from the latest circuit
             of depth `t.refine` (see refine_depths!), then as :continue (the
             source depth continues from where it is)
Preparing and reopening happen here, on the master; then all (state, depth) pairs
of all tasks run in one worker pool, the most expensive first.
"""
function run_parallel_tasks(tasks; adapt = nothing)
    for t in tasks, k in keys(t.settings)
        hasfield(InversionInstructions, k) || error("InversionInstructions has no field :$k")
    end
    todo = Tuple{Any,Int}[]
    for t in tasks
        mkpath(t.outdir)
        exists(tau) = isfile(t.outdir * "N$(t.N)_T$(tau).jld2")
        if t.mode === :start || t.mode === :run
            if t.mode === :start
                added = prepare_parallel(task_gates(t), task_state(t), t.depths, t.outdir; t.settings...)
                isempty(added) || @info "$(t.label): prepared depths $(added)"
            end
            append!(todo, [(t, tau) for tau in t.depths if exists(tau)])
        elseif t.mode === :continue || t.mode === :refine
            if t.mode === :refine
                # the source is only read here (all refines and reopens happen before any worker
                # starts); it is run too only if it is one of t.depths
                for n in refine_depths!(t, t.refine, t.depths)
                    @info "$(t.label) $n"
                end
            end
            for tau in t.depths
                if !exists(tau)
                    @warn "$(t.label): depth $tau has no files, skipped"
                    continue
                end
                @info "$(t.label) T=$tau: $(reopen_depth!(t, tau; t.settings...))"
                push!(todo, (t, tau))
            end
        else
            error("unknown mode $(t.mode) for $(t.label)")
        end
    end
    return run_depth_pairs(todo; adapt)
end

"""
    parallel_inversion(tasks, depths; prepare = true, adapt = nothing)

Invert every task's state at every depth in `depths` (e.g. 1:maxdepth) at once,
one (state, depth) pair per worker, deepest and longest first. Depths without
files are prepared first (on the master, with the task's `prepare` settings);
unfinished ones resume from their last checkpoint, finished ones are skipped. So
the same call starts a run, resumes it after the job ended, and adds depths.
`prepare = false` only runs existing depths.
"""
parallel_inversion(tasks, depths; prepare = true, adapt = nothing) =
    run_parallel_tasks([merge(t, (depths = depths, mode = prepare ? :start : :run,
                                  settings = get(t, :prepare, NamedTuple()))) for t in tasks]; adapt)

"""
Make a depth ready to run again with instruction fields overridden by `kwargs`:
a finished depth is reopened from its final circuit (its history and time are
kept; the value criterion needs two fresh n_conv windows before it can stop it);
an interrupted one gets the overrides on the checkpoint it resumes from; one never
started gets them on its plain instructions. `maxiter` counts the iterations of
this continuation (the plain instructions keep the original budget).
"""
function reopen_depth!(t, tau; kwargs...)
    base = t.outdir * "N$(t.N)_T$(tau)"
    r = load_locked(base * ".jld2")
    plain = copy(load_locked(base * "_instructions.jld2"))
    ckptpath = base * "_checkpoint_instructions.jld2"
    if get(r, :finished, false)
        # a finite gradnorm makes run_depth take the resume path from this circuit
        save_locked(base * ".jld2", merge((N = t.N, tau = tau), circuit_part(r), (gradnorm = r.gradnorm,
                    normgradhistory = r.normgradhistory, cost = get(r, :cost, NaN), err = get(r, :err, NaN),
                    time = get(r, :time, 0.0), converged = false, finished = false)))
        ckpt, state = copy(plain), "reopened"
    elseif !isinf(r.gradnorm)
        ckpt, state = copy(isfile(ckptpath) ? load_locked(ckptpath) : plain), "resumed"
    else
        ckpt, state = nothing, "not started"
    end
    for (k, v) in kwargs
        (k !== :maxiter || ckpt === nothing) && setproperty!(plain, k, v)
        ckpt === nothing || setproperty!(ckpt, k, v)
    end
    save_locked(base * "_instructions.jld2", plain)
    ckpt === nothing || save_locked(ckptpath, ckpt)
    log_depth_event(t.outdir, t.N; tau, event = "continue", maxrank = plain.maxrank, atol = plain.atol,
                    err = get(r, :err, ""), logfile = base * "_log.csv",
                    note = "$state with $((; kwargs...))")
    return state
end

"""
    continue_parallel(tasks, depths; adapt = nothing, kwargs...)

Give the chosen `depths` of every task more iterations, in parallel. `kwargs`
override instruction fields for this continuation, e.g. `maxiter = 50_000`
(iterations of this continuation) or `err_reltol = 1e-4`. Finished depths are
reopened from their final circuit, interrupted ones resume from their last
checkpoint. Depths without files are skipped (use parallel_inversion to add them).
"""
continue_parallel(tasks, depths; adapt = nothing, kwargs...) =
    run_parallel_tasks([merge(t, (depths = depths, mode = :continue, settings = (; kwargs...))) for t in tasks]; adapt)

"""
    error_at(history, M) -> err

The error a run had after `M` iterations, read from its per-iteration history
(`normgradhistory`, column 1 = cost f, err = 1 - exp(-f)): what the same run would
have returned with maxiter = M. NaN if it has not got that far (yet).
"""
error_at(h::AbstractMatrix, M::Integer) = M + 1 <= size(h, 1) ? -expm1(-h[M+1, 1]) : NaN

"""
    parallel_status(pathname, N; at = nothing, depths = nothing, io = stdout) -> rows

Depth vs error of a parallel run, from the saved files (final results, or the
latest checkpoint of depths still running or interrupted), printed as a table.
`at = [10_000, 100_000]` adds the error each depth had after that many iterations
(from its history, see `error_at`): the depth-vs-error curve at several maxiters
from one long run. A depth that converged earlier shows its final error there;
NaN means a depth has not run that many iterations (yet). `snaps` counts the
circuits kept as snapshots. `depths` restricts the table to some depths.
"""
function parallel_status(pathname::String, N::Int; at = nothing, depths = nothing, io = stdout)
    pattern = Regex("^N$(N)_T(\\d+)\\.jld2\$")
    files = readdir(pathname)
    taus = sort([parse(Int, m[1]) for f in files for m in [match(pattern, f)] if m !== nothing])
    depths === nothing || filter!(in(depths), taus)
    its = at === nothing ? Int[] : Int.(collect(at))
    rows = map(taus) do tau
        r = load_locked(pathname * "N$(N)_T$(tau).jld2")
        ipath = pathname * "N$(N)_T$(tau)_instructions.jld2"
        maxrank = isfile(ipath) ? load_locked(ipath).maxrank : nothing
        state = get(r, :finished, false) ? (get(r, :converged, false) ? "converged" : "stopped") :
                isinf(r.gradnorm) ? "not started" : "running/interrupted"
        snaps = count(f -> startswith(f, "N$(N)_T$(tau)_snap_it"), files)
        # a converged depth would have returned its final error with any larger maxiter;
        # otherwise NaN = not got that far (yet)
        h = r.normgradhistory
        eat(M) = (e = error_at(h, M); isnan(e) && state == "converged" ? -expm1(-h[end, 1]) : e)
        (tau = tau, state = state, niter = size(h, 1), err = get(r, :err, NaN),
         gradnorm = r.gradnorm, hours = get(r, :time, 0.0) / 3600, maxrank = maxrank, snaps = snaps,
         err_at = [eat(M) for M in its])
    end
    fmt(x) = rpad(string(round(x; sigdigits = 4)), 11)
    println(io, "  tau  state                 niter        err         |grad|     hours   maxrank  snaps",
            join(["  err@" * rpad(string(M), 6) for M in its]))
    for r in rows
        println(io, rpad("  $(r.tau)", 6), rpad(r.state, 21), lpad(r.niter, 7), "   ",
                fmt(r.err), " ", rpad(string(round(r.gradnorm; sigdigits = 3)), 10),
                " ", lpad(string(round(r.hours; digits = 2)), 6), "   ", rpad(string(something(r.maxrank, "-")), 7),
                lpad(r.snaps, 5), join(["  " * fmt(e) for e in r.err_at]))
    end
    return rows
end
