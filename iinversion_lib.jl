# =====================================================================
#  iinversion_lib.jl — inversion of infinite MPS: the methods of inversion_lib.jl for a target
#  that is an iMPS (irrules.jl), with a cell of any even number L of sites
#
#  There are L/2 gates per layer, layer by layer in the circuit: if t is odd layer t acts on the
#  sites (1,2), (3,4), ..., if it is even on (2,3), ..., (L,1). The circuit acts on the product
#  state with the local states saved in N0_start.jld2 (`ψ0` of prepare_start, |0> on every site
#  by default). Costs and errors are PER SITE:
#      cost = -log(overlap per site),   err = 1 - exp(-cost)
#  to be compared with -log(1 - err)/N of a chain of N sites.
#
#  The files are those of the finite case with N = 0 (N0_T5.jld2, N0_depths.csv, ...), so every
#  helper that takes a path and N works here too, e.g. edit_ongoing_simulation!(path, 0; m = 10)
#  or parallel_status(path, 0). One directory per state and settings.
#
#      prepare_start(UnitaryGates, ψ, path; maxrank = 20)          # or GaussianGates (GFidelity)
#      while continue_inversion(UnitaryGates, ψ, 30, path) != :done end
#      invert_multistart(UnitaryGates, ψ, 1:12, path; nstarts = 8) # several starts per depth
# =====================================================================

isdefined(@__MODULE__, :InversionInstructions) || include("inversion_lib.jl")
include("irrules.jl")

const NINF = 0


### STATES

"The state of `correlated_mps` in the thermodynamic limit."
function correlated_imps(g::Number)
    A = zeros(ComplexF64, 2, 2, 2)       # A[a, i, b] = (A^{i-1})_{ab}
    A[:, 1, :] = [0 0; 1 1]
    A[:, 2, :] = [1 g; 0 0]
    return iMPS(A, A)
end

correlated_imps_xi(ξ::Real) = correlated_imps(g_from_xi(ξ))

"Write the tensors `T1`, `T2`, ... and the Schmidt values `Lambda1`, `Lambda2`, ... of the cell."
function write_imps(path::String, ψ::iMPS)
    h5open(path, "w") do f
        for i in 1:length(ψ)
            f["T$i"] = ψ.Ts[i]; f["Lambda$i"] = ψ.Λs[i]
        end
    end
end

"""
Read an infinite MPS: the tensors (left bond, site, right bond) of the cell are the datasets `T1`, `T2`, ...,
or `A`, `B` for a cell of two sites. If the Schmidt values (`Lambda1`, ... or `LambdaA`, `LambdaB`) are not there,
the tensors can be in any gauge and are brought to canonical form.
"""
function read_imps(path::String)
    h5open(path, "r") do f
        if haskey(f, "A")
            Ts = [read(f, "A"), read(f, "B")]
            Λn = ["LambdaA", "LambdaB"]
        else
            L = count(k -> occursin(r"^T\d+$", k), keys(f))
            Ts = [read(f, "T$i") for i in 1:L]
            Λn = ["Lambda$i" for i in 1:L]
        end
        all(k -> haskey(f, k), Λn) || return iMPS(Ts)
        return iMPS(Vector{Array{ComplexF64,3}}(Ts), [Matrix{Float64}(read(f, k)) for k in Λn])
    end
end


### THE START

"""
    start_states(ψ0, L) -> vector of L local states

The local states of the product state a circuit acts on, from `ψ0`: `nothing` (|0> on every site), a vector of
local states (e.g. `[[1, 0], [0, 1]]`, repeated if the cell is a multiple of it) or a string (e.g. "01").
"""
start_states(::Nothing, L::Int) = [ComplexF64[1, 0] for _ in 1:L]
start_states(cell::String, L::Int) = start_states(cell_states(cell), L)
function start_states(states::AbstractVector{<:AbstractVector{<:Number}}, L::Int)
    L % length(states) == 0 || error("$(length(states)) local states do not tile a cell of $L sites")
    return [Vector{ComplexF64}(states[mod1(i, length(states))]) for i in 1:L]
end

"The local states saved in `pathname` (N0_start.jld2), |0> on every site if there are none."
saved_start(pathname, L::Int) = (f = pathname * "N$(NINF)_start.jld2"; start_states(isfile(f) ? load_locked(f) : nothing, L))


### THE TARGET STATE (see inversion_lib.jl)

file_N(ψ::iMPS) = NINF
default_maxrank(ψ::iMPS) = maxbond(ψ)
ngates(ψ::iMPS, tau::Int) = tau * (length(ψ) ÷ 2)
layer_gates(ψ::iMPS, t::Int) = length(ψ) ÷ 2
run_label(ψ::iMPS, tau) = "infinite tau=$tau"
start_state(ψ::iMPS, pathname) = product_imps(saved_start(pathname, length(ψ)))

"Cost per site for the gates `arrU` acting on `ϕ0`: -log of the overlap per site, with the norm lost in the truncations."
function circuit_cost(ψ::iMPS, ϕ0::iMPS, arrU; trunc, maxranks)
    Ts, _ = apply_brickwork(arrU, ϕ0.Ts, ϕ0.Λs; trunc, maxranks)
    return logoverlap(ψ.Ts, Ts)
end

"(overlap of the normalized state, norm lost in the truncations), per site: the sum is the cost."
function overlap_costs(ψ::iMPS, ϕ0::iMPS, arrU; trunc, maxranks)
    ϕ = apply_brickwork(arrU, ϕ0; trunc, maxranks)
    lost = lognorm(ϕ)
    return (logoverlap(ψ, ϕ) - lost, lost)
end


### SEQUENTIAL RUNS

"A unitary at distance ~0.01 from the identity."
near_identity() = near_identity(UnitaryGates)

"""
    warm_start_layer(ψ::iMPS, states)

The depth-1 warm start of unitaries: the gates sending the start `states` to the local states of the largest
Schmidt value on every bond of `ψ`, each moved by ~0.01 from there (as in the finite case).
"""
function warm_start_layer(ψ::iMPS, states)
    # gate1(v) sends |0> to v
    gate1(v) =(v = v / norm(v); [v[1] -conj(v[2]); v[2] conj(v[1])])
    map(1:2:length(ψ)) do i
        a, b = ψ.Ts[i][1, :, 1], ψ.Ts[i+1][1, :, 1]
        min(norm(a), norm(b)) > 1e-6 || return Matrix{ComplexF64}(random_unitary(4))
        s1, s2 = states[i], states[i+1]
        near_identity() * kron(gate1(b) * gate1(s2)', gate1(a) * gate1(s1)')       # the left site is the fast index
    end
end

warm_start_layer(ψ::iMPS) = warm_start_layer(ψ, start_states(nothing, length(ψ)))

"""
    prepare_start(G::GateInfo, ψ::iMPS, pathname; ψ0 = nothing, kwargs...)
    prepare_start(ψ::iMPS, pathname; kwargs...)                   # UnitaryGates

Write depth 1: the start `ψ0` (see `start_states`: |0> on every site by default) in N0_start.jld2, the warm start of
gates `G` and instructions built from `kwargs`.
"""
function prepare_start(G::GateInfo, ψ::iMPS, pathname::String; ψ0 = nothing, kwargs...)
    states = start_states(ψ0, length(ψ))
    save_locked(pathname * "N$(NINF)_start.jld2", states)
    save_locked(pathname * "N$(NINF)_T1_instructions.jld2", InversionInstructions(; gates = G.name, kwargs...))
    save_locked(pathname * "N$(NINF)_T1.jld2", fresh_depth(G, NINF, 1, G.warm_start(ψ, states)))
end

prepare_start(ψ::iMPS, pathname::String; kwargs...) = prepare_start(UnitaryGates, ψ, pathname; kwargs...)


### MULTI-START

"""
    multistart_start(G, s, tau, xprev, ψ, states) -> (circuit, kind)

Start number `s` at depth `tau`, with `xprev` the best circuit of the previous depth. The first is the one of the
sequential runs (`:warm` at depth 1, `:new` a layer near the identity added); the others are, in turn: `:random` all
the gates random, `:layer` a random new layer, `:moved` all the gates moved by ~0.3. The random numbers depend on
`s` and `tau` only, so an interrupted run finds the same starts again.
"""
function multistart_start(G::GateInfo, s::Int, tau::Int, xprev, ψ::iMPS, states)
    rng = Xoshiro(1000tau + s)
    nl = layer_gates(ψ, tau)
    tau == 1 && return s == 1 ? (G.warm_start(ψ, states), :warm) : ([G.random_gate(rng) for _ in 1:nl], :random)
    s == 1 && return vcat(xprev, [near_identity(G, 0.01, rng) for _ in 1:nl]), :new
    kind = (:random, :layer, :moved)[mod1(s - 1, 3)]
    kind === :random && return [G.random_gate(rng) for _ in 1:ngates(ψ, tau)], kind
    kind === :layer  && return vcat(xprev, [G.random_gate(rng) for _ in 1:nl]), kind
    return [perturb_gate(G, x, 0.3, rng) for x in vcat(xprev, [G.identity_gate for _ in 1:nl])], kind
end

"Run one start in its own folder, or go on with it if it was interrupted. Returns the saved result."
function run_start(G::GateInfo, ψ::iMPS, tau::Int, dir::String, x, instr, states, adapt)
    file = dir * "N$(NINF)_T$tau.jld2"
    if !isfile(file)
        mkpath(dir)
        save_locked(dir * "N$(NINF)_start.jld2", states)
        save_locked(dir * "N$(NINF)_T$(tau)_instructions.jld2", instr)
        save_locked(file, fresh_depth(G, NINF, tau, x))
    end
    while !load_locked(file).finished
        continue_inversion(G, ψ, tau, dir; adapt)
    end
    return load_locked(file)
end

"""
    invert_multistart(G::GateInfo, ψ::iMPS, depths, pathname; nstarts = 8, adapt = (step = 6, max = 60), ψ0 = nothing, kwargs...)

All the depths up to `last(depths)`, one after the other. Each one is optimised (`invert_maxrank`) from `nstarts`
different starts (see `multistart_start`) and the lowest cost is kept and passed to the next depth; `nstarts = 1`
is the plain sequential run. `ψ0` and `kwargs` (fields of `InversionInstructions`) are used when the folder is new;
here `err_reltol = 0`, so a run stops only at `gradtol` or `maxiter`. Called again on the same folder it goes on from
where it was.

The starts run in parallel if there are workers with the library loaded. The best ones are in `N0_T<tau>.jld2`,
all of them in `starts/T<tau>_s<s>/` and, one row each, in `starts.csv`.
"""
function invert_multistart(G::GateInfo, ψ::iMPS, depths::AbstractRange{Int}, pathname::String; nstarts::Int = 8,
                           adapt = (step = 6, max = 60), ψ0 = nothing, kwargs...)
    first(depths) == 1 || error("the depths start from 1, as each one starts from the previous")
    pathname = rstrip(pathname, '/') * "/"
    mkpath(pathname)
    file(tau) = pathname * "N$(NINF)_T$tau.jld2"
    instrfile(tau) = pathname * "N$(NINF)_T$(tau)_instructions.jld2"
    isfile(instrfile(1)) || prepare_start(G, ψ, pathname; ψ0, m = 20, err_reltol = 0.0, kwargs...)
    states = saved_start(pathname, length(ψ))

    for tau in depths
        isfile(file(tau)) && load_locked(file(tau)).finished && continue
        instr = load_locked(instrfile(tau))
        xprev = nothing
        if tau > 1
            prev = load_locked(file(tau - 1))
            check_gates(G, instr, prev, file(tau - 1))
            xprev = prev[G.key]
        end
        folder(s) = pathname * "starts/T$(tau)_s$s/"
        results = pmap(1:nstarts; on_error = identity) do s
            x0, kind = multistart_start(G, s, tau, xprev, ψ, states)
            ins = copy(instr)
            ins.gates = G.name
            kind === :random && empty!(ins.gate_maxranks)       # the raised ranks are those of the previous circuit's gates
            res = run_start(G, ψ, tau, folder(s), x0, ins, states, adapt)
            (s = s, kind = kind, cost = res.cost, gradnorm = res.gradnorm, converged = res.converged,
             niter = size(res.normgradhistory, 1), time = res.time)
        end
        for e in results; e isa Exception && @warn("tau=$tau: a start failed", exception = e); end
        ok = sort([r for r in results if !(r isa Exception)]; by = r -> r.cost)
        isempty(ok) && error("all the starts of depth $tau failed")

        new = !isfile(pathname * "starts.csv")
        open(pathname * "starts.csv", "a") do io
            new && println(io, "tau,start,kind,cost,gradnorm,converged,niter,time")
            foreach(r -> println(io, join((tau, r.s, r.kind, r.cost, r.gradnorm, r.converged, r.niter, round(r.time; digits = 1)), ",")), ok)
        end
        b = ok[1]
        cp(folder(b.s) * "N$(NINF)_T$(tau+1)_instructions.jld2", instrfile(tau + 1); force = true)      # with the maxrank of the best
        cp(folder(b.s) * "N$(NINF)_T$tau.jld2", file(tau); force = true)
        log_depth_event(pathname, NINF; tau, event = "finished", maxrank = load_locked(instrfile(tau + 1)).maxrank, atol = instr.atol,
                        niter = b.niter, err = -expm1(-b.cost), gradnorm = b.gradnorm, time = b.time,
                        note = "best of $(length(ok)) starts ($(b.kind)) converged=$(b.converged)")
        @info "infinite tau=$tau: best of $(length(ok)) starts $(b.cost) ($(b.kind)), worst $(ok[end].cost)"
    end
    return [load_locked(file(tau)) for tau in depths]
end


### PRECONDITIONED L-BFGS (UNITARIES)
#
# With L/2 gates per layer the circuit has 8Lτ parameters, so the geometric tensor G of the state can be
# built and diagonalized. Close to the target G is the Hessian of the cost, and L-BFGS with (G + μ)^-1 as
# first guess of the inverse Hessian needs a few hundred iterations instead of many thousands. Far from it
# G is not the Hessian (which has negative directions), so the start is plain L-BFGS.
# The circuit acts on `ϕ0`, |0...0> by default.

"Orthonormal basis of the 4x4 skew-Hermitian matrices, for the metric `inner` of the optimizer."
const SKEW_BASIS = let e(i, j) = (m = zeros(ComplexF64, 4, 4); m[i, j] = 1; m), b = Matrix{ComplexF64}[]
    for i in 1:4
        push!(b, im * e(i, i))
        for j in i+1:4
            push!(b, (e(i, j) - e(j, i)) / √2, im * (e(i, j) + e(j, i)) / √2)
        end
    end
    b
end

"The 16 real coordinates per gate of the tangent vector `X` at `arrU`, and the way back."
tangent_coords(arrU, X) = [real(dot(b, U' * x)) for (U, x) in zip(arrU, X) for b in SKEW_BASIS]
tangent_vector(arrU, v) = [arrU[t] * sum(v[16(t-1)+a] * SKEW_BASIS[a] for a in 1:16) for t in eachindex(arrU)]

"Cost per site and its Riemannian gradient for the target `ψ`."
function cost_and_gradient(ψ::iMPS, arrU; trunc, maxranks, ϕ0 = zero_imps(length(ψ)))
    f, g = withgradient(U -> circuit_cost(ψ, ϕ0, U; trunc, maxranks), arrU)
    return f, project(arrU, g[1])
end

"""
    geometric_tensor(arrU; trunc, maxranks, ϕ0, step = 1e-4)

Real part of the quantum geometric tensor per site of the state prepared by `arrU` from `ϕ0`, in the coordinates of
`tangent_coords`. It is the Hessian of -log(overlap per site) with the state itself as target, computed
column by column from central differences of the gradient: 32 gradients per gate.
"""
function geometric_tensor(arrU; trunc, maxranks, ϕ0, step = 1e-4)
    ϕ = apply_brickwork(arrU, ϕ0; trunc, maxranks)
    n = 16 * length(arrU)
    G = zeros(n, n)
    for k in 1:n
        X = tangent_vector(arrU, [Float64(i == k) for i in 1:n])
        column(s) = (U = retract(arrU, X, s)[1]; tangent_coords(U, cost_and_gradient(ϕ, U; trunc, maxranks, ϕ0)[2]))
        G[:, k] = (column(step) - column(-step)) / (2step)
    end
    return Symmetric((G + G') / 2)
end

"""
    optimize_prec(ψ::iMPS, arrU; maxrank, ϕ0 = zero_imps(length(ψ)), ...) -> NamedTuple

Plain L-BFGS until |g| < `switch` (at most `plain_maxiter` iterations), then L-BFGS preconditioned with
(G + `damping` λmax)^-1, with G rebuilt every `refresh` iterations. Converged when |g| < `gradtol` and the
decrease still expected from the quadratic model, g'G^-1g/2, is below `decrease_tol` times the cost.
Gives up after `stall` refreshes in a row in which the cost improves by less than 1e-6 of itself, after
`maxrefresh`, or after `maxtime` seconds. Ranks are raised at degenerate cuts as in `invert_maxrank`.
"""
function optimize_prec(ψ::iMPS, arrU; maxrank, ϕ0 = zero_imps(length(ψ)), atol = 1e-10, ranks = fill(maxrank, length(arrU)),
                       gradtol = 1e-8, m = 20, switch = 1e-5, plain_maxiter = 5000, refresh = 100, maxrefresh = typemax(Int),
                       stall = 3, damping = 1e-4, decrease_tol = 1e-3, maxtime = Inf, rankcap = 100, degen_score = 1e-6,
                       degen_gap = 1e-2)
    t0 = Base.time()
    trunc, ranks = (maxrank = maxrank, atol = atol), copy(ranks)
    x, hist, ncalls, warned = Vector{Matrix{ComplexF64}}(arrU), Float64[], Ref(0), Set{Int}()
    fg = U -> (ncalls[] += 1; cost_and_gradient(ψ, U; trunc, maxranks = ranks, ϕ0))
    record = (x, f, g, i) -> (push!(hist, f, sqrt(inner(x, g, g))); (x, f, g))
    lbfgs(x, maxiter, gtol; kw...) = optimize(fg, x, LBFGS(m; maxiter, gradtol = gtol, verbosity = 0);
        retract = retract, transport! = transport!, isometrictransport = true, inner = inner, finalize! = record, kw...)[1:3]
    function raise_ranks!(x)
        raises = find_rank_raises(x, ϕ0, trunc, ranks; score = degen_score, gap = degen_gap, rankcap, warned)
        for (i, q) in raises; ranks[i] = q; end
        return !isempty(raises)
    end

    raise_ranks!(x)
    x, f, g = lbfgs(x, plain_maxiter, max(switch, gradtol))
    nplain, converged, expected, nstall, nref = length(hist) ÷ 2, false, Inf, 0, 0
    while nref < maxrefresh && nstall < stall && Base.time() - t0 < maxtime
        raise_ranks!(x) && ((f, g) = fg(x))
        E = eigen(geometric_tensor(x; trunc, maxranks = ranks, ϕ0))
        ncalls[] += 2 * length(E.values)
        c, λmax = E.vectors' * tangent_coords(x, g), E.values[end]
        expected = sum(c[k]^2 / E.values[k] for k in eachindex(c) if E.values[k] > 1e-8 * λmax) / 2
        converged = norm(g) < gradtol && expected < decrease_tol * abs(f)
        converged && break
        w = 1 ./ (max.(E.values, 0) .+ damping * λmax)
        fold = f
        x, f, g = lbfgs(x, refresh, gradtol / 100;
                        precondition = (x, ξ) -> tangent_vector(x, E.vectors * (w .* (E.vectors' * tangent_coords(x, ξ)))))
        nstall = fold - f > 1e-6 * abs(fold) ? 0 : nstall + 1
        nref += 1
    end
    return (arrU = x, gradmin = g, cost = f, gradnorm = norm(g), expected = expected, converged = converged, ranks = ranks,
            maxrank = maxrank, normgradhistory = permutedims(reshape(hist, 2, :)), nplain = nplain, nrefresh = nref,
            numfg = ncalls[], time = Base.time() - t0)
end

"Cost per site of `arrU` acting on `ϕ0`, cut at `maxrank` in every layer, to check a truncation."
cost_at_rank(ψ::iMPS, arrU, maxrank; atol = 1e-13, ϕ0 = zero_imps(length(ψ))) =
    logoverlap(ψ, apply_brickwork(arrU, ϕ0; trunc = (maxrank = maxrank, atol = atol)))

"Move every gate by a random tangent vector of size `σ`."
perturb(arrU, σ) = [perturb_gate(UnitaryGates, U, σ) for U in arrU]

"""
A random start at the depth after `arrU`, for a cell with `nlayer` gates per layer:
- `:new`  one more layer, at distance ~`σ` from the identity
- `:all`  the same, with all the other gates moved by ~`σ` too
- `:haar` one more layer of random unitaries
"""
function random_start(arrU, kind::Symbol; σ = 0.1, nlayer = 1)
    id = [Matrix{ComplexF64}(I, 4, 4) for _ in 1:nlayer]
    kind === :new  && return vcat(arrU, perturb(id, σ))
    kind === :all  && return perturb(vcat(arrU, id), σ)
    kind === :haar && return vcat(arrU, [Matrix{ComplexF64}(random_unitary(4)) for _ in 1:nlayer])
    error("unknown kind of start :$kind")
end

"""
    optimize_start(ψ, arrU, maxrank; rank_tol = 1e-2, rank_step = 12, rank_max = 84, kw...)

`optimize_prec`, then the cost is computed again at twice the rank: if it changes by more than `rank_tol` of
itself the optimization goes on at a rank higher by `rank_step`.
"""
function optimize_start(ψ::iMPS, arrU, maxrank; rank_tol = 1e-2, rank_step = 12, rank_max = 84, kw...)
    r = optimize_prec(ψ, arrU; maxrank, kw...)
    ϕ0 = get(kw, :ϕ0, zero_imps(length(ψ)))
    while true
        exact = cost_at_rank(ψ, r.arrU, 2r.maxrank; ϕ0)
        (abs(exact - r.cost) <= rank_tol * abs(exact) || r.maxrank >= rank_max) && return merge(r, (cost_2chi = exact,))
        q = optimize_prec(ψ, r.arrU; maxrank = r.maxrank + rank_step, kw...)
        r = merge(q, (normgradhistory = vcat(r.normgradhistory, q.normgradhistory), numfg = r.numfg + q.numfg, time = r.time + q.time))
    end
end
