# =====================================================================
#  iinversion_lib.jl — sequential inversion of infinite MPS, the counterpart of the
#  sequential part of inversion_lib.jl (which it includes and does not change)
#
#  One gate per layer, so arrU has length tau. Costs and errors are PER SITE:
#      cost = -log(overlap per site),   err = 1 - exp(-cost)
#  to be compared with -log(1 - err)/N of a chain of N sites.
#
#  The files are those of the finite case with N = 0 (N0_T5.jld2, N0_depths.csv, ...), so every
#  helper that takes a path and N works here too, e.g. edit_ongoing_simulation!(path, 0; m = 10)
#  or parallel_status(path, 0). One directory per state and settings.
# =====================================================================

include("inversion_lib.jl")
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

function write_imps(path::String, ψ::iMPS)
    h5open(path, "w") do f
        f["A"] = ψ.A; f["B"] = ψ.B; f["LambdaA"] = ψ.ΛA; f["LambdaB"] = ψ.ΛB
    end
end

"""
Read an infinite MPS. Only the datasets `A` and `B` (left bond, site, right bond) are needed: if the
Schmidt values are not there, the tensors can be in any gauge and are brought to canonical form.
"""
function read_imps(path::String)
    h5open(path, "r") do f
        A, B = read(f, "A"), read(f, "B")
        haskey(f, "LambdaA") && haskey(f, "LambdaB") || return iMPS(A, B)
        return iMPS(A, B, read(f, "LambdaA"), read(f, "LambdaB"))
    end
end


### INVERSION

"""
    invert_maxrank(ψ::iMPS, tau, pathname; resuming = false, err_reltol = nothing, sequential = true)

`invert_maxrank` for an infinite MPS: same files, instructions, stopping criteria, checkpoints,
snapshots and rank raises at degenerate cuts as the finite one, with cost and error per site.
"""
function invert_maxrank(ψ::iMPS, tau::Int, pathname::String; resuming = false, err_reltol = nothing,
                        sequential = true)

    N = NINF
    base = pathname*"N$(N)_T$(tau)"
    plainpath = base*"_instructions.jld2"
    ckptpath  = base*"_checkpoint_instructions.jld2"
    instr = load_locked(resuming ? ckptpath : plainpath)
    err_reltol = something(err_reltol, instr.err_reltol)
    isnothing(instr.maxrank) && (instr.maxrank = maximum(size(ψ.A)))
    maxrank = instr.maxrank

    zeroψ = zero_imps()
    trunc = (maxrank=maxrank, atol=instr.atol)
    ranks = gate_ranks(instr, tau)

    savefile = load_locked(base*".jld2")
    arrU0 = isnothing(savefile.arrU) ? [Matrix{ComplexF64}(random_unitary(4)) for _ in 1:tau] :
                                       Vector{Matrix{ComplexF64}}(savefile.arrU)
    length(arrU0) == tau || error("$(base).jld2 holds $(length(arrU0)) gates, expected $tau")
    total_nghist::Matrix{Float64} = savefile.normgradhistory
    total_time_prior::Float64 = get(savefile, :time, 0.0)
    n_prior = size(total_nghist, 1)          # iterations done before this call (snapshot numbering)

    cost_function = arrU -> begin
        A, B, _, _ = apply_brickwork(arrU, zeroψ.A, zeroψ.B, zeroψ.ΛA, zeroψ.ΛB; trunc=trunc, maxranks=ranks)
        return logoverlap(ψ.A, ψ.B, A, B)
    end
    fg = arrU -> begin
        func, grad = withgradient(cost_function, arrU)
        return func, project(arrU, grad[1])
    end

    # (overlap of the normalized state, norm lost in the truncations): the sum is the cost
    function overlap_costs(arrU)
        ϕ = apply_brickwork(arrU, zeroψ; trunc=trunc, maxranks=ranks)
        lost = lognorm(ϕ)
        return (logoverlap(ψ, ϕ) - lost, lost)
    end

    normgradvec = Float64[]
    t_start = Base.time()

    # save x as the checkpoint the next resume starts from, with instructions `ck_instr`
    function write_checkpoint(x, f, g, numiter, ck_instr)
        overlap_cost = overlap_costs(x)
        err = -expm1(-sum(overlap_cost))
        hist = permutedims(reshape(copy(normgradvec), 2, :))
        ckpt = (N=N, tau=tau, arrU=x, gradmin=g, gradnorm=sqrt(inner(x, g, g)),
                normgradhistory=vcat(total_nghist, hist), cost=f, overlap_cost=overlap_cost, err=err,
                time=total_time_prior + (Base.time() - t_start), converged=false, finished=false)
        save_locked(base*".jld2", ckpt)

        ck_instr = copy(ck_instr)
        ck_instr.maxiter = max(ck_instr.maxiter - numiter, 1)
        save_locked(ckptpath, ck_instr)
        return err
    end

    # --- rank raises: the gates whose cut splits a near-degenerate pair (see find_rank_raises) ---
    degen_warned = Set{Int}()
    function check_ranks(x)
        instr.degen_check > 0 || return nothing
        raises = find_rank_raises(x, zeroψ, trunc, ranks; score = instr.degen_score,
                                  gap = instr.degen_gap, rankcap = instr.rankcap, warned = degen_warned)
        isempty(raises) && return nothing
        new_ranks = copy(ranks)
        for (i, q) in raises; new_ranks[i] = q; end
        # the plain instructions too, the next depth and a restart read those
        plain = copy(load_locked(plainpath)); plain.gate_maxranks = new_ranks
        save_locked(plainpath, plain)
        return sort!(collect(keys(raises))), new_ranks
    end

    # save this point with the new ranks and leave: the caller resumes from it
    function raise_and_restart(x, f, g, numiter, (gates, new_ranks))
        new_instr = copy(instr); new_instr.gate_maxranks = new_ranks
        err = write_checkpoint(x, f, g, numiter, new_instr)
        throw(RankRaise(N, tau, numiter, gates, ranks[gates], new_ranks[gates], err, sqrt(inner(x, g, g))))
    end

    # at the start of a depth the circuit inherited from the previous one may already have such cuts
    if !resuming
        res = check_ranks(arrU0)
        if !isnothing(res)
            gates, new_ranks = res
            note = "start of depth: gate ranks " * join(["$i:$(ranks[i])->$(new_ranks[i])" for i in gates], " ")
            ranks .= new_ranks                        # in place: the cost closures see the new ranks
            instr.gate_maxranks = copy(new_ranks)
            log_depth_event(pathname, N; tau, event = "rank_raise", maxrank, atol = instr.atol, niter = 0, err = NaN, gradnorm = NaN, note)
            @info "infinite tau=$tau: $note"
        end
    end

    # === value-based (windowed) convergence settings, as in the finite case ===
    n_conv         = 1000
    err_floor_atol = 1e-13
    converged_by_value = Ref(false)
    last_val           = Ref(NaN)
    n_stall    = 100
    stall_atol = 1e-14

    function checkpoint_finalize!(x, f, g, numiter)
        gnorm = sqrt(inner(x, g, g))
        push!(normgradvec, f)
        push!(normgradvec, gnorm)

        # before the stall block, so that a value-converged run is not flagged as stuck
        if err_reltol > 0 && numiter % n_conv == 0
            Δ = last_val[] - f                                  # NaN the first time: no test is true
            if abs(Δ) < err_floor_atol || (Δ ≥ 0 && Δ / abs(f) < err_reltol)
                converged_by_value[] = true
            end
            last_val[] = f
        end

        if numiter % n_stall == 0 && length(normgradvec) ÷ 2 >= n_stall
            recent_gnorms = @view normgradvec[end - 2*n_stall + 2 : 2 : end]
            spread = maximum(recent_gnorms) - minimum(recent_gnorms)
            if spread <= stall_atol && !(gnorm <= instr.gradtol || converged_by_value[])
                save_locked(base*"_gradbreak.jld2", (N=N, tau=tau, niter=numiter, gradnorm=gnorm, arrU=x, cost=f,
                                                     spread=spread, n_stall=n_stall, stall_atol=stall_atol))
                throw(GradientFreeze(N, tau, numiter, gnorm, spread, n_stall, maxrank))
            end
        end

        itg = n_prior + numiter
        if instr.n_snapshot > 0 && itg % instr.n_snapshot == 0
            save_locked(base*"_snap_it$(itg).jld2",
                        (N=N, tau=tau, iter=itg, arrU=x, cost=f, err=-expm1(-f), gradnorm=gnorm,
                         time=total_time_prior + (Base.time() - t_start)))
        end

        if numiter % instr.n_checkpoint == 0
            err = write_checkpoint(x, f, g, numiter, instr)
            @info "checkpoint: infinite tau=$tau iter=$numiter gradnorm=$gnorm err per site=$err"
        end

        if numiter > 0 && instr.degen_check > 0 && numiter % instr.degen_check == 0
            res = check_ranks(x)
            isnothing(res) || raise_and_restart(x, f, g, numiter, res)
        end
        return x, f, g
    end

    hasconverged = (x, f, g, normg) -> (converged_by_value[] || normg < instr.gradtol)

    @show tau

    algorithm = LBFGS(instr.m; maxiter = instr.maxiter, gradtol = instr.gradtol, verbosity = 2)
    elapsed = @elapsed arrUmin, fmin, gradmin, numfg, normgradhistory =
        optimize(fg, arrU0, algorithm;
                retract = retract, transport! = transport!,
                isometrictransport = true, inner = inner,
                finalize! = checkpoint_finalize!,
                hasconverged = hasconverged)

    final_gnorm = isempty(normgradhistory) ? sqrt(inner(arrUmin, gradmin, gradmin)) : normgradhistory[end, 2]
    converged = converged_by_value[] || (final_gnorm <= instr.gradtol)

    # L-BFGS stopped without converging, typically at a kink of the truncated cost: look for degenerate
    # cuts before calling the depth finished. Every raise increases ranks up to rankcap, so this ends.
    if !converged
        res = check_ranks(arrUmin)
        if !isnothing(res)
            @info "infinite tau=$tau: L-BFGS stopped unconverged (|g| = $final_gnorm); degenerate cuts found, raising ranks"
            raise_and_restart(arrUmin, fmin, gradmin, length(normgradvec) ÷ 2, res)
        end
    end

    overlap_cost = overlap_costs(arrUmin)
    err = -expm1(-sum(overlap_cost))
    finished = true
    @show err, converged, finished

    save_locked(base*".jld2",
                (N=N, tau=tau, arrU=arrUmin, gradmin=gradmin, gradnorm=final_gnorm, numfg=numfg,
                 normgradhistory=vcat(total_nghist, normgradhistory), cost=fmin, overlap_cost=overlap_cost, err=err,
                 converged=converged, finished=finished, time=total_time_prior + elapsed))

    if sequential
        new_instr = copy(instr)
        resuming && isfile(plainpath) && (new_instr.maxiter = load_locked(plainpath).maxiter)
        save_locked(pathname*"N$(N)_T$(tau+1)_instructions.jld2", new_instr)
    end
    return
end


### SEQUENTIAL RUNS

"A gate at distance ~0.01 from the identity."
near_identity() = retract(Matrix{ComplexF64}(I, 4, 4), skew(randn(ComplexF64, 4, 4)), 0.01)[1]

"""
The depth-1 warm start: the gate preparing the product state given by the largest Schmidt value
on every bond of `ψ`, with the same noise (0.01) as in the finite case.
"""
function warm_start_layer(ψ::iMPS)
    a, b = ψ.A[1, :, 1], ψ.B[1, :, 1]
    min(norm(a), norm(b)) > 1e-6 || return [Matrix{ComplexF64}(random_unitary(4))]
    gate1(v) = (v = v / norm(v); [v[1] -conj(v[2]); v[2] conj(v[1])])     # sends |0> to v
    return [near_identity() * kron(gate1(b), gate1(a))]                   # the left site is the fast index
end

function prepare_start(ψ::iMPS, pathname::String; kwargs...)
    save_locked(pathname*"N$(NINF)_T1_instructions.jld2", InversionInstructions(; kwargs...))
    save_locked(pathname*"N$(NINF)_T1.jld2", fresh_depth(1, warm_start_layer(ψ)))
end

fresh_depth(tau, arrU) = (N=NINF, tau=tau, arrU=arrU, gradnorm=Inf, numfg=0,
                          normgradhistory=Matrix{Float64}(undef, 0, 2), time=0.0, converged=false, finished=false)

"""
    continue_inversion(ψ::iMPS, maxtau, pathname, invertFunction; adapt = nothing)

As in the finite case: start the next depth or resume the current one, resume after a rank raise,
and with `adapt = (step, max)` raise maxrank after a gradient freeze. Returns `:done` at `maxtau`.
"""
function continue_inversion(ψ::iMPS, maxtau::Int, pathname::String, invertFunction::Function; adapt = nothing)
    N = NINF
    taus = [parse(Int, m.captures[1]) for f in readdir(pathname)
            for m in [match(Regex("^N$(N)_T(\\d+)\\.jld2\$"), f)] if !isnothing(m)]
    isempty(taus) && error("No saved checkpoint files found in $pathname for an infinite MPS")
    tau = maximum(taus)
    result = load_locked(pathname*"N$(N)_T$(tau).jld2")
    resuming = false

    if result.finished
        if tau >= maxtau
            @info "Required maxtau already reached for this state"
            return :done
        end
        @info "Depth $tau finished (converged=$(result.converged)). Adding a layer, continuing at depth $(tau+1)."
        tau += 1
        save_locked(pathname*"N$(N)_T$(tau).jld2", fresh_depth(tau, vcat(result.arrU, [near_identity()])))
    else
        resuming = !isinf(result.gradnorm)
        resuming && @info "Depth $tau interrupted mid-solve (gradnorm=$(result.gradnorm)). Resuming."
    end

    try
        invertFunction(ψ, tau, pathname; resuming = resuming)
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
                    niter = size(done.normgradhistory, 1), err = done.err, gradnorm = done.gradnorm, time = done.time,
                    note = "converged=$(done.converged) err_reltol=$(instr.err_reltol)")
    return :continue
end


### PRECONDITIONED L-BFGS AND MULTI-START
#
# With one gate per layer the circuit has 16τ parameters, so the geometric tensor G of the state can be
# built and diagonalized. Close to the target G is the Hessian of the cost, and L-BFGS with (G + μ)^-1 as
# first guess of the inverse Hessian needs a few hundred iterations instead of many thousands. Far from it
# G is not the Hessian (which has negative directions), so the start is plain L-BFGS.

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

"The 16τ real coordinates of the tangent vector `X` at `arrU`, and the way back."
tangent_coords(arrU, X) = [real(dot(b, U' * x)) for (U, x) in zip(arrU, X) for b in SKEW_BASIS]
tangent_vector(arrU, v) = [arrU[t] * sum(v[16(t-1)+a] * SKEW_BASIS[a] for a in 1:16) for t in eachindex(arrU)]

"Cost per site and its Riemannian gradient for the target `ψ`."
function cost_and_gradient(ψ::iMPS, arrU; trunc, maxranks)
    z = zero_imps()
    f, g = withgradient(arrU) do U
        A, B, _, _ = apply_brickwork(U, z.A, z.B, z.ΛA, z.ΛB; trunc, maxranks)
        logoverlap(ψ.A, ψ.B, A, B)
    end
    return f, project(arrU, g[1])
end

"""
    geometric_tensor(arrU; trunc, maxranks, step = 1e-4)

Real part of the quantum geometric tensor per site of the state prepared by `arrU`, in the coordinates of
`tangent_coords`. It is the Hessian of -log(overlap per site) with the state itself as target, computed
column by column from central differences of the gradient: 32τ gradients.
"""
function geometric_tensor(arrU; trunc, maxranks, step = 1e-4)
    ϕ = apply_brickwork(arrU, zero_imps(); trunc, maxranks)
    n = 16 * length(arrU)
    G = zeros(n, n)
    for k in 1:n
        X = tangent_vector(arrU, [Float64(i == k) for i in 1:n])
        column(s) = (U = retract(arrU, X, s)[1]; tangent_coords(U, cost_and_gradient(ϕ, U; trunc, maxranks)[2]))
        G[:, k] = (column(step) - column(-step)) / (2step)
    end
    return Symmetric((G + G') / 2)
end

"""
    optimize_prec(ψ::iMPS, arrU; maxrank, ...) -> NamedTuple

Plain L-BFGS until |g| < `switch` (at most `plain_maxiter` iterations), then L-BFGS preconditioned with
(G + `damping` λmax)^-1, with G rebuilt every `refresh` iterations. Converged when |g| < `gradtol` and the
decrease still expected from the quadratic model, g'G^-1g/2, is below `decrease_tol` times the cost.
Gives up after `stall` refreshes in a row in which the cost improves by less than 1e-6 of itself, after
`maxrefresh`, or after `maxtime` seconds. Ranks are raised at degenerate cuts as in `invert_maxrank`.
"""
function optimize_prec(ψ::iMPS, arrU; maxrank, atol = 1e-10, ranks = fill(maxrank, length(arrU)), gradtol = 1e-8,
                       m = 20, switch = 1e-5, plain_maxiter = 5000, refresh = 100, maxrefresh = typemax(Int), stall = 3,
                       damping = 1e-4, decrease_tol = 1e-3, maxtime = Inf, rankcap = 100, degen_score = 1e-6, degen_gap = 1e-2)
    t0 = Base.time()
    trunc, ranks = (maxrank = maxrank, atol = atol), copy(ranks)
    x, hist, ncalls, warned = Vector{Matrix{ComplexF64}}(arrU), Float64[], Ref(0), Set{Int}()
    fg = U -> (ncalls[] += 1; cost_and_gradient(ψ, U; trunc, maxranks = ranks))
    record = (x, f, g, i) -> (push!(hist, f, sqrt(inner(x, g, g))); (x, f, g))
    lbfgs(x, maxiter, gtol; kw...) = optimize(fg, x, LBFGS(m; maxiter, gradtol = gtol, verbosity = 0);
        retract = retract, transport! = transport!, isometrictransport = true, inner = inner, finalize! = record, kw...)[1:3]
    function raise_ranks!(x)
        raises = find_rank_raises(x, zero_imps(), trunc, ranks; score = degen_score, gap = degen_gap, rankcap, warned)
        for (i, q) in raises; ranks[i] = q; end
        return !isempty(raises)
    end

    raise_ranks!(x)
    x, f, g = lbfgs(x, plain_maxiter, max(switch, gradtol))
    nplain, converged, expected, nstall, nref = length(hist) ÷ 2, false, Inf, 0, 0
    while nref < maxrefresh && nstall < stall && Base.time() - t0 < maxtime
        raise_ranks!(x) && ((f, g) = fg(x))
        E = eigen(geometric_tensor(x; trunc, maxranks = ranks))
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

"Cost per site of `arrU` cut at `maxrank` in every layer, to check a truncation."
cost_at_rank(ψ::iMPS, arrU, maxrank; atol = 1e-13) =
    logoverlap(ψ, apply_brickwork(arrU, zero_imps(); trunc = (maxrank = maxrank, atol = atol)))

"Move every gate by a random tangent vector of size `σ`."
perturb(arrU, σ) = [retract(U, U * skew(randn(ComplexF64, 4, 4)), Float64(σ))[1] for U in arrU]

"""
A random start at the depth after `arrU`:
- `:new`  one more layer, at distance ~`σ` from the identity
- `:all`  the same, with all the other gates moved by ~`σ` too
- `:haar` one more layer, a random unitary
"""
function random_start(arrU, kind::Symbol; σ = 0.1)
    id = [Matrix{ComplexF64}(I, 4, 4)]
    kind === :new  && return vcat(arrU, perturb(id, σ))
    kind === :all  && return perturb(vcat(arrU, id), σ)
    kind === :haar && return vcat(arrU, [Matrix{ComplexF64}(random_unitary(4))])
    error("unknown kind of start :$kind")
end

"""
    optimize_start(ψ, arrU, maxrank; rank_tol = 1e-2, rank_step = 12, rank_max = 84, kw...)

`optimize_prec`, then the cost is computed again at twice the rank: if it changes by more than `rank_tol` of
itself the optimization goes on at a rank higher by `rank_step`.
"""
function optimize_start(ψ::iMPS, arrU, maxrank; rank_tol = 1e-2, rank_step = 12, rank_max = 84, kw...)
    r = optimize_prec(ψ, arrU; maxrank, kw...)
    while true
        exact = cost_at_rank(ψ, r.arrU, 2r.maxrank)
        (abs(exact - r.cost) <= rank_tol * abs(exact) || r.maxrank >= rank_max) && return merge(r, (cost_2chi = exact,))
        q = optimize_prec(ψ, r.arrU; maxrank = r.maxrank + rank_step, kw...)
        r = merge(q, (normgradhistory = vcat(r.normgradhistory, q.normgradhistory), numfg = r.numfg + q.numfg, time = r.time + q.time))
    end
end
