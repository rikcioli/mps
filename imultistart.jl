# =====================================================================
#  imultistart.jl — sequential inversion of an infinite MPS with several random starts per depth,
#  preconditioned L-BFGS (optimize_prec in iinversion_lib.jl), one worker per start
#      julia imultistart.jl xxz_Jz2.5 30        # target in DATA/states/<name>.h5, depths up to 30
#      julia imultistart.jl xxz_Jz2.5 8 wide    # 64 starts from 4 parents at every depth, in multistart_wide/
#      julia imultistart.jl xxz_Jz2.5 30 seed3  # in multistart_seed3/, going on from the circuits given there:
#                                               # files given_T<tau>.jld2 (arrU, cost, maxrank, ...) count as starts of depth tau,
#                                               # and the run begins at the first of them
#  Writes in states/<name>/multistart/: N0_T<tau>.jld2 (the best start, readable by the rest of the library),
#  N0_T<tau>_starts.jld2 (all of them) and starts.csv. Started again, it goes on from the last depth saved.
#
#  Each depth starts from the two best distinct minima of the previous one, because the lowest minimum at one
#  depth does not always lead to the lowest at the next.
# =====================================================================
const NAME, MAXTAU = ARGS[1], parse(Int, ARGS[2])
const DATA = Sys.isapple() ? normpath(@__DIR__, "..", "mpsData", "data", "infinite") * "/" :
                             "/home/PERSONALE/riccardo.cioli3/MyProject/Data/infinite/"
const TAG  = get(ARGS, 3, "")
const WIDE = TAG == "wide"
const OUT  = DATA * "states/$NAME/multistart$(isempty(TAG) ? "" : "_" * TAG)/"
const SETTINGS = (gradtol = 1e-8, m = 20, atol = 1e-10)          # no limit on time or iterations

# (parent, kind): 4 starts per depth, more while a depth takes a few minutes at most
const STARTS      = [(1, :new), (1, :all), (1, :haar), (2, :new)]
const MANY_STARTS = [fill((1, :new), 4); fill((1, :all), 4); fill((1, :haar), 4); fill((2, :new), 2); fill((2, :all), 2)]
const WIDE_STARTS = [(p, k) for k in (:new, :all, :haar) for p in (1, 2, 3, 4) for _ in 1:(k === :haar ? 8 : 4)]
const MANY_UPTO   = 10
const NPARENTS    = WIDE ? 4 : 2

mkpath(OUT)
include(joinpath(@__DIR__, Sys.isapple() ? "cluster_setup_mac.jl" : "cluster_setup.jl"))
Sys.isapple() && keep_awake()
const LIBPATH = joinpath(@__DIR__, "iinversion_lib.jl")
include(LIBPATH)
start_workers(plan_workers(detect_node(), 4; blas_threads = 1))
@everywhere begin
    include($LIBPATH)
    using Random
    BLAS.set_num_threads(1)
end

const ψ = read_imps(DATA * "states/$NAME.h5")
const CHI0 = h5open(f -> haskey(f, "maxrank") ? read(f, "maxrank") : 20, DATA * "states/$NAME.h5", "r")

"The best results with costs that differ by more than 1%."
function distinct_best(rs, n)
    out = similar(rs, 0)
    for r in sort(rs; by = r -> r.cost)
        all(q -> abs(q.cost - r.cost) > 0.01 * q.cost, out) && push!(out, r)
        length(out) == n && break
    end
    return out
end

"The circuit given for depth `tau` in the output folder, as a list of results (empty if there is none)."
function given(tau)
    f = OUT * "given_T$tau.jld2"
    isfile(f) || return []
    none = (gradmin = nothing, expected = NaN, nplain = 0, nrefresh = 0, numfg = 0, normgradhistory = zeros(0, 2), ranks = Int[])
    return [merge(none, load_locked(f), (kind = :given, parent = 0, seed = 0))]
end

function run_depth(tau, parents)
    tau > 1 && isempty(parents) && return given(tau)
    starts = tau == 1 ? fill((1, :warm), 4) : WIDE ? WIDE_STARTS : tau <= MANY_UPTO ? MANY_STARTS : STARTS
    jobs = [(p = clamp(p, 1, max(1, length(parents))), kind = k, seed = s) for (s, (p, k)) in enumerate(starts)]
    chi = tau == 1 ? CHI0 : maximum(p.maxrank for p in parents)
    target, settings = ψ, SETTINGS
    rs = pmap(jobs; on_error = identity) do j
        Random.seed!(hash((tau, j.seed)))
        U = tau == 1 ? warm_start_layer(target) : random_start(parents[j.p].arrU, j.kind)
        merge(optimize_start(target, U, chi; settings...), (kind = j.kind, parent = j.p, seed = j.seed, limited = false))
    end
    for r in rs; r isa Exception && @error("tau=$tau: a start failed", exception = r); end
    ok = [r for r in rs if !(r isa Exception) && isfinite(r.cost)]
    isempty(ok) && error("all the starts of depth $tau failed")
    return [identity.(ok); given(tau)]
end

"Is `r` a start stopped by the time limit of the first version of this script?"
was_cut(r) = r.kind !== :given && !r.converged && !haskey(r, :limited)

"Go on with all the starts of depths `taus` stopped by the time limit, lowest cost first; each is saved when it ends."
function continue_cut(taus)
    all = Dict{Int,Vector{Any}}(tau => load_locked(OUT * "N0_T$(tau)_starts.jld2").starts for tau in taus)
    todo = sort([(tau, i) for tau in taus for i in eachindex(all[tau]) if was_cut(all[tau][i])]; by = ((tau, i),) -> all[tau][i].cost)
    isempty(todo) && return
    @info "going on with $(length(todo)) starts"
    target, settings = ψ, SETTINGS
    @sync for w in workers()
        @async while !isempty(todo)
            tau, i = popfirst!(todo)
            r = all[tau][i]
            try
                q = remotecall_fetch((U, chi) -> optimize_start(target, U, chi; settings...), w, r.arrU, r.maxrank)
                all[tau][i] = merge(r, q, (normgradhistory = vcat(r.normgradhistory, q.normgradhistory), nplain = r.nplain + q.nplain,
                                           nrefresh = r.nrefresh + q.nrefresh, numfg = r.numfg + q.numfg, time = r.time + q.time, limited = false))
                println("tau=$tau $(r.kind): $(r.cost) -> $(q.cost) |g|=$(q.gradnorm) converged=$(q.converged) $(round(q.time / 60; digits = 1)) min"); flush(stdout)
                save_depth(tau, all[tau])
            catch e
                println("tau=$tau $(r.kind) failed: ", first(sprint(showerror, e), 500)); flush(stdout)
            end
        end
    end
end

function save_depth(tau, rs)
    isfile(OUT * "starts.csv") && let l = readlines(OUT * "starts.csv")      # the rows of this depth are written again
        write(OUT * "starts.csv", join(filter(x -> !startswith(x, "$tau,"), l), "\n") * "\n")
    end
    b = rs[argmin([r.cost for r in rs])]
    for r in rs
        new = !isfile(OUT * "starts.csv")
        open(OUT * "starts.csv", "a") do io
            new && println(io, "tau,kind,parent,seed,cost,cost_2chi,gradnorm,expected,converged,maxrank,niter,nplain,nrefresh,numfg,time")
            println(io, join((tau, r.kind, r.parent, r.seed, r.cost, r.cost_2chi, r.gradnorm, r.expected, r.converged, r.maxrank,
                              size(r.normgradhistory, 1), r.nplain, r.nrefresh, r.numfg, round(r.time; digits = 1)), ","))
        end
    end
    save_locked(OUT * "N0_T$(tau)_starts.jld2", (starts = rs,))
    save_locked(OUT * "N0_T$tau.jld2", (N = NINF, tau = tau, arrU = b.arrU, gradmin = b.gradmin, gradnorm = b.gradnorm, numfg = b.numfg,
                normgradhistory = b.normgradhistory, cost = b.cost, overlap_cost = (b.cost, 0.0), err = -expm1(-b.cost), ranks = b.ranks,
                maxrank = b.maxrank, converged = b.converged, finished = true, time = b.time))
    log_depth_event(OUT, NINF; tau, event = "finished", maxrank = b.maxrank, atol = SETTINGS.atol, niter = size(b.normgradhistory, 1),
                    err = -expm1(-b.cost), gradnorm = b.gradnorm, time = b.time, note = "converged=$(b.converged) start=$(b.kind)")
    @info "tau=$tau best $(b.cost) ($(b.kind)) at 2chi $(b.cost_2chi)  all: $(round.(sort([r.cost for r in rs]); sigdigits = 4))"
end

function main()
    done(tau) = isfile(OUT * "N0_T$(tau)_starts.jld2") && isfile(OUT * "N0_T$tau.jld2")
    parents = NamedTuple[]
    first_tau = something(findfirst(tau -> isfile(OUT * "given_T$tau.jld2"), 1:MAXTAU), 1)
    continue_cut(filter(done, first_tau:MAXTAU))
    for tau in first_tau:MAXTAU
        if !done(tau)
            t = @elapsed rs = run_depth(tau, parents)
            save_depth(tau, rs)
            @info "tau=$tau took $(round(t / 60; digits = 1)) min"
        else
            rs = load_locked(OUT * "N0_T$(tau)_starts.jld2").starts
        end
        parents = [(arrU = r.arrU, maxrank = r.maxrank) for r in distinct_best(rs, NPARENTS)]
    end
end
main()
