# =====================================================================
#  iedges.jl — put the infinite circuits of imultistart.jl on the finite chains, after optimizing the gates near the ends
#      julia iedges.jl xxz_Jz2.5 xxz/Jz2.5 30      # state name, folder of <N>_mps.h5 in mpsData/cluster/, last depth
#      julia iedges.jl xxz_Jz2.5 xxz/Jz2.5 8 multistart_wide      # circuits of another folder
#  In every layer the k first and k last gates are optimized on N0 = 60 sites with the others fixed, then the same gates
#  are used at every N: -log F = N f + e, with the same edge term e for all N.
#  Writes in states/<name>/multistart/edges/: T<tau>.jld2 and edges.csv. Depths already in it are skipped.
# =====================================================================
const NAME, FOLDER, MAXTAU = ARGS[1], ARGS[2], parse(Int, ARGS[3])
const MPSDATA = normpath(@__DIR__, "..", "mpsData") * "/"
const CIRC = MPSDATA * "data/infinite/states/$NAME/$(get(ARGS, 4, "multistart"))/"
const OUT  = CIRC * "edges/"
const N0, NS = 60, [60, 100, 180, 300]

mkpath(OUT)
include(joinpath(@__DIR__, "cluster_setup_mac.jl"))
keep_awake()
const LIBPATH = joinpath(@__DIR__, "iinversion_lib.jl")
include(LIBPATH)
start_workers(plan_workers(detect_node(), 4; blas_threads = 1))
@everywhere begin
    include($LIBPATH)
    using Random
    BLAS.set_num_threads(1)

    "Number of gates of layer t, the finite circuit made of the infinite gates, and the indices of the k gates at each end."
    ngates(t, N) = isodd(t) ? N ÷ 2 : N ÷ 2 - 1
    tile(U, N) = reduce(vcat, [fill(U[t], ngates(t, N)) for t in eachindex(U)])
    function edge_gates(tau, N, k)
        o, s = 0, Int[]
        for t in 1:tau
            n = ngates(t, N)
            append!(s, [o .+ (1:k); o .+ (n-k+1:n)])
            o += n
        end
        return s
    end
    function read_state(folder, N)
        p = dense(h5open(f -> read(f, "psi", MPS), folder * "$(N)_mps.h5", "r"))
        normalize!(p); orthogonalize!(p, 1)
        return p
    end
    zero_mps(ψ) = (z = MPS(siteinds(ψ), ["0" for _ in 1:length(ψ)]); orthogonalize!(z, 1); z)
    function finite_cost(arr, ψ, z; trunc)
        ϕ, norms = apply_brickwork(arr, z; trunc)
        return -log(abs(sproduct(ψ, ϕ))) - sum(log.(norms))
    end

    function optimize_edges(tau, circ, folder, N0, NS, out; maxiter = 2000)
        r = load_locked(circ * "N0_T$tau.jld2")
        U = Vector{Matrix{ComplexF64}}(r.arrU)
        k = clamp(2 + tau ÷ 3, 3, 12)
        ψ = read_state(folder, N0); z = zero_mps(ψ)
        trunc = (maxrank = r.maxrank, atol = 1e-10)
        idx, arr0 = edge_gates(tau, N0, k), tile(U, N0)
        nit = Ref(0)
        fg = x -> begin
            arr = copy(arr0); arr[idx] = x
            f, g = withgradient(a -> finite_cost(a, ψ, z; trunc), arr)
            return f, project(x, g[1][idx])
        end
        # stop when the cost improves by less than 0.1% over 200 iterations
        last = Ref(Inf); stop = Ref(false)
        fin = (x, f, g, i) -> (nit[] = i; i % 200 == 0 && (stop[] = last[] - f < 1e-3 * f; last[] = f); (x, f, g))
        t = @elapsed x, f, g = optimize(fg, arr0[idx], LBFGS(20; maxiter, gradtol = 1e-9, verbosity = 0); retract = retract,
            transport! = transport!, isometrictransport = true, inner = inner, finalize! = fin,
            hasconverged = (x, f, g, n) -> stop[] || n < 1e-9)[1:3]
        costs = map(NS) do N
            φ = read_state(folder, N); a = tile(U, N); a[edge_gates(tau, N, k)] = x
            finite_cost(a, φ, zero_mps(φ); trunc = (maxrank = r.maxrank + 24, atol = 1e-12))
        end
        save_locked(out * "T$tau.jld2", (tau = tau, k = k, arrU = U, edges = x, f = r.cost, N = NS, costs = costs, niter = nit[], time = t))
        return (tau = tau, k = k, f = r.cost, costs = costs, niter = nit[], gradnorm = norm(g), time = t)
    end
end

const FIN = MPSDATA * "cluster/$FOLDER/"
taus = [t for t in 1:MAXTAU if isfile(CIRC * "N0_T$(t)_starts.jld2") && !isfile(OUT * "T$t.jld2")]
isfile(OUT * "edges.csv") || write(OUT * "edges.csv", "tau,k,f_inf,N,err,edge_term,niter,gradnorm,time\n")
let circ = CIRC, fin = FIN, N0 = N0, NS = NS, out = OUT
    @sync for w in workers()             # one depth at a time per worker, in order, written as soon as it is done
        @async while !isempty(taus)
            tau = popfirst!(taus)
            try
                r = remotecall_fetch(optimize_edges, w, tau, circ, fin, N0, NS, out)
                open(out * "edges.csv", "a") do io
                    for (N, c) in zip(NS, r.costs)
                        println(io, join((tau, r.k, r.f, N, -expm1(-c), c - N * r.f, r.niter, r.gradnorm, round(r.time; digits = 1)), ","))
                    end
                end
                println("tau=$tau done in $(round(r.time / 60; digits = 1)) min"); flush(stdout)
            catch e
                println("tau=$tau failed: ", sprint(showerror, e)[1:min(end, 500)]); flush(stdout)
            end
        end
    end
end
