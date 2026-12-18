# =====================================================================
#  idriver.jl — driver.jl / driver_mac.jl for infinite MPS: sequential runs
#  (depth by depth), one worker process per state, on this Mac or on the cluster.
#      julia idriver.jl corr              # correlated states, all the ξ
#      julia idriver.jl xi4
#      julia idriver.jl corr,xi4          # both, one pool
#      julia idriver.jl corr -smt         # cluster only: also use the hyperthreads
#  jobs: test, corr, xi4, h5 (see JOBS below)
#  Interrupted runs resume from their last checkpoint when started again.
#  Costs and errors are per site (see iinversion_lib.jl).
# =====================================================================

const ONMAC    = Sys.isapple()
const DATA     = ONMAC ? normpath(@__DIR__, "..", "mpsData", "data", "infinite") * "/" :
                         "/home/PERSONALE/riccardo.cioli3/MyProject/Data/infinite/"
const MAXTAU   = 30            # default depth limit, a task can set its own `maxtau`
const PREPARE  = :auto         # :auto = only tasks whose outdir has no N0_T*.jld2 yet
                               # true   = always (overwrites T1 but NOT deeper files!)
                               # false  = never, resume only
const ADAPT    = (step = 1, max = 100)   # on a gradient freeze raise maxrank by `step`, up to `max`
const BLAS_NT  = 1             # BLAS threads per worker; :auto = share out spare cores
const USE_MKL  = !ONMAC        # false = OpenBLAS

using HDF5                     # h5_tasks reads the targets while the task list is built

# ---------------------------------------------------------------- task lists
# One NamedTuple per inversion:
#   label    for the log
#   outdir   where the inversion files go: one directory per state and settings
#   h5       the state: read if the file exists (see read_imps), otherwise built
#            from `make` and written there
#   make     nothing (h5 must already exist) or (:corr, xi)
#   prepare  kwargs for prepare_start
#   adapt, maxtau   optional, override ADAPT and MAXTAU

# settings of the sequential finite runs (SEQ100_PREPARE in driver.jl), except gradtol: the gradient of
# the cost per site is ~sqrt(2N) times smaller than that of the total cost of N sites
const SEQ_PREPARE = (m = 20, atol = 1e-10, maxiter = 10_000_000, gradtol = 1e-10, err_reltol = 1e-3)

corr_task(xi, chi; kw...) =
    (; label = "infinite corr xi=$xi chi=$chi", outdir = DATA * "corrMPS/xi$(xi)/seq_chi$chi/",
       h5 = DATA * "corrMPS/xi$(xi)/imps.h5", make = (:corr, xi), prepare = (; maxrank = chi, SEQ_PREPARE...), kw...)

corr_tasks() = [corr_task(xi, 20) for xi in [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]]
xi4_tasks()  = [corr_task(4.0, chi) for chi in [10, 20, 40]]

# a quick run to see that everything works
test_tasks() = [(; corr_task(xi, 20; maxtau = 4)..., outdir = DATA * "test/xi$(xi)/", h5 = DATA * "test/xi$(xi)/imps.h5")
                for xi in [1.0, 4.0]]

# any other state, from an h5 file with the tensors A and B of the cell and optionally `maxrank`
# (20 if it is not there). make_itargets.jl writes the Ising and XXZ ground states there
function h5_tasks()
    path = DATA * "states/"
    map(filter(endswith(".h5"), isdir(path) ? readdir(path) : String[])) do f
        chi = h5open(io -> haskey(io, "maxrank") ? read(io, "maxrank") : 20, path * f, "r")
        (label = "infinite $f chi=$chi", outdir = path * first(splitext(f)) * "/seq_chi$chi/", h5 = path * f,
         make = nothing, prepare = (; maxrank = chi, SEQ_PREPARE...))
    end
end

const JOBS = Dict("test" => test_tasks, "corr" => corr_tasks, "xi4" => xi4_tasks, "h5" => h5_tasks)

# ---------------------------------------------------------------- setup

# Resolved HERE, on the master (@__DIR__ inside @everywhere would expand on
# the workers, where there is no source file).
const LIBPATH   = joinpath(@__DIR__, "iinversion_lib.jl")
const SETUPPATH = joinpath(@__DIR__, ONMAC ? "cluster_setup_mac.jl" : "cluster_setup.jl")

const SMT = "-smt" in ARGS
jobnames = split(get(filter(a -> !startswith(a, "-"), ARGS), 1, "corr"), ',')
for j in jobnames
    haskey(JOBS, j) || error("unknown job \"$j\", choose from $(join(keys(JOBS), ", "))")
end
tasks = reduce(vcat, [JOBS[j]() for j in jobnames])
isempty(tasks) && error("no tasks in $(join(jobnames, ","))")
allunique(t.outdir for t in tasks) || error("two tasks share the same outdir: their files would overwrite each other")

foreach(t -> mkpath(t.outdir), tasks)

include(SETUPPATH)
ONMAC && keep_awake()

# Load the stack on the master first, so the workers find the precompile cache built.
USE_MKL && using MKL
using LinearAlgebra, OptimKit, Zygote, JLD2, HDF5

node = detect_node()
plan = ONMAC ? plan_workers(node, length(tasks); blas_threads = BLAS_NT) :
               plan_workers(node, length(tasks); blas_threads = BLAS_NT, use_mkl = USE_MKL, use_smt = SMT)
print_report(node, plan)
@info "jobs $(join(jobnames, ",")): $(length(tasks)) tasks"
start_workers(plan)

@everywhere begin
    $USE_MKL && using MKL
    using LinearAlgebra, OptimKit, Zygote, JLD2, HDF5
    include($SETUPPATH)
    include($LIBPATH)
    configure_worker($(plan.blas_threads))
end
report_workers()

# ---------------------------------------------------------------- work

@everywhere function load_or_make_imps(t)
    isfile(t.h5) && return read_imps(t.h5)
    t.make === nothing && error("$(t.h5) does not exist and task \"$(t.label)\" has no recipe to build it")
    t.make[1] === :corr || error("unknown recipe $(t.make)")
    # several tasks can share a state: write it aside and move it, so nobody reads half a file
    psi = correlated_imps_xi(t.make[2])
    tmp = t.h5 * ".$(myid()).tmp"
    write_imps(tmp, psi)
    mv(tmp, t.h5; force = true)
    return psi
end

@everywhere has_checkpoints(t) = any(f -> occursin(r"^N0_T\d+\.jld2$", f), readdir(t.outdir))

@everywhere function run_task(t, maxtau::Int, prepare, adapt)
    psi = load_or_make_imps(t)
    if prepare === true || (prepare === :auto && !has_checkpoints(t))
        prepare_start(psi, t.outdir; t.prepare...)
    end
    s = @elapsed while continue_inversion(psi, maxtau, t.outdir, invert_maxrank; adapt) != :done
    end
    return s
end

# Captured as locals, so the closure ships their values (see driver.jl).
results = let maxtau = MAXTAU, prepare = PREPARE, adapt = ADAPT
    pmap(tasks; on_error = identity) do t
        run_task(t, get(t, :maxtau, maxtau), prepare, get(t, :adapt, adapt))
    end
end

for (t, r) in zip(tasks, results)
    r isa Exception ? @error("$(t.label) failed", exception = r) :
                      @info "$(t.label) finished in $(round(r/3600, digits=2)) h"
end
