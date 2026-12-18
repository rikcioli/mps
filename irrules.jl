### FUNCTIONS FOR INFINITE MPS
#
# The infinite counterpart of rrules.jl, for a unit cell of any even number L of sites.
# The state is ...T1 T2 ... TL T1 T2 ... TL..., given by two vectors:
#   Ts[i]   right isometry, array with legs (left bond, site, right bond)
#   Λs[i]   matrix of Schmidt values on the bond on the right of site i (Λs[L] between the cells)
# The tensors are contracted directly: the Λs are not part of the state, they are only the
# weights of the left bond in the SVD (Hastings, arXiv:0903.3253, eqs. 14-19).
#
# Plain arrays and not ITensors, because in a cell of two sites the tensors share both bonds and
# their product would contract both.

isdefined(@__MODULE__, :gate_trunc) || include("rrules.jl")


"Data of one gate needed by the pullback. The pair is L R, with Λ on the left bond of L."
struct IGateTape
    i::Int                      # gate on the sites i and i+1 (L and 1 if i = L)
    U::Matrix{ComplexF64}
    L::Array{ComplexF64,3}
    R::Array{ComplexF64,3}
    Λ::Matrix{ComplexF64}
    LR::Array{ComplexF64,4}     # L*R, before the gate
    C::Matrix{ComplexF64}       # U*L*R, as a matrix (left bond, sL) x (sR, right bond)
    # full SVD of M = Λ*C, kept rank p
    Uf::Matrix{ComplexF64}
    sf::Vector{Float64}
    Vfdg::Matrix{ComplexF64}
    p::Int
end


"Applies the gate `U` to the legs (sL, sR) of `T`, with legs (left bond, sL, sR, right bond)."
function apply_gate(U::AbstractMatrix, T::AbstractArray{<:Number,4})
    χL, dL, dR, χR = size(T)
    T = U * reshape(permutedims(T, (2,3,1,4)), dL*dR, χL*χR)
    return permutedims(reshape(T, dL, dR, χL, χR), (3,1,2,4))
end


"""
Applies the gate `U` to the pair `L`, `R`, with `Λ` the Schmidt values on the left of `L`.

With C = U*L*R and M = Λ*C ≈ W*S*Vdg, the new tensors are R = Vdg and L = C*Vdg', so that
Λ is never inverted, and the new Schmidt values are S/norm(S). Normalizing S does not change
the state: the norm lost in the truncation stays in L.
"""
function igate(U::AbstractMatrix, L::AbstractArray{<:Number,3}, R::AbstractArray{<:Number,3}, Λ::AbstractMatrix;
                                                i=1, trunc=NamedTuple())
    χL, dL, χ = size(L); dR, χR = size(R)[2:3]
    LR = reshape(reshape(L, χL*dL, χ) * reshape(R, χ, dR*χR), χL, dL, dR, χR)
    C = apply_gate(U, LR)
    M = reshape(Λ * reshape(C, χL, :), χL*dL, dR*χR)
    C = reshape(C, χL*dL, dR*χR)

    Uf, Sf, Vfdg = svd_compact(M)
    sf = real.(diagview(Sf))
    p = _keptrank(sf, _as_strategy(trunc))
    p > 0 || error("the truncation discards all the singular values")
    Vdg = Vfdg[1:p, :]
    err = norm(view(sf, (p+1):length(sf)))

    newL = reshape(C * Vdg', χL, dL, p)
    newR = reshape(Vdg, p, dR, χR)
    S = Matrix(Diagonal(sf[1:p] / norm(view(sf, 1:p))))

    return (newL, newR, S, err), IGateTape(i, U, L, R, Λ, LR, C, Uf, sf, Vfdg, p)
end


"""
Pullback of `igate`. Returns ΔU, ΔL, ΔR, ΔΛ.

The kept singular vectors are only defined up to a rotation of the new bond, which cannot
change the state. We fix it by taking dV orthogonal to the kept V, so that the rotation ends
up in S, whose variation is then a full hermitian matrix and not a diagonal one. This is why
ΔS and ΔΛ are full matrices, and why there is no 1/(Sᵢ-Sⱼ) between kept values: degenerate
Schmidt values are fine. Only the kept-discarded factor 1/(Sᵢ²-σₐ²) is left.
"""
function igate_pullback(ΔnewL, ΔnewR, ΔS, tape::IGateTape; degeneracy_atol=default_pullback_rank_atol(Diagonal(tape.sf)))
    (; U, L, R, Λ, LR, C, Uf, sf, Vfdg, p) = tape
    χL, dL, χ = size(L); dR, χR = size(R)[2:3]
    m, n = size(C); r = length(sf)

    W, Wd     = view(Uf, :, 1:p), view(Uf, :, (p+1):r)
    S, σ      = view(sf, 1:p), view(sf, (p+1):r)
    Vdg, Vddg = view(Vfdg, 1:p, :), view(Vfdg, (p+1):r, :)

    # newL = C*V and newR = V'
    ΔL = reshape(ΔnewL, m, p)
    ΔC = ΔL * Vdg
    ΔV = C' * ΔL + reshape(ΔnewR, p, n)'

    # normalization of S, then kept-kept block
    nS = norm(S)
    ΔS = (ΔS + ΔS') / 2
    ΔS = ΔS / nS - Diagonal(S) * real(dot(S, diag(ΔS))) / nS^3
    ΔM = W * (2 .* S .* inv_safe.(S .+ S', floatmin(Float64)) .* ΔS) * Vdg

    # kept-discarded block
    if p < r
        Φ = (Vddg * ΔV) .* inv_safe.((S' .- σ) .* (S' .+ σ), degeneracy_atol^2)
        ΔM += W * (S .* Φ') * Vddg + Wd * (σ .* Φ) * Vdg
        if σ[1] > degeneracy_atol && S[p] - σ[1] ≤ degeneracy_atol
            @warn "truncation cut inside a degenerate cluster: gap = $(S[p] - σ[1]), σ₁ = $(σ[1])" maxlog = 10
        end
    end

    # with a right bond larger than the left one (cells of more than 2 sites) M has also right singular vectors with
    # σ = 0 that are not in the compact SVD: same block as above, with σ = 0, through the projector on them
    if n > m
        ΔVn = ΔV' - (ΔV' * Vfdg') * Vfdg
        ΔM += W * (inv_safe.(S, degeneracy_atol) .* ΔVn)
    end

    # M = Λ*C, with Λ acting on the left bond only
    ΔM = reshape(ΔM, χL, :)
    ΔΛ = ΔM * reshape(C, χL, :)'
    ΔΛ = (ΔΛ + ΔΛ') / 2
    ΔC = reshape(ΔC, χL, :) + Λ' * ΔM

    # C = U*LR and LR = L*R
    ΔC = reshape(ΔC, χL, dL, dR, χR)
    sitesfirst(T) = reshape(permutedims(T, (2,3,1,4)), dL*dR, χL*χR)
    ΔU = sitesfirst(ΔC) * sitesfirst(LR)'
    ΔLR = reshape(apply_gate(U', ΔC), χL*dL, dR*χR)
    ΔL = reshape(ΔLR * reshape(R, χ, dR*χR)', χL, dL, χ)
    ΔR = reshape(reshape(L, χL*dL, χ)' * ΔLR, χ, dR, χR)

    return ΔU, ΔL, ΔR, ΔΛ
end


"First sites of the gates of a layer: 1, 3, ... (`odd`) or 2, 4, ..., L."
layer_sites(L::Int, odd::Bool) = odd ? (1:2:L) : (2:2:L)

"Layers of `apply_brickwork`. Fills `tapes` if given."
function _apply_brickwork(Uarray, Ts, Λs, tapes; shift, trunc, post_factorize_callback, maxranks, cut_callback)
    L = length(Ts)
    @assert shift==0 || shift==1
    @assert iseven(L) && length(Λs) == L
    @assert length(Uarray) > 0 && length(Uarray) % (L ÷ 2) == 0
    nlayers = length(Uarray) ÷ (L ÷ 2)
    isnothing(maxranks) || @assert length(maxranks) >= length(Uarray)

    Ts, Λs = Vector{Array{ComplexF64,3}}(Ts), Vector{Matrix{ComplexF64}}(Λs)      # new vectors, the arrays are not changed
    errs = Float64[]
    n = 0
    for t in 1:nlayers, i in layer_sites(L, isodd(t+shift))
        j = mod1(i+1, L)
        # the gate is across the bond i only, the Λ on its left does not change
        n += 1
        (Ts[i], Ts[j], Λs[i], err), tape = igate(Uarray[n], Ts[i], Ts[j], Λs[mod1(i-1, L)]; i, trunc = gate_trunc(trunc, maxranks, n))
        push!(errs, err)
        isnothing(tapes) || push!(tapes, tape)
        isnothing(cut_callback) || cut_callback(n, tape.sf, tape.p)
    end
    post_factorize_callback(errs)
    return Ts, Λs
end


"""
    apply_brickwork(Uarray, Ts, Λs; shift=0, trunc=NamedTuple(), ...) -> Ts, Λs

Applies a brickwork circuit to an infinite MPS with a cell of L sites, L/2 gates per layer: if `t+shift` is odd layer t
acts on the sites (1,2), (3,4), ..., if it is even on (2,3), ..., (L,1). `Uarray` has the gates layer by layer, in this
order. The gates have the same index convention as in the finite case.

- `Ts` have legs (left bond, site, right bond) and must be right isometries, `Λs[i]` are the Schmidt values on the
  bond on the right of site i.
- The state returned is not normalized if something is truncated: the dominant eigenvalue of
  the transfer matrix with a target already includes the norm lost, there is nothing to add.
- `maxranks` (one per gate, in the order of `Uarray`): gate n is cut at `maxranks[n]` instead of `trunc.maxrank`.
- `cut_callback(n, sf, p)` is called after the SVD of each gate, with its index n in `Uarray`, the singular values and the kept rank.
- `post_factorize_callback(errs)` is called at the end with the truncation error of each gate.

The gradient assumes that the cost does not depend on the basis chosen on the bonds, which is
true for anything computed from the state (overlaps, expectation values, entropies).
"""
function apply_brickwork(Uarray::Vector{<:AbstractMatrix}, Ts::Vector{<:AbstractArray{<:Number,3}}, Λs::Vector{<:AbstractMatrix};
                                                shift=0, trunc=NamedTuple(), post_factorize_callback=identity,
                                                maxranks=nothing, cut_callback=nothing)
    return _apply_brickwork(Uarray, Ts, Λs, nothing; shift, trunc, post_factorize_callback, maxranks, cut_callback)
end

function ChainRulesCore.rrule(::typeof(apply_brickwork), Uarray::Vector{<:AbstractMatrix}, Ts::Vector{<:AbstractArray{<:Number,3}},
                                                Λs::Vector{<:AbstractMatrix};
                                                shift=0, trunc=NamedTuple(), post_factorize_callback=identity,
                                                maxranks=nothing, cut_callback=nothing)
    tapes = IGateTape[]
    out = _apply_brickwork(Uarray, Ts, Λs, tapes; shift, trunc, post_factorize_callback, maxranks, cut_callback)
    L = length(Ts)

    function apply_brickwork_pullback(Δout)
        isnull(Δ) = isnothing(Δ) || iszerotangent(Δ)
        todense(Δ, x) = isnull(Δ) ? zeros(ComplexF64, size(x)) : Array{ComplexF64}(Δ)
        cotangents(k) = (Δ = unthunk(Δout[k]); [todense(isnull(Δ) ? nothing : unthunk(Δ[i]), out[k][i]) for i in 1:L])
        ΔTs, ΔΛs = cotangents(1), cotangents(2)

        ΔUarray = Vector{Matrix{ComplexF64}}(undef, length(tapes))
        for n in length(tapes):-1:1
            tape = tapes[n]
            i = tape.i; j, l = mod1(i+1, L), mod1(i-1, L)
            # the Λ across the gate is created by the SVD, so before the gate its cotangent is zero.
            # The one on the left is used in the SVD and goes on unchanged, so its cotangent adds up
            ΔUarray[n], ΔTs[i], ΔTs[j], ΔΛ = igate_pullback(ΔTs[i], ΔTs[j], ΔΛs[i], tape)
            χ = size(tape.L, 3)
            ΔΛs[i] = zeros(ComplexF64, χ, χ)
            ΔΛs[l] += ΔΛ
        end
        like(Δ, Λ) = Λ isa Diagonal ? Diagonal(real.(diag(Δ))) : Δ
        return (NoTangent(), ΔUarray, ΔTs, like.(ΔΛs, Λs))
    end
    return out, apply_brickwork_pullback
end


### OVERLAP PER SITE WITH AN INFINITE TARGET

using Random: Xoshiro

# Transfer matrix of one site of <T|A>, with legs (bond of T, bond of A) on each side, applied to a
# matrix on its right or on its left: never built explicitly.
"y[a,b] = sum conj(T[a,s,c]) y[c,d] A[b,s,d]"
function tm_right(T::AbstractArray{<:Number,3}, A::AbstractArray{<:Number,3}, y::AbstractMatrix)
    a, d, c = size(T); b, _, e = size(A)
    Ty = reshape(reshape(conj(T), a*d, c) * y, a, d, e)                      # (a, s, d)
    return reshape(Ty, a, d*e) * transpose(reshape(A, b, d*e))
end

"x[c,d] = sum x[a,b] conj(T[a,s,c]) A[b,s,d]"
function tm_left(x::AbstractMatrix, T::AbstractArray{<:Number,3}, A::AbstractArray{<:Number,3})
    a, d, c = size(T); b, _, e = size(A)
    xA = reshape(x * reshape(A, b, d*e), a*d, e)                             # (a, s, d)
    return reshape(T, a*d, c)' * xA
end

"G[b,s,d] = sum x[a,b] conj(T[a,s,c]) y[c,d]: the derivative of x*tm*y with respect to A"
function tm_derivative(x::AbstractMatrix, T::AbstractArray{<:Number,3}, y::AbstractMatrix)
    a, d, c = size(T); b, e = size(x, 2), size(y, 2)
    Ty = reshape(reshape(conj(T), a*d, c) * y, a, d*e)
    return reshape(transpose(x) * Ty, b, d, e)
end

function _dominant(f, x0, tol)
    # the start is random (same every time) so that no symmetry can make it orthogonal to the eigenvector
    vals, vecs, info = eigsolve(f, x0, 1, :LM; tol, krylovdim = 30, maxiter = 300, ishermitian = false, verbosity = 0)
    info.converged >= 1 || @warn "transfer matrix eigenvalue not converged: residual $(info.normres[1])" maxlog = 10
    return vals[1], vecs[1]
end

"Transfer matrix of a cell of <T|A> applied to a matrix on its right, or on its left."
cell_right(Ts, As, y) = (for i in length(Ts):-1:1; y = tm_right(Ts[i], As[i], y); end; y)
cell_left(x, Ts, As)  = (for i in 1:length(Ts); x = tm_left(x, Ts[i], As[i]); end; x)

"Dominant eigenvalue of the transfer matrix of one cell of <T|A>, and its left and right eigenvectors."
function tm_dominant(Ts, As; left = true, tol = 1e-13)
    x0 = randn(Xoshiro(1), ComplexF64, size(Ts[1], 1), size(As[1], 1))
    λ, r = _dominant(y -> cell_right(Ts, As, y), x0, tol)
    left || return λ, nothing, r
    _, l = _dominant(x -> cell_left(x, Ts, As), x0, tol)
    return λ, l, r
end

"""
    logoverlap(Ts, As)

-log of the overlap per site between two infinite MPS with the same cell of L sites, that is -log|λ|/L with λ the
dominant eigenvalue of the transfer matrix of a cell.

The target `Ts` is expected to be normalized. `As` is taken as it is: if it comes from a
truncated `apply_brickwork` its norm is less than 1 and the cost includes the norm lost, as the
-sum(log.(Snorms)) of the finite case. Gradient with respect to `As` only.
"""
logoverlap(Ts::Vector, As::Vector) = -log(abs(tm_dominant(Ts, As; left = false)[1])) / length(Ts)

function ChainRulesCore.rrule(::typeof(logoverlap), Ts::Vector, As::Vector)
    λ, l, r = tm_dominant(Ts, As)
    L = length(Ts)
    function logoverlap_pullback(Δ)
        Δ = unthunk(Δ)
        iszerotangent(Δ) && return ntuple(_ -> NoTangent(), 3)
        # dλ = l*dT*r / (l*r): the variations of l and r cancel
        c = λ * sum(l .* r)
        rights = Vector{Matrix{ComplexF64}}(undef, L)      # rights[i]: r carried to the right of site i
        rights[L] = r
        for i in L:-1:2; rights[i-1] = tm_right(Ts[i], As[i], rights[i]); end
        ΔAs = Vector{Array{ComplexF64,3}}(undef, L)
        x = l
        for i in 1:L
            ΔAs[i] = -Δ/L * conj(tm_derivative(x, Ts[i], rights[i]) / c)
            i < L && (x = tm_left(x, Ts[i], As[i]))
        end
        return NoTangent(), NoTangent(), ΔAs
    end
    return -log(abs(λ)) / L, logoverlap_pullback
end


### THE STATE

"Infinite MPS with a cell of L sites, right canonical (see the top of this file)."
struct iMPS
    Ts::Vector{Array{ComplexF64,3}}
    Λs::Vector{Matrix{Float64}}
end

Base.length(ψ::iMPS) = length(ψ.Ts)                # sites of the cell
maxbond(ψ::iMPS) = maximum(T -> size(T, 1), ψ.Ts)

apply_brickwork(Uarray::Vector{<:AbstractMatrix}, ψ::iMPS; kwargs...) = iMPS(apply_brickwork(Uarray, ψ.Ts, ψ.Λs; kwargs...)...)

logoverlap(ψ::iMPS, ϕ::iMPS) = logoverlap(ψ.Ts, ϕ.Ts)

"-log of the norm per site, 0 for a normalized state."
lognorm(ϕ::iMPS) = logoverlap(ϕ, ϕ) / 2

"The ratio |λ₂/λ₁| of the two largest eigenvalues of the transfer matrix of a cell (0 for a product state)."
function tm_gap_ratio(Ts)
    D = size(Ts[1], 1)
    D == 1 && return 0.0
    x0 = randn(Xoshiro(1), ComplexF64, D, D)
    vals, = eigsolve(y -> cell_right(Ts, Ts, y), x0, 2, :LM; tol = 1e-12, krylovdim = 40, ishermitian = false, verbosity = 0)
    return length(vals) > 1 ? abs(vals[2] / vals[1]) : 0.0
end

"Correlation length in sites."
correlation_length(ψ::iMPS) = -length(ψ) / log(tm_gap_ratio(ψ.Ts))

"""
    iMPS(T1, T2, ...)      # or iMPS([T1, T2, ...])

Normalize the infinite MPS with cell T1 T2 ..., any tensors with legs (left bond, site, right bond), and bring it to
right canonical form. Values of the fixed points below `rtol` are dropped.
"""
iMPS(Ts::AbstractArray{<:Number,3}...; rtol = 1e-14) = iMPS(collect(Ts); rtol)

function iMPS(Ts::Vector{<:AbstractArray{<:Number,3}}; rtol = 1e-14)
    iseven(length(Ts)) || error("the cell must have an even number of sites, to close the brickwork")
    tm_gap_ratio(Ts) > 1 - 1e-8 &&
        error("the transfer matrix has more than one dominant eigenvalue (cat state, or larger unit cell): " *
              "the overlap per site is not well defined, use one of the symmetry-broken states")
    hermitian(M) = (M = M / tr(M); Hermitian((M + M') / 2))
    λ, l, y = tm_dominant(Ts, Ts)
    L = length(Ts)
    times(X, T) = reshape(X * reshape(T, size(T, 1), :), :, size(T, 2), size(T, 3))
    by(T, X) = reshape(reshape(T, :, size(T, 3)) * X, size(T, 1), size(T, 2), :)

    # right environment r = X*X' on the bond between the cells, then the left one in the gauge where r = 1
    d, Q = eigen(hermitian(conj(y)))
    keep = d .> rtol * maximum(d)
    X = Q[:, keep] * Diagonal(sqrt.(d[keep]))
    Xinv = Diagonal(1 ./ sqrt.(d[keep])) * Q[:, keep]'
    p, W = eigen(hermitian(X' * hermitian(l) * X); sortby = -)
    ΛL = Matrix(Diagonal(sqrt.(max.(p, 0))))

    Ts = Vector{Array{ComplexF64,3}}(Ts)
    Ts[1] = times(W' * Xinv, Ts[1]) / sqrt(abs(λ))
    Ts[L] = by(Ts[L], X * W)

    # from the right: right isometries inside the cell (T1 is one already, as the environment of the cell is 1)
    for i in L:-1:2
        F = lq(reshape(Ts[i], size(Ts[i], 1), :))
        Ts[i] = reshape(Matrix(F.Q), :, size(Ts[i], 2), size(Ts[i], 3))
        Ts[i-1] = by(Ts[i-1], Matrix(F.L))
    end
    # from the left: the basis of the Schmidt vectors on the bonds inside the cell
    Λs = Vector{Matrix{Float64}}(undef, L)
    Λs[L] = ΛL
    for i in 1:L-1
        M = times(Λs[mod1(i-1, L)], Ts[i])
        F = svd(reshape(M, :, size(M, 3)))
        keep = F.S .> sqrt(rtol) * 1e-3 * F.S[1]
        Ts[i], Ts[i+1] = by(Ts[i], F.V[:, keep]), times(F.V[:, keep]', Ts[i+1])
        Λs[i] = Matrix(Diagonal(F.S[keep] / norm(F.S[keep])))
    end
    return iMPS(Ts, Λs)
end


### PRODUCT STATES

"""
    product_imps(states)       # e.g. [[1, 0], [0, 1]]: ...|0>|1>|0>|1>...
    product_imps(cell)         # e.g. "01", the same state

The infinite product state with the local state `states[i]` on site i of the cell (normalized here).
"""
function product_imps(states::AbstractVector{<:AbstractVector{<:Number}})
    Ts = [reshape(Vector{ComplexF64}(v / norm(v)), 1, length(v), 1) for v in states]
    return iMPS(Ts, [ones(1, 1) for _ in states])
end
product_imps(cell::String) = product_imps(cell_states(cell))

"The local states of a cell given as a string of 0s and 1s, e.g. \"01\" -> [[1, 0], [0, 1]]."
cell_states(cell::String) = [c == '0' ? ComplexF64[1, 0] : c == '1' ? ComplexF64[0, 1] : error("cell \"$cell\": only 0 and 1") for c in cell]

"The product state ...000... with a cell of `L` sites."
zero_imps(L::Int = 2) = product_imps(fill(ComplexF64[1, 0], L))
