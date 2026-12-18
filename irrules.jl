### FUNCTIONS FOR INFINITE MPS
#
# The state is ...A B A B... with a two-site unit cell:
#   A, B    right isometries, arrays with legs (left bond, site, right bond)
#   ΛA, ΛB  matrices of Schmidt values, ΛA on the bond A-B and ΛB on the bond B-A
# A and B are contracted directly: the Λs are not part of the state, they are only the
# weights of the left bond in the SVD (Hastings, arXiv:0903.3253, eqs. 14-19).
#
# Plain arrays and not ITensors, because A and B share both bonds and A*B would contract both.

isdefined(@__MODULE__, :gate_trunc) || include("rrules.jl")


"Data of one layer needed by the pullback. The pair is L R, with Λ on the left bond of L."
struct IGateTape
    isAB::Bool                  # gate on the pair A B (true) or B A (false)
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
                                                isAB=true, trunc=NamedTuple())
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

    return (newL, newR, S, err), IGateTape(isAB, U, L, R, Λ, LR, C, Uf, sf, Vfdg, p)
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
    @assert m == n   # left and right bond of the pair are the same bond of the infinite chain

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


"Layers of `apply_brickwork`. Fills `tapes` if given."
function _apply_brickwork(Uarray, A, B, ΛA, ΛB, tapes; shift, trunc, post_factorize_callback, maxranks, cut_callback)
    @assert shift==0 || shift==1
    @assert length(Uarray)>0
    isnothing(maxranks) || @assert length(maxranks) >= length(Uarray)

    errs = Float64[]
    for t in eachindex(Uarray)
        isAB = isodd(t+shift)
        L, R, Λ = isAB ? (A, B, ΛB) : (B, A, ΛA)
        (L, R, S, err), tape = igate(Uarray[t], L, R, Λ; isAB, trunc = gate_trunc(trunc, maxranks, t))

        # the gate is across one bond only, the Λ on the other one does not change
        isAB ? ((A, B, ΛA) = (L, R, S)) : ((B, A, ΛB) = (L, R, S))

        push!(errs, err)
        isnothing(tapes) || push!(tapes, tape)
        isnothing(cut_callback) || cut_callback(t, tape.sf, tape.p)
    end
    post_factorize_callback(errs)
    return A, B, ΛA, ΛB
end


"""
    apply_brickwork(Uarray, A, B, ΛA, ΛB; shift=0, trunc=NamedTuple(), ...) -> A, B, ΛA, ΛB

Applies a brickwork circuit to the infinite MPS ...A B A B..., one gate per layer: `Uarray[t]`
acts on all the pairs A B if `t+shift` is odd, on all the pairs B A if it is even. The gates
have the same index convention as in the finite case.

- `A`, `B` have legs (left bond, site, right bond) and must be right isometries, `ΛA` and `ΛB`
  are the Schmidt values on the bonds A-B and B-A.
- The state returned is not normalized if something is truncated: the dominant eigenvalue of
  the transfer matrix with a target already includes the norm lost, there is nothing to add.
- `maxranks` (one per layer): layer t is cut at `maxranks[t]` instead of `trunc.maxrank`.
- `cut_callback(t, sf, p)` is called after the SVD of layer t with its singular values and kept rank.
- `post_factorize_callback(errs)` is called at the end with the truncation error of each layer.

The gradient assumes that the cost does not depend on the basis chosen on the bonds, which is
true for anything computed from the state (overlaps, expectation values, entropies).
"""
function apply_brickwork(Uarray::Vector{<:AbstractMatrix}, A::AbstractArray{<:Number,3}, B::AbstractArray{<:Number,3},
                                                ΛA::AbstractMatrix, ΛB::AbstractMatrix;
                                                shift=0, 
                                                trunc=NamedTuple(), 
                                                post_factorize_callback=identity,
                                                maxranks=nothing,
                                                cut_callback=nothing)
    return _apply_brickwork(Uarray, A, B, ΛA, ΛB, nothing; shift, trunc, post_factorize_callback, maxranks, cut_callback)
end

function ChainRulesCore.rrule(::typeof(apply_brickwork), Uarray::Vector{<:AbstractMatrix}, A::AbstractArray{<:Number,3}, B::AbstractArray{<:Number,3},
                                                ΛA::AbstractMatrix, ΛB::AbstractMatrix;
                                                shift=0, 
                                                trunc=NamedTuple(), 
                                                post_factorize_callback=identity,
                                                maxranks=nothing,
                                                cut_callback=nothing)
    tapes = IGateTape[]
    out = _apply_brickwork(Uarray, A, B, ΛA, ΛB, tapes; shift, trunc, post_factorize_callback, maxranks, cut_callback)

    function apply_brickwork_pullback(Δout)
        todense(Δ, x) = iszerotangent(Δ) ? zeros(ComplexF64, size(x)) : Array{ComplexF64}(Δ)
        ΔA, ΔB, ΔΛA, ΔΛB = map(i -> todense(unthunk(Δout[i]), out[i]), 1:4)

        ΔUarray = Vector{Matrix{ComplexF64}}(undef, length(tapes))
        for t in length(tapes):-1:1
            tape = tapes[t]
            # the Λ across the gate is created by the SVD, so before the gate its cotangent is zero.
            # The one on the left is used in the SVD and goes on unchanged, so its cotangent adds up
            if tape.isAB
                ΔUarray[t], ΔA, ΔB, ΔΛ = igate_pullback(ΔA, ΔB, ΔΛA, tape)
                ΔΛB += ΔΛ
                ΔΛA = zeros(ComplexF64, size(tape.L, 3), size(tape.L, 3))
            else
                ΔUarray[t], ΔB, ΔA, ΔΛ = igate_pullback(ΔB, ΔA, ΔΛB, tape)
                ΔΛA += ΔΛ
                ΔΛB = zeros(ComplexF64, size(tape.L, 3), size(tape.L, 3))
            end
        end
        like(Δ, Λ) = Λ isa Diagonal ? Diagonal(real.(diag(Δ))) : Δ
        return (NoTangent(), ΔUarray, ΔA, ΔB, like(ΔΛA, ΛA), like(ΔΛB, ΛB))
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

"Dominant eigenvalue of the transfer matrix of one cell (two sites) of <T|A>, and its left and right eigenvectors."
function tm_dominant(TA, TB, A, B; left = true, tol = 1e-13)
    x0 = randn(Xoshiro(1), ComplexF64, size(TA, 1), size(A, 1))
    λ, r = _dominant(y -> tm_right(TA, A, tm_right(TB, B, y)), x0, tol)
    left || return λ, nothing, r
    _, l = _dominant(x -> tm_left(tm_left(x, TA, A), TB, B), x0, tol)
    return λ, l, r
end

"""
    logoverlap(TA, TB, A, B)

-log of the overlap per site between the infinite MPS ...TA TB TA TB... and ...A B A B...,
that is -log|λ|/2 with λ the dominant eigenvalue of the transfer matrix of a cell.

The target (TA, TB) is expected to be normalized. (A, B) is taken as it is: if it comes from a
truncated `apply_brickwork` its norm is less than 1 and the cost includes the norm lost, as the
-sum(log.(Snorms)) of the finite case. Gradient with respect to A and B only.
"""
logoverlap(TA, TB, A, B) = -log(abs(tm_dominant(TA, TB, A, B; left = false)[1])) / 2

function ChainRulesCore.rrule(::typeof(logoverlap), TA, TB, A, B)
    λ, l, r = tm_dominant(TA, TB, A, B)
    function logoverlap_pullback(Δ)
        Δ = unthunk(Δ)
        iszerotangent(Δ) && return ntuple(_ -> NoTangent(), 5)
        # dλ = l*dT*r / (l*r): the variations of l and r cancel
        c = λ * sum(l .* r)
        ΔA = -Δ/2 * conj(tm_derivative(l, TA, tm_right(TB, B, r)) / c)
        ΔB = -Δ/2 * conj(tm_derivative(tm_left(l, TA, A), TB, r) / c)
        return NoTangent(), NoTangent(), NoTangent(), ΔA, ΔB
    end
    return -log(abs(λ)) / 2, logoverlap_pullback
end


### THE STATE

"Infinite MPS with a two-site cell, right canonical (see the top of this file)."
struct iMPS
    A::Array{ComplexF64,3}
    B::Array{ComplexF64,3}
    ΛA::Matrix{Float64}
    ΛB::Matrix{Float64}
end

"The product state ...0000..."
function zero_imps()
    z = reshape(ComplexF64[1, 0], 1, 2, 1)
    return iMPS(z, copy(z), ones(1, 1), ones(1, 1))
end

apply_brickwork(Uarray::Vector{<:AbstractMatrix}, ψ::iMPS; kwargs...) =
    iMPS(apply_brickwork(Uarray, ψ.A, ψ.B, ψ.ΛA, ψ.ΛB; kwargs...)...)

logoverlap(ψ::iMPS, ϕ::iMPS) = logoverlap(ψ.A, ψ.B, ϕ.A, ϕ.B)

"-log of the norm per site, 0 for a normalized state."
lognorm(ϕ::iMPS) = logoverlap(ϕ, ϕ) / 2

"The ratio |λ₂/λ₁| of the two largest eigenvalues of the transfer matrix of a cell (0 for a product state)."
function tm_gap_ratio(A, B)
    D = size(A, 1)
    D == 1 && return 0.0
    x0 = randn(Xoshiro(1), ComplexF64, D, D)
    vals, = eigsolve(y -> tm_right(A, A, tm_right(B, B, y)), x0, 2, :LM; tol = 1e-12, krylovdim = 40, ishermitian = false, verbosity = 0)
    return length(vals) > 1 ? abs(vals[2] / vals[1]) : 0.0
end

"Correlation length in sites."
correlation_length(ψ::iMPS) = -2 / log(tm_gap_ratio(ψ.A, ψ.B))

"""
    iMPS(A, B)

Normalize ...A B A B..., with any tensors `A`, `B` (left bond, site, right bond), and bring it to
right canonical form. Values of the fixed points below `rtol` are dropped.
"""
function iMPS(A::AbstractArray{<:Number,3}, B::AbstractArray{<:Number,3}; rtol = 1e-14)
    tm_gap_ratio(A, B) > 1 - 1e-8 &&
        error("the transfer matrix has more than one dominant eigenvalue (cat state, or larger unit cell): " *
              "the overlap per site is not well defined, use one of the symmetry-broken states")
    hermitian(M) = (M = M / tr(M); Hermitian((M + M') / 2))
    λ, l, y = tm_dominant(A, B, A, B)

    # right environment r = X*X' on the bond B-A, then the left one in the gauge where r = 1
    d, Q = eigen(hermitian(conj(y)))
    keep = d .> rtol * maximum(d)
    X = Q[:, keep] * Diagonal(sqrt.(d[keep]))
    Xinv = Diagonal(1 ./ sqrt.(d[keep])) * Q[:, keep]'
    p, W = eigen(hermitian(X' * hermitian(l) * X); sortby = -)
    ΛB = Diagonal(sqrt.(max.(p, 0)))

    D, d, χ = size(A)
    A1 = reshape((W' * Xinv) * reshape(A, D, d*χ), :, d, χ) / sqrt(abs(λ))
    B1 = reshape(reshape(B, χ*d, D) * (X * W), χ, d, :)
    # an SVD of the pair fixes the bond A-B, as a layer of identities
    (A2, B2, ΛA, _), _ = igate(Matrix{ComplexF64}(I, d^2, d^2), A1, B1, ΛB; trunc = (atol = sqrt(rtol) * 1e-3,))
    return iMPS(A2, B2, ΛA, Matrix(ΛB))
end
