# ------------------------------------------------------------------------------
# internal convenience utilities
# ------------------------------------------------------------------------------

"""
```julia
symbolmatrixnodeshelper!(A, nodesi, nodesj, differences, θ, S)
```

Compute in place the symbol matrix for nodes given the differences and Fourier mode frequencies.

# Arguments:

  - `A::Matrix`:                 operator matrix
  - `nodesi::Array{Int}`:        row node indices
  - `nodesj::Array{Int}`:        column node indices
  - `differences::Array{Real}`:  differences between node coordinates
  - `θ::Array{Real}`:            Fourier mode frequencies
  - `S::Matrix{Complex}`:        symbol matrix to be filled in

# Returns:

  - nothing
"""
function symbolmatrixnodeshelper!(
    A::AbstractMatrix{<:Real},
    nodesi::AbstractArray{<:Integer},
    nodesj::AbstractArray{<:Integer},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
    S::AbstractMatrix{<:Complex},
)
    fill!(S, zero(eltype(S)))
    for i = 1:length(nodesi), j = 1:length(nodesj)
        indxi = nodesi[i]
        indxj = nodesj[j]
        S[i, j] =
            A[i, j] * ℯ^(im * sum(θ[k] * differences[indxi, indxj, k] for k = 1:length(θ)))
    end
    return nothing
end

"""
```julia
symbolmatrixnodeshelper_permutedin!(A, nodesi, nodesj, differences, θ, S)
```

Compute the symbol matrix for nodes with permuted input indices given the differences and Fourier mode frequencies.

# Arguments:

  - `A::Matrix`:                 operator matrix
  - `nodesi::Array{Int}`:        row node indices
  - `nodesj::Array{Int}`:        column node indices
  - `differences::Array{Real}`:  differences between node coordinates
  - `θ::Array{Real}`:            Fourier mode frequencies
  - `S::Matrix{Complex}`:        symbol matrix to be filled in

# Returns:

  - nothing
"""
function symbolmatrixnodeshelper_permutedin!(
    A::AbstractMatrix{<:Real},
    nodesi::AbstractArray{<:Integer},
    nodesj::AbstractArray{<:Integer},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
    S::AbstractMatrix{<:Complex},
)
    fill!(S, zero(eltype(S)))
    for i = 1:length(nodesi), j = 1:length(nodesj)
        indxi = nodesi[i]
        indxj = nodesj[j]
        S[i, j] =
            A[indxi, indxj] *
            ℯ^(im * sum(θ[k] * differences[indxi, indxj, k] for k = 1:length(θ)))
    end
    return nothing
end

"""
```julia
symbolmatrixnodeshelper_permutedout!(A, nodesi, nodesj, differences, θ, S)
```

Compute the symbol matrix for nodes with permuted output indices given the differences and Fourier mode frequencies.

# Arguments:

  - `A::Matrix`:                 operator matrix
  - `nodesi::Array{Int}`:        row node indices
  - `nodesj::Array{Int}`:        column node indices
  - `differences::Array{Real}`:  differences between node coordinates
  - `θ::Array{Real}`:            Fourier mode frequencies
  - `S::Matrix{Complex}`:        symbol matrix to be filled in

# Returns:

  - nothing
"""
function symbolmatrixnodeshelper_permutedout!(
    A::AbstractMatrix{<:Real},
    nodesi::AbstractArray{<:Integer},
    nodesj::AbstractArray{<:Integer},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
    S::AbstractMatrix{<:Complex},
)
    fill!(S, zero(eltype(S)))
    for i = 1:length(nodesi), j = 1:length(nodesj)
        indxi = nodesi[i]
        indxj = nodesj[j]
        S[indxi, indxj] =
            A[i, j] * ℯ^(im * sum(θ[k] * differences[indxi, indxj, k] for k = 1:length(θ)))
    end
    return nothing
end

"""
```julia
symbolmatrixnodeshelper_permutedboth!(A, nodesi, nodesj, differences, θ, S)
```

Compute the symbol matrix for nodes with permuted input and output indices given the differences and Fourier mode frequencies.

# Arguments:

  - `A::Matrix`:                 operator matrix
  - `nodesi::Array{Int}`:        row node indices
  - `nodesj::Array{Int}`:        column node indices
  - `differences::Array{Real}`:  differences between node coordinates
  - `θ::Array{Real}`:            Fourier mode frequencies
  - `S::Matrix{Complex}`:        symbol matrix to be filled in

# Returns:

  - nothing
"""
function symbolmatrixnodeshelper_permutedboth!(
    A::AbstractMatrix{<:Real},
    nodesi::AbstractArray{<:Integer},
    nodesj::AbstractArray{<:Integer},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
    S::AbstractMatrix{<:Complex},
)
    fill!(S, zero(eltype(S)))
    for i = 1:length(nodesi), j = 1:length(nodesj)
        indxi = nodesi[i]
        indxj = nodesj[j]
        S[indxi, indxj] =
            A[indxi, indxj] *
            ℯ^(im * sum(θ[k] * differences[indxi, indxj, k] for k = 1:length(θ)))
    end
    return nothing
end

"""
```julia
symbolmatrixnodeshelper_sparse!(A, differences, θ, S)
```

Compute in place a sparse symbol matrix for nodes given the differences and Fourier mode frequencies.

# Arguments:

  - `A::AbstractMatrix`:                 operator matrix
  - `differences::AbstractArray{Real}`:  differences between node coordinates
  - `θ::AbstractVector{Real}`:           Fourier mode frequencies
  - `S::SparseMatrixCSC{ComplexF64}`:    symbol matrix to be filled in

# Returns:

  - nothing
"""
function symbolmatrixnodeshelper_sparse!(
    A::SparseMatrixCSC{Float64},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
    S::SparseMatrixCSC{ComplexF64,Int},
)
    dimension::Int = length(θ)
    copyto!(S, A)
    rowindices = rowvals(S)
    values = nonzeros(S)

    for j = 1:size(A, 2), index in nzrange(S, j)
        i = rowindices[index]
        if !iszero(values[index])
            values[index] =
                values[index] *
                ℯ^(im * sum(θ[k] * differences[i, j, k] for k = 1:dimension))
        end
    end
    dropzeros!(S)
    return nothing
end

function symbolmatrixnodeshelper_sparse!(
    A::Matrix{Float64},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
    S::SparseMatrixCSC{ComplexF64,Int},
)
    symbolmatrixnodeshelper_sparse!(sparse(A), differences, θ, S)
    return nothing
end
