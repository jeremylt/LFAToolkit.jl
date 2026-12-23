# ------------------------------------------------------------------------------
# internal convenience utilities
# ------------------------------------------------------------------------------

"""
```julia
symbolmatrixnodeshelper(A, m, n, nodesi, nodesj, differences, θ)
```

Compute the symbol matrix for nodes given the differences and Fourier mode frequencies.

# Arguments:

  - `A::Matrix`:                 operator matrix
  - `m::Int`:                    number of row nodes
  - `n::Int`:                    number of column nodes
  - `nodesi::Array{Int}`:        row node indices
  - `nodesj::Array{Int}`:        column node indices
  - `differences::Array{Real}`:  differences between node coordinates
  - `θ::Array{Real}`:            Fourier mode frequencies

# Returns:

  - `result::Matrix{ComplexF64}`: symbol matrix for the given nodes
"""
function symbolmatrixnodeshelper(
    A::AbstractMatrix{<:Real},
    m::Int,
    n::Int,
    nodesi::AbstractArray{<:Integer},
    nodesj::AbstractArray{<:Integer},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
)
    result::Matrix{ComplexF64} = zeros(ComplexF64, m, n)

    for i = 1:length(nodesi), j = 1:length(nodesj)
        indxi = nodesi[i]
        indxj = nodesj[j]
        result[i, j] =
            A[i, j] * ℯ^(im * sum(θ[k] * differences[indxi, indxj, k] for k = 1:length(θ)))
    end
    return result
end

"""
```julia
symbolmatrixnodeshelper_permutedin(A, m, n, nodesi, nodesj, differences, θ)
```

Compute the symbol matrix for nodes with permuted input indices given the differences and Fourier mode frequencies.

# Arguments:

  - `A::Matrix`:                 operator matrix
  - `m::Int`:                    number of row nodes
  - `n::Int`:                    number of column nodes
  - `nodesi::Array{Int}`:        row node indices
  - `nodesj::Array{Int}`:        column node indices
  - `differences::Array{Real}`:  differences between node coordinates
  - `θ::Array{Real}`:            Fourier mode frequencies

# Returns:

  - `result::Matrix{ComplexF64}`: symbol matrix for the given nodes
"""
function symbolmatrixnodeshelper_permutedin(
    A::AbstractMatrix{<:Real},
    m::Int,
    n::Int,
    nodesi::AbstractArray{<:Integer},
    nodesj::AbstractArray{<:Integer},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
)
    result::Matrix{ComplexF64} = zeros(ComplexF64, m, n)

    for i = 1:length(nodesi), j = 1:length(nodesj)
        indxi = nodesi[i]
        indxj = nodesj[j]
        result[i, j] =
            A[indxi, indxj] *
            ℯ^(im * sum(θ[k] * differences[indxi, indxj, k] for k = 1:length(θ)))
    end
    return result
end

"""
```julia
symbolmatrixnodeshelper_permutedout(A, m, n, nodesi, nodesj, differences, θ)
```

Compute the symbol matrix for nodes with permuted output indices given the differences and Fourier mode frequencies.

# Arguments:

  - `A::Matrix`:                 operator matrix
  - `m::Int`:                    number of row nodes
  - `n::Int`:                    number of column nodes
  - `nodesi::Array{Int}`:        row node indices
  - `nodesj::Array{Int}`:        column node indices
  - `differences::Array{Real}`:  differences between node coordinates
  - `θ::Array{Real}`:            Fourier mode frequencies

# Returns:

  - `result::Matrix{ComplexF64}`: symbol matrix for the given nodes
"""
function symbolmatrixnodeshelper_permutedout(
    A::AbstractMatrix{<:Real},
    m::Int,
    n::Int,
    nodesi::AbstractArray{<:Integer},
    nodesj::AbstractArray{<:Integer},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
)
    result::Matrix{ComplexF64} = zeros(ComplexF64, m, n)

    for i = 1:length(nodesi), j = 1:length(nodesj)
        indxi = nodesi[i]
        indxj = nodesj[j]
        result[indxi, indxj] =
            A[i, j] * ℯ^(im * sum(θ[k] * differences[indxi, indxj, k] for k = 1:length(θ)))
    end
    return result
end

"""
```julia
symbolmatrixnodeshelper_permutedboth(A, m, n, nodesi, nodesj, differences, θ)
```

Compute the symbol matrix for nodes with permuted input and output indices given the differences and Fourier mode frequencies.

# Arguments:

  - `A::Matrix`:                 operator matrix
  - `m::Int`:                    number of row nodes
  - `n::Int`:                    number of column nodes
  - `nodesi::Array{Int}`:        row node indices
  - `nodesj::Array{Int}`:        column node indices
  - `differences::Array{Real}`:  differences between node coordinates
  - `θ::Array{Real}`:            Fourier mode frequencies

# Returns:

  - `result::Matrix{ComplexF64}`: symbol matrix for the given nodes
"""
function symbolmatrixnodeshelper_permutedboth(
    A::AbstractMatrix{<:Real},
    m::Int,
    n::Int,
    nodesi::AbstractArray{<:Integer},
    nodesj::AbstractArray{<:Integer},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
)
    result::Matrix{ComplexF64} = zeros(ComplexF64, m, n)

    for i = 1:length(nodesi), j = 1:length(nodesj)
        indxi = nodesi[i]
        indxj = nodesj[j]
        result[indxi, indxj] =
            A[indxi, indxj] *
            ℯ^(im * sum(θ[k] * differences[indxi, indxj, k] for k = 1:length(θ)))
    end
    return result
end

"""
```julia
symbolmatrixnodeshelper_sparse(A, differences, θ)
```

Compute a sparse symbol matrix for nodes given the differences and Fourier mode frequencies.

# Arguments:

  - `A::AbstractMatrix`:                 operator matrix
  - `differences::AbstractArray{Real}`:  differences between node coordinates
  - `θ::AbstractVector{Real}`:           Fourier mode frequencies

# Returns:

  - `result::SparseMatrixCSC{ComplexF64}`: symbol matrix for the given nodes
"""
function symbolmatrixnodeshelper_sparse(
    A::SparseMatrixCSC{Float64},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
)
    dimension::Int = length(θ)
    result::SparseMatrixCSC{ComplexF64,Int} = complex.(A)
    rowindices::Vector{Int} = rowvals(result)
    values::Vector{ComplexF64} = nonzeros(result)

    for j = 1:size(A, 2), index in nzrange(result, j)
        i = rowindices[index]
        if !iszero(values[index])
            values[index] =
                values[index] *
                ℯ^(im * sum(θ[k] * differences[i, j, k] for k = 1:dimension))
        end
    end
    dropzeros!(result)
    return result
end

function symbolmatrixnodeshelper_sparse(
    A::Matrix{Float64},
    differences::Array{<:Real,3},
    θ::Array{<:Real},
)
    return symbolmatrixnodeshelper_sparse(sparse(A), differences, θ)
end
