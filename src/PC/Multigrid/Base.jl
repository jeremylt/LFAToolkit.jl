# ------------------------------------------------------------------------------
# multigrid
# ------------------------------------------------------------------------------

"""
```julia
Multigrid(fineoperator, coarseoperator, smoother, prolongation, multigridtype)
```

Multigrid preconditioner for finite element operators

# Arguments:

  - `fineoperator::Operator`:                             finite element operator to precondition
  - `coarseoperator::Union{Operator,Multigrid}`:          coarse grid representation of finite element operator to precondition
  - `smoother::AbstractPreconditioner`:                   error relaxation operator, such as Jacobi
  - `prolongationbases::AbstractArray{<:AbstractBasis}`:  element prolongation bases from coarse to fine grid
  - `multigridtype::MultigridType`:                       multigrid type, h-multigrid or p-multigrid

# Returns:

  - multigrid preconditioner object
"""
mutable struct Multigrid <: AbstractPreconditioner
    # data never changed
    fineoperator::Operator
    coarseoperator::Union{Operator,Multigrid}
    smoother::AbstractPreconditioner
    prolongationbases::AbstractArray{AbstractBasis}
    multigridtype::MultigridType.MgridType

    # data empty until assembled
    prolongationmatrix::AbstractArray{Float64}
    nodecoordinatedifferences::AbstractArray{Float64}

    # scratch
    prolongationscratch::SparseMatrixCSC{ComplexF64,Int}

    # inner constructor
    Multigrid(
        fineoperator::Operator,
        coarseoperator::Union{Operator,Multigrid},
        smoother::AbstractPreconditioner,
        prolongationbases::AbstractArray{<:AbstractBasis},
        multigridtype::MultigridType.MgridType,
    ) = (
        # check smoother for fine grid
        if fineoperator != smoother.operator
            error("smoother must be for fine grid operator") # COV_EXCL_LINE
        end;

        # check agreement in number of fields
        if length(prolongationbases) != length(fineoperator.outputs) ||
           length(prolongationbases) != length(coarseoperator.outputs)
            error("operators and prolongation bases must have same number of fields") # COV_EXCL_LINE
        end;

        # check dimensions
        for basis in prolongationbases
            if fineoperator.inputs[1].basis.dimension != basis.dimension
                error("fine grid and prolongation space dimensions must agree") #COV_EXCL_LINE
            end
        end;

        # constructor
        new(fineoperator, coarseoperator, smoother, prolongationbases, multigridtype)
    )
end

# printing
# COV_EXCL_START
function Base.show(io::IO, multigrid::Multigrid)
    if multigrid.multigridtype == MultigridType.hmultigrid
        print(io, "h")
    elseif multigrid.multigridtype == MultigridType.pmultigrid
        print(io, "p")
    end
    print(io, "-multigrid preconditioner")
end
# COV_EXCL_STOP

# ------------------------------------------------------------------------------
# data for computing symbols
# ------------------------------------------------------------------------------

"""
```julia
getnodecoordinatedifferences(multigrid)
```

Compute or retrieve the array of differences in coordinates between nodes

# Returns:

  - array of differences in coordinates between nodes
"""
function getnodecoordinatedifferences(multigrid::Multigrid)
    # assemble if needed
    if !isdefined(multigrid, :nodecoordinatedifferences)
        # setup for computation
        dimension = multigrid.fineoperator.dimension
        inputcoordinates = multigrid.coarseoperator.inputcoordinates
        outputcoordinates = multigrid.fineoperator.outputcoordinates
        lengths = [
            maximum(inputcoordinates[:, d]) - minimum(inputcoordinates[:, d]) for
            d = 1:dimension
        ]

        # fill matrix
        numberrows = size(outputcoordinates)[1]
        numbercolumns = size(inputcoordinates)[1]
        nodecoordinatedifferences = zeros(numberrows, numbercolumns, dimension)
        for i = 1:numberrows, j = 1:numbercolumns, k = 1:dimension
            nodecoordinatedifferences[i, j, k] =
                (inputcoordinates[j, k] - outputcoordinates[i, k]) / lengths[k]
        end

        # store
        multigrid.nodecoordinatedifferences = nodecoordinatedifferences
    end

    # return
    return getfield(multigrid, :nodecoordinatedifferences)
end

"""
```julia
getprolongationmatrix(multigrid)
```

Compute or retrieve the prolongation matrix

# Returns:

  - matrix prolonging from coarse grid to fine grid

# Example:

```jldoctest
# setup
mesh = Mesh2D(1.0, 1.0);
ctofbasis = TensorH1LagrangeBasis(2, 3, 1, 2; collocatedquadrature = true);

# operators
finediffusion = GalleryOperator("diffusion", 3, 3, mesh);
coarsediffusion = GalleryOperator("diffusion", 2, 3, mesh);

# smoother
jacobi = Jacobi(finediffusion);

# preconditioner
multigrid = PMultigrid(finediffusion, coarsediffusion, jacobi, [ctofbasis]);

# verify
u = ones(ctofbasis.numbernodes);
v = multigrid.prolongationmatrix * u;
@assert v' ≈ [4.0 2.0 4.0 2.0 1.0 2.0 4.0 2.0 4.0] .^ -1

# output

```
"""
function getprolongationmatrix(multigrid::Multigrid)
    # assemble if needed
    if !isdefined(multigrid, :prolongationmatrix)
        # setup
        numberfinenodes = 0
        numbercoarsenodes = 0
        Pblocks = []

        # field prolongation matrices
        for basis in multigrid.prolongationbases
            # number of nodes
            numberfinenodes += basis.numberquadraturepoints * basis.numbercomponents
            numbercoarsenodes += basis.numbernodes * basis.numbercomponents

            # prolongation matrices
            push!(Pblocks, basis.interpolation)
        end

        prolongationmatrix = spzeros(numberfinenodes, numbercoarsenodes)
        currentrow = 1
        currentcolumn = 1
        for Pblock in Pblocks
            prolongationmatrix[
                currentrow:(currentrow+size(Pblock)[1]-1),
                currentcolumn:(currentcolumn+size(Pblock)[2]-1),
            ] = Pblock
            currentrow += size(Pblock)[1]
            currentcolumn += size(Pblock)[2]
        end

        # store
        prolongationmatrix[abs.(prolongationmatrix) .< 10*eps()] .= 0
        dropzeros!(prolongationmatrix)
        multigrid.prolongationmatrix =
            Diagonal(multigrid.fineoperator.multiplicity)^-1 * prolongationmatrix
    end

    # return
    return getfield(multigrid, :prolongationmatrix)
end

"""
```julia
getprolongationscratch(multigrid)
```

Allocate or retrieve the scratch space for computing prolongation symbol matrix for nodes

# Returns:

  - scratch space for computing the prolongation symbol matrix for the nodes

# Example:

```jldoctest
# setup
mesh = Mesh2D(1.0, 1.0);
ctofbasis = TensorH1LagrangeBasis(2, 3, 1, 2; collocatedquadrature = true);

# operators
finediffusion = GalleryOperator("diffusion", 3, 3, mesh);
coarsediffusion = GalleryOperator("diffusion", 2, 3, mesh);

# smoother
jacobi = Jacobi(finediffusion);

# preconditioner
multigrid = PMultigrid(finediffusion, coarsediffusion, jacobi, [ctofbasis]);

# allocate scratch space
scratch = multigrid.prolongationscratch;

# verify
@assert size(scratch) == size(multigrid.prolongationmatrix)

# output

```
"""
function getprolongationscratch(multigrid::Multigrid)
    # allocate if needed
    if !isdefined(multigrid, :prolongationscratch)
        multigrid.prolongationscratch = complex.(sparse(multigrid.prolongationmatrix))
    end

    # return
    return getfield(multigrid, :prolongationscratch)
end

"""
```julia
computesymbolsprolongation(multigrid, θ)
```

Compute the symbol matrix for a multigrid prolongation operator

# Arguments:

  - `multigrid`:  Multigrid operator to compute prolongation symbol matrix for
  - `θ`:          Fourier mode frequency array (one frequency per dimension)

# Returns:

  - symbol matrix for the multigrid prolongation operator
"""
function computesymbolsprolongation(multigrid::Multigrid, θ::Array)
    # validity check
    if length(θ) != multigrid.fineoperator.dimension
        throw(ArgumentError("Must provide as many values of θ as the mesh has dimensions"))
    end

    symbolmatrixnodeshelper_sparse!(
        multigrid.prolongationmatrix,
        multigrid.nodecoordinatedifferences,
        θ,
        multigrid.prolongationscratch,
    )
    return multigrid.fineoperator.rowmodemap *
           multigrid.prolongationscratch *
           multigrid.coarseoperator.columnmodemap
end

# ------------------------------------------------------------------------------
# get/set property
# ------------------------------------------------------------------------------

function Base.getproperty(multigrid::Multigrid, f::Symbol)
    if f == :prolongationmatrix
        return getprolongationmatrix(multigrid)
    elseif f == :nodecoordinatedifferences
        return getnodecoordinatedifferences(multigrid)
    elseif f == :outputs # Used if nesting multigrid levels
        return multigrid.fineoperator.outputs
    elseif f == :rowmodemap # Used if nesting multigrid levels
        return multigrid.fineoperator.rowmodemap
    elseif f == :columnmodemap # Used if nesting multigrid levels
        return multigrid.fineoperator.columnmodemap
    elseif f == :inputcoordinates # Used if nesting multigrid levels 
        return multigrid.fineoperator.inputcoordinates
    elseif f == :prolongationscratch
        return getprolongationscratch(multigrid)
    else
        return getfield(multigrid, f)
    end
end

function Base.setproperty!(multigrid::Multigrid, f::Symbol, value)
    if f == :fineoperator ||
       f == :coarseoperator ||
       f == :smoother ||
       f == :prolongationbases ||
       f == :multigridtype
        throw(ReadOnlyMemoryError()) # COV_EXCL_LINE
    else
        return setfield!(multigrid, f, value)
    end
end

# ------------------------------------------------------------------------------
# compute symbols
# ------------------------------------------------------------------------------

"""
```julia
computesymbols(multigrid, p, v, θ)
```

Compute or retrieve the symbol matrix for a multigrid preconditioned operator

# Arguments:

  - `multigrid::Multigrid`:  multigrid preconditioner to compute symbol matrix for
  - `p::Array{Real}`:        smoothing parameter array
  - `v::Array{Int}`:         pre and post smooths iteration count array, 0 indicates no pre or post smoothing
  - `θ::Array{Real}`:        Fourier mode frequency array (one frequency per dimension)

# Keyword Arguments:

  - `A::Union{Matrix{ComplexF64},Nothing} = nothing`:  precomputed operator symbol matrix, optional

# Returns:

  - symbol matrix for the multigrid preconditioned operator

# Example:

```jldoctest
using LinearAlgebra

for dimension = 1:3
    # setup
    mesh = []
    if dimension == 1
        mesh = Mesh1D(1.0)
    elseif dimension == 2
        mesh = Mesh2D(1.0, 1.0)
    elseif dimension == 3
        mesh = Mesh3D(1.0, 1.0, 1.0)
    end
    ctofbasis = TensorH1LagrangeBasis(3, 5, 1, dimension; collocatedquadrature = true)

    # operators
    finediffusion = GalleryOperator("diffusion", 5, 5, mesh)
    coarsediffusion = GalleryOperator("diffusion", 3, 5, mesh)

    # smoother
    jacobi = Jacobi(finediffusion)

    # preconditioner
    multigrid = PMultigrid(finediffusion, coarsediffusion, jacobi, [ctofbasis])

    # compute symbols
    A = computesymbols(multigrid, [1.0], [1, 1], π * ones(dimension))

    # verify
    eigenvalues = real(eigvals(A))
    if dimension == 1
        @assert maximum(eigenvalues) ≈ 0.64
    elseif dimension == 2
        @assert maximum(eigenvalues) ≈ 0.9082562365654518
    elseif dimension == 3
        @assert maximum(eigenvalues) ≈ 1.4359882222222664
    end
end

# output

```
"""
function computesymbols(
    multigrid::Multigrid,
    p::Array{<:Real},
    v::Array{Int},
    θ::Array{<:Real};
    A::Union{Matrix{ComplexF64},Nothing} = nothing,
)
    # validate number of parameters
    if length(v) != 2
        throw(error("must specify number of pre and post smooths")) # COV_EXCL_LINE
    end

    # compute component symbols
    A_f::Matrix{ComplexF64} = isnothing(A) ? computesymbols(multigrid.fineoperator, θ) : A
    S_f::Matrix{ComplexF64} = computesymbols(multigrid.smoother, p, θ; A = A_f)

    P_ctof = computesymbolsprolongation(multigrid, θ)
    R_ftoc = P_ctof'

    if isa(multigrid.coarseoperator, Operator)
        A_c = computesymbols(multigrid.coarseoperator, θ)
        return S_f^v[2] * (I - P_ctof * (A_c \ (R_ftoc * A_f))) * S_f^v[1]
    elseif isa(multigrid.coarseoperator, Multigrid)
        A_c = computesymbols(multigrid.coarseoperator.fineoperator, θ)
        return S_f^v[2] *
               (
                   I -
                   P_ctof * (
                       (I - computesymbols(multigrid.coarseoperator, p, v, θ)) *
                       (A_c \ (R_ftoc * A_f))
                   )
               ) *
               S_f^v[1]
    else
        throw(error("coarse operator not supported")) # COV_EXCL_LINE
    end
end

# ------------------------------------------------------------------------------
