module UtilLib
    using LinearAlgebra

    export get_field, set_field, eye, cell, cell2mat, cfill_diag, cfill_empty

    # identity matrix, matlab form
    function eye(n::Int, ::Type{T}=Float64) where {T}
        return Matrix{T}(I, n, n)
    end

    # m x n identity matrix, matlab form
    function eye(m::Int, n::Int, ::Type{T}=Float64) where {T}
        return Matrix{T}(I, m, n)
    end

    function skew_symmetric_matrix(v::Vector{Float64}) :: Matrix{Float64}
        @assert length(v) == 3 "$(@__MODULE__), skew_symmetric_matrix: Input vector must have exactly 3 elements."

        return [0.0  -v[3]   v[2];
                v[3]   0.0  -v[1];
               -v[2]  v[1]   0.0]
    end

    function normalized(x::Vector{Float64}, limit::Float64) :: Vector{Float64}
        if norm(x) > limit
            x = LinearAlgebra.normalize(x) * limit
        end
        return x
    end

    function struct_to_namedtuple(s::T) where T
        fields = propertynames(s)
        values = Tuple(getproperty(s, f) for f in fields)
        return NamedTuple{fields}(values)
    end

    @inline function get_field(x::T, f::Symbol) where T
        return getfield(x, f)
    end

    @inline function get_field(x::T, fs::Symbol...) where T
        return map(f -> getfield(x, f), fs)
    end

    @inline function set_field(x::T, f::Pair{Symbol, <:Any}) where T
        setfield!(x, f.first, f.second)
    end

    @inline function set_field(x::T, fs::Pair{Symbol, <:Any}...) where T
        foreach(f -> setfield!(x, f.first, f.second), fs)
    end

    # cell array matlab form
    function cell(m::Int, n::Int) :: Matrix{VecOrMat}
        return Matrix{VecOrMat}(undef, m, n)
    end

    function cell2mat(cell::Matrix{VecOrMat})
        combined_cols = [vcat(cell[:, i]...) for i in 1:size(cell, 2)]
        return hcat(combined_cols...)
    end

    function cfill_diag(cell::Matrix{VecOrMat}, val::VecOrMat, k::Int=0)
        idx =  diagind(cell, k)
        [cell[i] = val for i in idx]
    end

    function cfill_empty(cell::Matrix{VecOrMat}, val::VecOrMat)
        idx = findall(idx -> !isassigned(cell, idx), eachindex(cell))
        [cell[i] = val for i in idx]
    end

    macro time_min(ex)
        quote
            local t0 = time_ns()                # start time (ns)
            local val = $(esc(ex))           # execute
            local t1 = time_ns()                # final time (ns)
            local seconds = (t1 - t0) / 1e+9    # ns -> sec
            local minutes = seconds / 60        # sec -> min
            println("$(round(minutes, digits=4)) minutes")
            val
        end
    end
    
end # module
