# reference
# https://pasus.tistory.com/229

__precompile__()

module LMPC
    export lmpc, build_model, solve_mpc, simulate

    abstract type lmpc end

    # interface
    function build_model(self::lmpc) end
    function solve_mpc(self::lmpc) end
    function simulate(self::lmpc) end

    include("QP.jl")
    include("plot_result.jl")

    using .QP
    using .plot_result

end # module LMPC
