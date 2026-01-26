include("../src/UtilLib.jl")

using Revise
using LMPC, .UtilLib, LinearAlgebra, CSV, DataFrames
import .UtilLib: eye

function load_data()
    # Wind farm model data
    fpath_rs = joinpath(pwd(), "unit_test", "model")
    A = CSV.read(joinpath(fpath_rs, "ROM_A.csv"), DataFrame; header=false) |> Matrix
    B = CSV.read(joinpath(fpath_rs, "ROM_B.csv"), DataFrame; header=false) |> Matrix
    C = CSV.read(joinpath(fpath_rs, "ROM_C.csv"), DataFrame; header=false) |> Matrix
    D = CSV.read(joinpath(fpath_rs, "ROM_D.csv"), DataFrame; header=false) |> Matrix
    x_hat = CSV.read(joinpath(fpath_rs, "ROM_x_hat.csv"), DataFrame; header=false) |> Matrix

    return A, B, C, D, x_hat
end

function test_LMPC()
    # First scenario: Simple MPC
    # Load Wind farm model data
    A, B, C, D, x_hat = load_data()

    # System parameters
    nx, nu, ny = size(A, 2), size(B, 2), size(C, 1)

    # Define constraints, (NREL 5MW Wind Turbine example)
    umin = Float64[-25.0, -25.0, 0.0]
    umax = Float64[0.0, 0.0, 0.0]
    ymin = Float64[0, 0, 0]
    ymax = Float64[5, 5, 5]
    dumin = Float64[-0.3, -0.3, -0.3]
    dumax = Float64[0.3, 0.3, 0.3]

    # Initial state and other parameters
    x0 = x_hat[:, 1]
    tmax = 1000.0
    dt = 1.0
    horizon = 10
    input_unit = "yaw angle [deg]"
    measurement_unit = "Power [MW]"
    label = ["WT1", "WT2", "WT3"]

    # weighting matrices
    testCase = "basic LMPC"
    Q  = eye(ny)
    Qf = eye(ny)
    R  = eye(nu) * 0.005 #0.005

    model = LMPC.QP.model(var=:y, receding_horizon=horizon)

    LMPC.build_model(model, A, B, C, D; Q=Q, Qf=Qf, R=R, u=(umin, umax), y=(ymin, ymax))

    # simulate test case
    println("\n[$testCase] simulation start...")
    @time LMPC.simulate(model, simulation_time=tmax, t_dt=dt, x0=x0)
    println("[$testCase] terminated")

    LMPC.plot_cost(model, testCase)
    LMPC.plot_optimal_input(model, input_unit, label, testCase)
    LMPC.plot_measurement(model, measurement_unit, label, testCase)
end

function test_increment()
    ## Second scenario: Incremental MPC

    # Load Wind farm model data
    A, B, C, D, x_hat = load_data()
    
    # System parameters
    nx, nu, ny = size(A, 2), size(B, 2), size(C, 1)

    # Define constraints, (NREL 5MW Wind Turbine example)
    umin = Float64[-25.0, -25.0, 0.0]
    umax = Float64[0.0, 0.0, 0.0]
    ymin = Float64[0, 0, 0]
    ymax = Float64[5, 5, 5]
    dumin = Float64[-0.3, -0.3, -0.3]
    dumax = Float64[0.3, 0.3, 0.3]

    # Initial state and other parameters
    x0 = x_hat[:, 1]
    tmax = 1000.0
    dt = 1.0
    horizon = 10
    input_unit = "yaw angle [deg]"
    measurement_unit = "Power [MW]"
    label = ["WT1", "WT2", "WT3"]

    # weighting matrices
    testCase = "incremental LMPC"
    Q  = eye(ny)
    Qf = eye(ny)
    R  = eye(nu) * 8  # 0.7
    # R  = eye(nu) * -0.1

    model = LMPC.QP.model(var=:y, receding_horizon=horizon)
    LMPC.build_model(model, A, B, C, D; Q=Q, Qf=Qf, R=R, u=(umin, umax), y=(ymin, ymax), du=(dumin, dumax))

    println("\n[$testCase] simulation start...")
    @time LMPC.simulate(model, simulation_time=tmax, t_dt=dt, x0=x0)
    println("[$testCase] terminated")

    LMPC.plot_cost(model, testCase)
    LMPC.plot_optimal_input(model, input_unit, label, testCase)
    LMPC.plot_measurement(model, measurement_unit, label, testCase)
end


function test_tracking()
    # Third scenario: Incremental Tracking MPC

    # Load Wind farm model data
    A, B, C, D, x_hat = load_data()
    
    # System parameters
    nx, nu, ny = size(A, 2), size(B, 2), size(C, 1)

    # Define constraints, (NREL 5MW Wind Turbine example)
    umin = Float64[-25.0, -25.0, 0.0]
    umax = Float64[0.0, 0.0, 0.0]
    ymin = Float64[0, 0, 0]
    ymax = Float64[5, 5, 5]
    dumin = Float64[-0.3, -0.3, -0.3]
    dumax = Float64[0.3, 0.3, 0.3]

    # Initial state and other parameters
    x0 = x_hat[:, 1]
    tmax = 1000.0
    dt = 1.0
    horizon = 10
    input_unit = "yaw angle [deg]"
    measurement_unit = "Power [MW]"
    label = ["WT1", "WT2", "WT3"]

    # weighting matrices
    testCase = "LMPC with tracking"
    Q  = eye(ny)
    Qf = eye(ny)
    R  = eye(nu) * 3

    ref1 = repeat([1.0, 1.0, 1.0], 1, 300)
    ref2 = repeat([0.8, 0.8, 0.8], 1, 400)
    ref3 = repeat([0.4, 0.4, 0.4], 1, 300)
    ref = hcat(ref1, ref2, ref3)

    model = LMPC.QP.model(var=:y, receding_horizon=horizon, is_tracking=true)

    LMPC.build_model(model, A, B, C, D; Q=Q, Qf=Qf, R=R, u=(umin, umax), y=(ymin, ymax), du=(dumin, dumax))

    println("\n[$testCase] simulation start...")
    @time LMPC.simulate(model, simulation_time=tmax, t_dt=dt, x0=x0, ref=ref)
    println("[$testCase] terminated")

    LMPC.plot_cost(model, testCase)
    LMPC.plot_optimal_input(model, input_unit, label, testCase)
    LMPC.plot_measurement(model, measurement_unit, label, testCase)
end


test_LMPC()
test_increment()
# test_tracking()