include("UtilLib.jl")

module QP
    using ..LMPC, ..UtilLib, JuMP, OSQP, Parameters, LinearAlgebra, GLMakie
    
    export model

    @with_kw mutable struct model <: lmpc
        # instance arguments : var, receding_horizon, is_tracking, is_silent

        # model information
        var::Symbol         # :x or :y
        receding_horizon::Int = 10      
        is_tracking::Bool = false    
        is_silent::Bool = true

        # system model
        A::Union{Matrix{Float64}, Nothing} = nothing
        B::Union{Matrix{Float64}, Nothing} = nothing
        C::Union{Matrix{Float64}, Nothing} = nothing
        D::Union{Matrix{Float64}, Nothing} = nothing

        nx::Union{Int, Nothing} = nothing
        nu::Union{Int, Nothing} = nothing
        ny::Union{Int, Nothing} = nothing

        # weight matrix
        Q::Union{Matrix{Float64}, Nothing} = nothing
        Qf::Union{Matrix{Float64}, Nothing} = nothing
        R::Union{Matrix{Float64}, Nothing} = nothing
        N::Union{Matrix{Float64}, Nothing} = nothing 
        Q0::Union{Matrix{Float64}, Nothing} = nothing
        Qf0::Union{Matrix{Float64}, Nothing} = nothing
        R0::Union{Matrix{Float64}, Nothing} = nothing

        # constraints
        xmin::Union{Vector{Float64}, Nothing} = nothing   
        xmax::Union{Vector{Float64}, Nothing} = nothing   
        umin::Union{Vector{Float64}, Nothing} = nothing   
        umax::Union{Vector{Float64}, Nothing} = nothing   
        ymin::Union{Vector{Float64}, Nothing} = nothing   
        ymax::Union{Vector{Float64}, Nothing} = nothing   
        dumin::Union{Vector{Float64}, Nothing} = nothing   
        dumax::Union{Vector{Float64}, Nothing} = nothing   

        # save
        optimal_x::Union{Matrix{Float64}, Nothing} = nothing   
        optimal_u::Union{Matrix{Float64}, Nothing} = nothing  
        optimal_y::Union{Matrix{Float64}, Nothing} = nothing    
        optimal_du::Union{Matrix{Float64}, Nothing} = nothing  
        cost::Union{Vector{Float64}, Nothing} = nothing         

        # private member field
        GAMMA::Union{Matrix{Float64}, Nothing} = nothing
        PHI::Union{Matrix{Float64}, Nothing} = nothing
        H::Union{Matrix{Float64}, Nothing} = nothing    
        F::Union{Matrix{Float64}, Nothing} = nothing
        M̄::Union{Matrix{Float64}, Nothing} = nothing
        Ē::Union{Matrix{Float64}, Nothing} = nothing
        b̄::Union{Matrix{Float64}, Nothing} = nothing   
        
        is_xbound::Bool = false         
        is_increment::Bool = false        
        mode::Int = 0

        # save
        simulation_time::Float64 = 0.0
        t_dt::Float64 = 0.0

        opt_x::Any = []
        opt_y::Any = []
        opt_u::Any = []
        opt_du::Any = []
        tracking_ref::Any = []
        Cost::Vector{Float64} = []
    end

    function set_system(self::model, A::Matrix{Float64}, B::Matrix{Float64}, C::Matrix{Float64}, D::Union{Matrix{Float64}, Nothing}=nothing)
        nx = size(A, 2)
        nu = size(B, 2)
        ny = size(C, 1)

        D = something(D, zeros(ny, nu))

        set_field(self, :A=>A, :B=>B, :C=>C, :D=>D, :nx=>nx, :nu=>nu, :ny=>ny)
    end

    function set_weight_matrix(self::model, Q::Matrix{Float64}, Qf::Matrix{Float64}, R::Matrix{Float64})
        C, D, nx, nu, ny, var = get_field(self, :C, :D, :nx, :nu, :ny, :var)

        @assert size(R, 2) == nu "weight matrix R's dimensions do not match the input dimension $(nu)."

        if var == :x
            @assert (size(Q, 2) == nx) and (size(Qf, 2) == nx) "weight matrix Q's dimensions do not match the state dimension $(nx)."

            Q0  = Q
            Qf0 = Qf
            R0  = R
            N   = zeros(nx, nu)
        
        elseif var == :y
            @assert (size(Q, 2) == ny) and (size(Qf, 2) == ny) "weight matrix Q's dimensions do not match the state dimension $(ny)."

            Q0  = Q
            Qf0 = Qf
            R0  = R

            Q  = C' * Q0 * C
            Qf = C' * Qf0 * C
            R  = D' * Q0 * D + R0
            N  = C' * Q0 * D

        else
            throw(ArgumentError("State variable must be either :x (state) or :y (output)."))
        end
        
        set_field(self, :Q=>Q, :Qf=>Qf, :R=>R, :N=>N, :Q0=>Q0, :Qf0=>Qf0, :R0=>R0, :var=>var)
    end

    function set_constraints(
        self::model,
        x::Union{Tuple{Vector{Float64}, Vector{Float64}}, Nothing}=nothing, 
        u::Union{Tuple{Vector{Float64}, Vector{Float64}}, Nothing}=nothing, 
        y::Union{Tuple{Vector{Float64}, Vector{Float64}}, Nothing}=nothing, 
        du::Union{Tuple{Vector{Float64}, Vector{Float64}}, Nothing}=nothing)

        nx, nu, ny, is_tracking = get_field(self, :nx, :nu, :ny, :is_tracking)

        x  = something(x,  (-Inf * ones(nx), Inf * ones(nx)))
        u  = something(u,  (-Inf * ones(nu), Inf * ones(nu)))
        y  = something(y,  (-Inf * ones(ny), Inf * ones(ny)))
        du = something(du, (-Inf * ones(nu), Inf * ones(nu)))

        xmin, xmax = x
        umin, umax = u
        ymin, ymax = y
        dumin, dumax = du
    
        is_xbound = !all(xmin .== -Inf) || !all(xmax .== Inf)
        is_increment = !all(dumin .== -Inf) || !all(dumax .== Inf)

        mode = (is_increment ? 2 : 0) + (is_tracking ? 1 : 0)

        set_field(self, :xmin=>xmin, :xmax=>xmax, :umin=>umin, :umax=>umax, :ymin=>ymin, :ymax=>ymax, 
        :dumin=>dumin, :dumax=>dumax, :is_xbound=>is_xbound, :is_increment=>is_increment, :mode=>mode)
    end
    
    function discretize_optimal_problem(self::model)
        discretization_mode[self.mode](self)
    end

    function LMPC.build_model(
        self::model, 
        A::Matrix{Float64}, B::Matrix{Float64}, C::Matrix{Float64}, D::Union{Matrix{Float64}, Nothing}=nothing; 
        Q::Matrix{Float64}, Qf::Matrix{Float64}, R::Matrix{Float64}, 
        x::Union{Tuple{Vector{Float64}, Vector{Float64}}, Nothing}=nothing, 
        u::Union{Tuple{Vector{Float64}, Vector{Float64}}, Nothing}=nothing, 
        y::Union{Tuple{Vector{Float64}, Vector{Float64}}, Nothing}=nothing, 
        du::Union{Tuple{Vector{Float64}, Vector{Float64}}, Nothing}=nothing)
        
        set_system(self, A, B, C, D)
        set_weight_matrix(self, Q, Qf, R)
        set_constraints(self, x, u, y, du)
        discretize_optimal_problem(self)
    end
    
    function LMPC.solve_mpc(self::model, x::Vector{Float64}; x_u::Vector{Float64}=zeros(self.nu), ref::Vector{Float64}=zeros(self.ny))
        
        x0 = augmented_state(self, x, x_u, ref)
        u_opt, cost = optimize(self, x0)

        return u_opt, cost
    end

    function LMPC.simulate(self::model; simulation_time::Float64, t_dt::Float64, x0::Vector{Float64}, ref::Union{VecOrMat{Float64}, Nothing}=nothing)
        A, B, C, D, nx, nu, ny = get_field(self, :A, :B, :C, :D, :nx, :nu, :ny)

        T = round(Int, simulation_time / t_dt)

        if isnothing(ref)
            ref = ones(ny, T)
        end

        x_u0 = zeros(nu)
        ref0 = ref[:, 1]

        x0 = augmented_state(self, x0, x_u0, ref0)

        X = zeros(T, nx)
        Y = zeros(T-1, ny)
        U = zeros(T-1, nu)
        Cost = zeros(T-1)
        
        X[1, :] = x0

        for t = 1:T-1
            # dynamics and measurement
            u_opt, cost = optimize(self, x0)
            x1 = A * x0 + B * u_opt
            y0 = C * x0 + D * u_opt

            # save
            X[t+1, :]   = x1
            Y[t, :]     = y0
            U[t, :]     = u_opt  # size: nu * 1
            Cost[t]     = cost

            # update
            x1, x_u1 = unaugmented_state(self, x1)
            ref1 = ref[:, t+1]
            x1 = augmented_state(self, x1, x_u1, ref1)

            x0 = x1
        end

        X, U, Ref, dU = unaugmented_state_trajectory(self, X, Y, U)

        set_field(self, :opt_x=>X', :opt_y=>Y', :opt_u=>U', :opt_du=>dU', :tracking_ref=>Ref', 
        :Cost=>Cost, :simulation_time=>simulation_time, :t_dt=>t_dt)
    end

    function augmented_system_tracking(self::model)
        # mode == 1
        #
        # x_a(k) = [x(k); r(k)]
        # r(k) = tracking reference

        A, B, C, D, nx, nu, ny, Q, Qf, N, Q0, Qf0, R0, var = 
        get_field(self, :A, :B, :C, :D, :nx, :nu, :ny, :Q, :Qf, :N, :Q0, :Qf0, :R0, :var)

        # initialize
        A_a = cell(2,2)
        B_a = cell(2,1)
        C_a = cell(1,2)
        C_e = cell(1,2)

        Iy  = eye(ny)
        Oxy = zeros(nx,ny)
        Oyx = zeros(ny,nx)
        Oyu = zeros(ny,nu)
        Oyy = zeros(ny,ny)

        # augment system matrix
        A_a[1, 1:end] = [A, Oxy]
        A_a[2, 1:end] = [Oyx, Iy]

        B_a[1] = B
        B_a[2] = Oyu

        C_a[1] = C
        C_a[2] = Oyy

        C_e[1] = -C
        C_e[2] = Iy

        # convert the data type from cell to matrix
        A_a = cell2mat(A_a)
        B_a = cell2mat(B_a)
        C_a = cell2mat(C_a)
        C_e = cell2mat(C_e)

        # augment weight matrix
        if var == :x
            Q_a  = cell(2,2)
            Qf_a = cell(2,2)
            N_a  = cell(2,1)

            Q_a[1, 1:end] = [Q, Oxy]
            Q_a[2, 1:end] = [-C, Iy]

            Qf_a[1, 1:end] = [Qf, Oxy]
            Qf_a[2, 1:end] = [-C, Iy]

            N_a[1] = N
            N_a[2] = Oyu

            # cell to matrix
            Q_a  = cell2mat(Q_a)
            Qf_a = cell2mat(Qf_a)
            R_a  = R0
            N_a  = cell2mat(N_a)

        elseif var == :y
            Q_a  = C_e' * Q0  * C_e
            Qf_a = C_e' * Qf0 * C_e
            R_a  = D'   * Q0  * D + R0
            N_a  = C_e' * Q0  * D
        end

        set_system(self, A_a, B_a, C_a, D)
        set_field(self, :Q=>Q_a, :Qf=>Qf_a, :R=>R_a, :N=>N_a)
    end

    function augmented_system_increment(self::model)
        # mode == 2
        #
        # x_a(k) = [x(k); x_u(k)]
        #
        # du(k) = u(k) - u(k-1)
        # x_u(k) = u(k-1)

        A, B, C, D, nx, nu, Q, Qf, R, N, Q0, Qf0, R0, var = 
        get_field(self, :A, :B, :C, :D, :nx, :nu, :Q, :Qf, :R, :N, :Q0, :Qf0, :R0, :var)

        # initialize
        A_a = cell(2,2)
        B_a = cell(2,1)
        C_a = cell(1,2)

        Iu  = eye(nu)
        Oxu = zeros(nx,nu)
        Oux = zeros(nu,nx)
        Ouu = zeros(nu,nu)

        # augment system matrix
        A_a[1, 1:end] = [A, B]
        A_a[2, 1:end] = [Oux, Iu]

        B_a[1] = B
        B_a[2] = Iu

        C_a[1] = C
        C_a[2] = D

        # convert the data type from cell to matrix
        A_a = cell2mat(A_a)
        B_a = cell2mat(B_a)
        C_a = cell2mat(C_a)

        # augment weight matrix
        if var == :x
            Q_a  = cell(2,2)
            Qf_a = cell(2,2)
            N_a  = cell(2,1)

            Q_a[1, 1:end] = [Q, Oxu]
            Q_a[2, 1:end] = [Oux, R]

            Qf_a[1, 1:end] = [Qf, Oxu]
            Qf_a[2, 1:end] = [Oux, Ouu]

            N_a[1] = N
            N_a[2] = R

            # cell to matrix
            Q_a  = cell2mat(Q_a)
            Qf_a = cell2mat(Qf_a)
            R_a  = R0
            N_a  = cell2mat(N_a)

        elseif var == :y
            Q_a  = C_a' * Q0  * C_a
            Qf_a = C_a' * Qf0 * C_a
            R_a  = D'   * Q0  * D + R0
            N_a  = C_a' * Q0  * D
        end

        set_system(self, A_a, B_a, C_a, D)
        set_field(self, :Q=>Q_a, :Qf=>Qf_a, :R=>R_a, :N=>N_a)
    end

    function augmented_system_increment_tracking(self::model)
        # mode == 3
        #
        # x_a(k) = [x(k); x_u(k); r(k)]
        #
        # du(k) = u(k) - u(k-1)
        # x_u(k) = u(k-1)
        # r(k) = tracking reference

        A, B, C, D, nx, nu, ny, Q, Qf, R, N, Q0, Qf0, R0, var = 
        get_field(self, :A, :B, :C, :D, :nx, :nu, :ny, :Q, :Qf, :R, :N, :Q0, :Qf0, :R0, :var)

        # initialize
        A_a = cell(3,3)
        B_a = cell(3,1)
        C_a = cell(1,3)
        C_e = cell(1,3)

        Iu  = eye(nu)
        Iy  = eye(ny)
        Oxy = zeros(nx,ny)
        Oux = zeros(nu,nx)
        Ouy = zeros(nu,ny)
        Oyx = zeros(ny,nx)
        Oyu = zeros(ny,nu)
        Oyy = zeros(ny,ny)

        # augment system matrix
        A_a[1, 1:end] = [A,   B,  Oxy]
        A_a[2, 1:end] = [Oux, Iu, Ouy]
        A_a[3, 1:end] = [Oyx, Oyu, Iy]

        B_a[1] = B
        B_a[2] = Iu
        B_a[3] = Oyu

        C_a[1] = C
        C_a[2] = D
        C_a[3] = Oyy

        C_e[1] = -C
        C_e[2] = -D
        C_e[3] = Iy

        # convert the data type from cell to matrix
        A_a = cell2mat(A_a)
        B_a = cell2mat(B_a)
        C_a = cell2mat(C_a)
        C_e = cell2mat(C_e)

        # augment weight matrix
        if var == :x
            Q_a  = cell(3,3)
            Qf_a = cell(3,3)
            N_a  = cell(3,1)

            Q_a[1, 1:end]  = [Q,   N,  Oxy];
            Q_a[2, 1:end]  = [N',  R,  Ouy];
            Q_a[3, 1:end]  = [-C, -D,  Iy];

            Qf_a[1, 1:end] = [Qf,  N,   Oxy];
            Qf_a[2, 1:end] = [Oux, Ouu, Ouy];
            Qf_a[3, 1:end] = [-C, -D,   Iy];

            N_a[1] = N;
            N_a[2] = R;
            N_a[3] = Oyu;

            # cell to matrix
            Q_a  = cell2mat(Q_a)
            Qf_a = cell2mat(Qf_a)
            R_a  = R0
            N_a  = cell2mat(N_a)

        elseif var == :y
            Q_a  = C_e' * Q0  * C_e;
            Qf_a = C_e' * Qf0 * C_e;
            R_a  = D'   * Q0  * D + R0;
            N_a  = C_e' * Q0  * D;
        end

        set_system(self, A_a, B_a, C_a, D)
        set_field(self, :Q=>Q_a, :Qf=>Qf_a, :R=>R_a, :N=>N_a)
    end

    function augmented_state(self::model, x::Vector{Float64}, x_u::Vector{Float64}, ref::Vector{Float64})
        mode = get_field(self, :mode)

        if mode == 0
            nothing

        elseif mode == 1
            x = [x; ref]

        elseif  mode == 2
            # x_u(k) = u(k-1)
            x = [x; x_u]

        elseif mode == 3
            # x_u(k) = u(k-1)
            x = [x; x_u; ref]
        end

        return x
    end

    function unaugmented_state(self::model, x::Vector{Float64})
        mode, nx, nu, ny = get_field(self, :mode, :nx, :nu, :ny)

        if mode == 0
            ref = zeros(ny)
            x_u = zeros(nu)

        elseif mode == 1
            ref = x[1+nx-ny:end]
            x_u = zeros(nu)
            x   = x[1:nx-ny]

        elseif mode == 2
            ref = zeros(ny)
            x_u = x[1+nx-nu:end]
            x   = x[1:nx-nu]

        elseif mode == 3
            ref = x[1+nx-ny:end]
            x_u = x[1+nx-nu-ny:nx-ny]
            x   = x[1:nx-nu-ny]
        end
        
        return x, x_u
    end

    function unaugmented_state_trajectory(self::model, X::Matrix{Float64}, Y::Matrix{Float64}, U::Matrix{Float64})
        mode, nx, nu, ny = get_field(self, :mode, :nx, :nu, :ny)

        if mode == 0
            du = zeros(size(U))
            ref = zeros(size(Y))
            x_u = U
            x = X
            
        elseif mode == 1
            du = zeros(size(U))
            ref = X[1:end-1, 1+nx-ny:end]
            x_u = U
            x = X[:, 1:nx-ny]

        elseif mode == 2
            du = U
            ref = zeros(size(Y))
            x_u = X[2:end, 1+nx-nu:end]
            x   = X[:, 1:nx-nu]

        elseif mode == 3
            du  = U
            ref = X[1:end-1, 1+nx-ny:end]
            x_u = X[2:end, 1+nx-nu-ny:nx-ny]
            x   = X[:, 1:nx-nu-ny]
        end
        
        return x, x_u, ref, du
    end

    function object_function_matrix(self::model)
        # x(k+1) = A * x(k) + B * u(k)
        # y(k)   = C * x(k) + D * u(k)
        # J = xf'*Qf*xf + integral(x'*Q*x + u'*R*u + 2*x'*N*u)

        A, B, Q, Qf, R, N, RH = get_field(self, :A, :B, :Q, :Qf, :R, :N, :receding_horizon)

        # initialize Parameters
        # dynamics
        PHI   = cell(RH,1)
        gamma = cell(RH,1)
        GAMMA = cell(RH,RH)

        Q̄ = cell(RH,RH)
        R̄ = cell(RH,RH)
        N̄ = cell(RH,RH)

        # matrixization
        # dynamics
        PHI[1] = A
        gamma[1] = B 

        for i = 2:RH
            PHI[i]   = A * PHI[i-1]
            gamma[i] = A * gamma[i-1]
        end

        for i = 1:RH
            GAMMA[i:end, i] = gamma[1:end-i+1]
        end

        # diagonalization
        cfill_diag(Q̄, Q)
        cfill_diag(R̄, R)
        cfill_diag(N̄, N)

        Q̄[end, end] = Qf

        # convert the data type from cell to matrix
        cfill_empty(GAMMA, zeros(size(B)))
        cfill_empty(Q̄, zeros(size(Q)))
        cfill_empty(R̄, zeros(size(R)))
        cfill_empty(N̄, zeros(size(N)))

        GAMMA = cell2mat(GAMMA)
        PHI   = cell2mat(PHI)
        Q̄     = cell2mat(Q̄)
        R̄     = cell2mat(R̄)
        N̄     = cell2mat(N̄)

        # QP solver problem
        H = R̄ + GAMMA' * Q̄ * GAMMA + GAMMA' * N̄;
        F = 2 * GAMMA' * Q̄ * PHI + N̄' * PHI;
        
        set_field(self, :GAMMA=>GAMMA, :PHI=>PHI, :H=>H, :F=>F)
    end

    # mode == 0
    function constraint_matrix(self::model)
        C, D, nx, nu, ny, ymin, ymax, umin, umax, RH = 
        get_field(self, :C, :D, :nx, :nu, :ny, :ymin, :ymax, :umin, :umax, :receding_horizon)

        # initialize Parameters
        # constraint
        M̄ = cell(RH+1,RH)
        Ē = cell(RH+1,RH)
        b̄ = cell(RH+1,1)

        Iu = eye(nu)
        Oux = zeros(nu,nx)
        Oyu = zeros(ny,nu)

        Ox = [Oux; Oux]
        Ou = [Oyu; Oyu]

        # discretization
        # time step k = 0
        E0 = [Iu; -Iu]
        b0 = [umax; -umin]

        # time step k = i
        Mi = [Oux; Oux; C; -C]
        Ei = [Iu; -Iu; D; -D]
        bi = [umax; -umin; ymax; -ymin]

        # time step k = N
        Mn = [C; -C]
        bn = [ymax; -ymin]

        # diagonalization
        cfill_diag(M̄, Mi, -1)
        cfill_diag(Ē, Ei)

        M̄[end, end] = Mn
        Ē[1, 1]     = E0

        b̄[1]        = b0
        b̄[2:end-1] .= [bi]
        b̄[end]      = bn
        
        # convert the data type from cell to matrix
        M̄[1, 1:end]     .= [Ox]
        M̄[end, 1:end-1] .= [zeros(size(Mn))]

        Ē[1, 2:end]     .= [zeros(size(E0))]
        Ē[end, 1:end]   .= [Ou]

        cfill_empty(M̄, zeros(size(Mi)))
        cfill_empty(Ē, zeros(size(Ei)))

        M̄ = cell2mat(M̄)
        Ē = cell2mat(Ē)
        b̄ = cell2mat(b̄)

        set_field(self, :M̄=>M̄, :Ē=>Ē, :b̄=>b̄)
    end

    # mode == 1
    function constraint_matrix_tracking(self::model)
        C, D, nx, nu, ny, ymin, ymax, umin, umax, RH = 
        get_field(self, :C, :D, :nx, :nu, :ny, :ymin, :ymax, :umin, :umax, :receding_horizon)

        # initialize Parameters
        # constraint
        M̄ = cell(RH+1,RH)
        Ē = cell(RH+1,RH)
        b̄ = cell(RH+1,1)

        Iu = eye(nu)
        Oux = zeros(nu,nx)
        Ouy = zeros(nu,ny)
        Oyy = zeros(ny,ny)
        Oyu = zeros(ny,nu)

        Ox = [Oux Ouy; 
              Oux Ouy]

        Ou = [Oyu; Oyu]

        # discretization
        # time step k = 0
        E0 = [Iu; -Iu]
        b0 = [umax; -umin]

        # time step k = i
        Mi = [Oux Ouy;
              Oux Ouy;
                C Oyy;
               -C Oyy]

        Ei = [Iu; -Iu; D; -D]

        bi = [umax; -umin; ymax; -ymin]

        # time step k = N
        Mn = [C Oyy;
             -C Oyy]

        bn = [ymax; -ymin]

        # diagonalization
        cfill_diag(M̄, Mi, -1)
        cfill_diag(Ē, Ei)

        M̄[end, end] = Mn
        Ē[1, 1]     = E0

        b̄[1]        = b0
        b̄[2:end-1] .= [bi]
        b̄[end]      = bn
        
        # convert the data type from cell to matrix
        M̄[1, 1:end]     .= [Ox]
        M̄[end, 1:end-1] .= [zeros(size(Mn))]

        Ē[1, 2:end]     .= [zeros(size(E0))]
        Ē[end, 1:end]   .= [Ou]

        cfill_empty(M̄, zeros(size(Mi)))
        cfill_empty(Ē, zeros(size(Ei)))

        M̄ = cell2mat(M̄)
        Ē = cell2mat(Ē)
        b̄ = cell2mat(b̄)

        set_field(self, :M̄=>M̄, :Ē=>Ē, :b̄=>b̄)
    end

    
    # mode == 2
    function constraint_matrix_increment(self::model)
        C, D, nx, nu, ny, ymin, ymax, umin, umax, dumin, dumax, RH = 
        get_field(self, :C, :D, :nx, :nu, :ny, :ymin, :ymax, :umin, :umax, :dumin, :dumax, :receding_horizon)

        # initialize Parameters
        # constraint
        M̄ = cell(RH+1,RH)
        Ē = cell(RH+1,RH)
        b̄ = cell(RH+1,1)

        Iu = eye(nu)
        Oux = zeros(nu,nx)
        Ouu = zeros(nu,nu)
        Oyu = zeros(ny,nu)

        Ox = [Oux Ouu; 
              Oux Ouu;
              Oux Ouu;
              Oux Ouu]

        Ou = [Oyu; Oyu]

        # discretization
        # time step k = 0
        E0 = [Iu; -Iu; Ouu; Ouu]
                
        b0 = [dumax; -dumin; umax; -umin]

        # time step k = i
        Mi = [Oux Ouu;
              Oux Ouu;
              Oux  Iu;
              Oux -Iu;
                C   D;
               -C  -D]

        Ei = [Iu; -Iu; Ouu; Ouu; D; -D]
            
        bi = [dumax; -dumin; umax; -umin; ymax; -ymin]

        # time step k = N
        Mn = [C  D;
             -C -D]
       
        bn = [ymax; -ymin]

        # diagonalization
        cfill_diag(M̄, Mi, -1)
        cfill_diag(Ē, Ei)

        M̄[end, end] = Mn
        Ē[1, 1]     = E0

        b̄[1]        = b0
        b̄[2:end-1] .= [bi]
        b̄[end]      = bn
        
        # convert the data type from cell to matrix
        M̄[1, 1:end]     .= [Ox]
        M̄[end, 1:end-1] .= [zeros(size(Mn))]

        Ē[1, 2:end]     .= [zeros(size(E0))]
        Ē[end, 1:end]   .= [Ou]

        cfill_empty(M̄, zeros(size(Mi)))
        cfill_empty(Ē, zeros(size(Ei)))

        M̄ = cell2mat(M̄)
        Ē = cell2mat(Ē)
        b̄ = cell2mat(b̄)

        set_field(self, :M̄=>M̄, :Ē=>Ē, :b̄=>b̄)
    end

    # mode == 3
    function constraint_matrix_increment_tracking(self::model)
        C, D, nx, nu, ny, ymin, ymax, umin, umax, dumin, dumax, RH = 
        get_field(self, :C, :D, :nx, :nu, :ny, :ymin, :ymax, :umin, :umax, :dumin, :dumax, :receding_horizon)

        # initialize Parameters
        # constraint
        M̄ = cell(RH+1,RH)
        Ē = cell(RH+1,RH)
        b̄ = cell(RH+1,1)

        Iu  = eye(nu)
        Oux = zeros(nu,nx)
        Ouu = zeros(nu,nu)
        Ouy = zeros(nu,ny)
        Oyy = zeros(ny,ny)
        Oyu = zeros(ny,nu)

        Ox = [Oux Ouu Ouy;
              Oux Ouu Ouy;
              Oux Ouu Ouy;
              Oux Ouu Ouy]

        Ou = [Oyu; Oyu]

        # discretization
        # time step k = 0
        E0 = [Iu; -Iu; Ouu; Ouu]
                
        b0 = [dumax; -dumin; umax; -umin]

        # time step k = i
        Mi = [Oux Ouu Ouy;
              Oux Ouu Ouy;
              Oux  Iu Ouy;
              Oux -Iu Ouy;
                C   D Oyy;
               -C  -D Oyy]

        Ei = [Iu; -Iu; Ouu; Ouu; D; -D]
      
        bi = [dumax; -dumin; umax; -umin; ymax; -ymin]

        # time step k = N
        Mn = [C  D Oyy;
             -C -D Oyy]
       
        bn = [ymax; -ymin]
   
        # diagonalization
        cfill_diag(M̄, Mi, -1)
        cfill_diag(Ē, Ei)

        M̄[end, end] = Mn
        Ē[1, 1]     = E0

        b̄[1]        = b0
        b̄[2:end-1] .= [bi]
        b̄[end]      = bn

        # convert the data type from cell to matrix
        M̄[1, 1:end]     .= [Ox]
        M̄[end, 1:end-1] .= [zeros(size(Mn))]

        Ē[1, 2:end]     .= [zeros(size(E0))]
        Ē[end, 1:end]   .= [Ou]

        cfill_empty(M̄, zeros(size(Mi)))
        cfill_empty(Ē, zeros(size(Ei)))

        M̄ = cell2mat(M̄)
        Ē = cell2mat(Ē)
        b̄ = cell2mat(b̄)

        set_field(self, :M̄=>M̄, :Ē=>Ē, :b̄=>b̄)
    end

    function optimize(self::model, x_t::Vector{Float64})
        # function QP Optimize(x0,t)
        # input  : initial state & time
        # output : optimal control input
        # #
        # Implements the quadratic programming problem based on the provided mathematical model.
        # Minimize:
        #     J = 2 * x_t' * F' * u + u' * H * u
        # Subject to:
        #     (M̄ * Γ + Ē) * u <= b̄ - M̄ * Φ * x_t

        GAMMA, PHI, H, F, M̄, Ē, b̄, nu, RH, is_silent = get_field(self, :GAMMA, :PHI, :H, :F, :M̄, :Ē, :b̄, :nu, :receding_horizon, :is_silent)

        f = 2 * (x_t' * F')

        A = M̄ * GAMMA + Ē
        b = b̄ - M̄ * PHI * x_t

        # optimization model with JuMP and IPOPT
        opt_model = Model(OSQP.Optimizer)
        is_silent && set_silent(opt_model)

        # u = u_(t:t+N-1)
        @variable(opt_model, u[1:(nu * RH)]) # optimal control input
        
        @objective(opt_model, Min, 0.5 * dot(u, H * u) + dot(f, u))
        @constraint(opt_model, A * u .<= b)

        # optimization 
        optimize!(opt_model)

        if termination_status(opt_model) == MOI.OPTIMAL
            # optimal input
            opt_u = value.(u)[1:nu]
            cost = objective_value(opt_model)

            return opt_u, cost
        else
            error("Optimization did not converge to a solution.")
        end
    end

    function discretization_base(self::model)
        constraint_matrix(self::model)
        object_function_matrix(self::model)
    end

    function discretization_tracking(self::model)
        constraint_matrix_tracking(self::model)
        augmented_system_tracking(self::model)
        object_function_matrix(self::model)
    end

    function discretization_increment(self::model)
        constraint_matrix_increment(self::model)
        augmented_system_increment(self::model)
        object_function_matrix(self::model)
    end

    function discretization_increment_tracking(self::model)
        constraint_matrix_increment_tracking(self::model)
        augmented_system_increment_tracking(self::model)
        object_function_matrix(self::model)
    end

    discretization_mode = Dict(
        0 => discretization_base,
        1 => discretization_tracking,
        2 => discretization_increment,
        3 => discretization_increment_tracking
    )

end # module QP
