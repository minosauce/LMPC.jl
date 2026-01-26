include("UtilLib.jl")

module plot_result
    using ..LMPC, ..UtilLib, GLMakie

    export plot_cost, plot_optimal_input, plot_measurement

    function plot_cost(self::lmpc, testCase::String)
        simulation_time, t_dt, Cost = get_field(self, :simulation_time, :t_dt, :Cost)

        t = 1 : t_dt : (simulation_time-t_dt)

        fig = Figure()
        ax = Axis(fig[1, 1], title="Performance Index, ($testCase)", xlabel="Simulation time [sec]", ylabel="Cost")
        lines!(ax, t, Cost, linewidth=2.5)
        display(GLMakie.Screen(), fig)
    end

    function plot_optimal_input(self::lmpc, unit::String, labels::Vector{String}, testCase::String)

        u, du, simulation_time, t_dt, is_increment, nu, umin, umax, dumin, dumax = 
        get_field(self, :opt_u, :opt_du, :simulation_time, :t_dt, :is_increment, :nu, :umin, :umax, :dumin, :dumax)

        colors = [:red, :blue, :green]

        t = 1 : t_dt : (simulation_time-t_dt)

        fig = Figure(size=(800, 1000))

        ax = nothing
        if !is_increment
            # Plot all inputs in the first row
            ax_all = Axis(fig[1, 1], title="Control Inputs according to Wind Turbines, ($testCase)", xlabel="Time [s]", ylabel=unit)
            for i in 1:nu
                lines!(ax_all, t, u[i, :], label=labels[i], linewidth=2.5, color=colors[i])
            end
            hlines!(ax_all, [umin[1], umax[1]], color=:red, linestyle=:dash, linewidth=1)
            ylims!(ax_all, umin[1] -5.0, umax[1] + 5.0)
            axislegend(ax_all)
            
            # Plot each input in separate rows
            for i in 1:nu
                ax = Axis(fig[i + 1, 1], title="Control Input $i", xlabel="Time [s]", ylabel=unit)
                lines!(ax, t, u[i, :], label=labels[i], linewidth=2.5, color=colors[i])
                hlines!(ax, [umin[i], umax[i]], color=:red, linestyle=:dash, linewidth=1)
                ylims!(ax, umin[i] -5.0, umax[i] + 5.0)
                axislegend(ax)
            end
                        

        else
            # Plot all inputs in the first row
            ax_all = Axis(fig[1, 1], title="Control Inputs according to Wind Turbines, ($testCase)", xlabel="Time [s]", ylabel=unit)
            for i in 1:nu
                lines!(ax_all, t, u[i, :], label=labels[i], linewidth=2.5, color=colors[i])
            end
            hlines!(ax_all, [umin[1], umax[1]], color=:red, linestyle=:dash, linewidth=1)
            axislegend(ax_all)

            # Plot incremental inputs in separate rows
            for i in 1:nu
                ax = Axis(fig[i + 1, 1], title="Incremental Input $i", xlabel="Time [s]", ylabel="d$unit")
                lines!(ax, t, du[i, :], label=labels[i], linewidth=2.5, color=colors[i])
                hlines!(ax, [dumin[i], dumax[i]], color=:red, linestyle=:dash, linewidth=1)
                axislegend(ax)
            end

        end

        # Display the figure
        display(GLMakie.Screen(), fig)

    end

    function plot_measurement(self::lmpc, unit::String, labels::Vector{String}, testCase::String)
        # Extract necessary fields
        y, simulation_time, t_dt, is_tracking, tracking_ref, ny = 
        get_field(self, :opt_y, :simulation_time, :t_dt, :is_tracking, :tracking_ref, :ny)

        colors = [:red, :blue, :green]

        # Time vector
        t = 1:t_dt:(simulation_time - t_dt)

        # Compute total power (sum of measurements across dimensions)
        total_power = sum(y, dims=1)
        total_y_min = minimum(total_power)
        total_y_max = maximum(total_power)

        # Compute ymin and ymax directly from y
        y_min = minimum(y)  # Minimum value in y across all measurements
        y_max = maximum(y)  # Maximum value in y across all measurements

        # Create figure
        if !is_tracking
            # Case when tracking is not enabled
            fig = Figure(size=(1200, 600))

            # Plot measurements
            ax_measurement = Axis(fig[1, 1], title="Measurement Power by Each Wind Turbine, ($testCase)", xlabel="Time [s]", ylabel=unit)
            for i in 1:ny
                lines!(ax_measurement, t, y[i, :], label=labels[i], linewidth=2.5, color=colors[i])
            end
            #grid!(ax_measurement)
            ylims!(ax_measurement, y_min * 0.9, y_max * 1.1)

            # Plot total power
            ax_total_power = Axis(fig[2, 1], title="Total Power (WT1+WT2+WT3)", xlabel="Time [s]", ylabel=unit)
            lines!(ax_total_power, t, total_power[1, :], linewidth=2.5, label="Total Power")
            ylims!(ax_total_power, total_y_min * 0.9, total_y_max * 1.1)

            axislegend(ax_measurement)
            axislegend(ax_total_power)

        else
            # Case when tracking is enabled
            fig = Figure(size=(900, 1200))

            # Plot measurements and tracking references
            ax_measurement_ref = Axis(fig[1, 1], title="Measurements with Reference", xlabel="Time [s]", ylabel=unit)
            for i in 1:ny
                lines!(ax_measurement_ref, t, y[i, :], label=labels[i], linewidth=2.5)
                lines!(ax_measurement_ref, t, tracking_ref[i, :], color=:red, linestyle=:dash, label="Reference $i")
            end

            ylims!(ax_measurement_ref, y_min * 0.9, y_max * 1.1)

            # Plot total power
            ax_total_power = Axis(fig[2, 1], title="Total Power", xlabel="Time [s]", ylabel=unit)
            lines!(ax_total_power, t, total_power[1, :], linewidth=2.5, label="Total Power")
            ylims!(ax_total_power, total_y_min * 0.9, total_y_max * 1.1)

            # Plot individual measurements with references
            for i in 1:ny
                ax_individual = Axis(fig[i + 2, 1], title="Measurement $i with Reference", xlabel="Time [s]", ylabel=unit)
                lines!(ax_individual, t, y[i, :], label=labels[i], linewidth=2.5)
                lines!(ax_individual, t, tracking_ref[i, :], color=:red, linestyle=:dash, label="Reference $i")
                ylims!(ax_individual, minimum(y[i, :]) * 0.9, maximum(y[i, :]) * 1.1)
            end
        end

        # Display the figure
        display(GLMakie.Screen(), fig)
    end 
end