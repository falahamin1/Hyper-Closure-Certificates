using JuMP
using MosekTools
using DynamicPolynomials
using MultivariatePolynomials
using LinearAlgebra
using TSSOS

eps = 10^(-5) # Small epsilon
sos_tol = 1
error = 5
#Example for the ten state finite model where augmented barrier fails
function bc_standard_custom(deg)
    @polyvar x1 x2 x3
    vars = [x1, x2, x3]

    # Define optimization model
    model = Model(optimizer_with_attributes(Mosek.Optimizer))
    set_optimizer_attribute(model, MOI.Silent(), true)

    B, Bc, Bb = add_poly!(model, vars, deg)  # Generate polynomial template

    # Ensure B is treated as a polynomial
    # B_poly = B
    
    # Enforce constraints using B_poly
    model, _ = add_psatz!(model, B - eps, vars, [x1 - 0, 0 - x1,x2 - 5, 5 - x2,x3 - 2, 2 - x3 ], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)

    model, _ = add_psatz!(model, B - eps, vars, [x1 - 0, 0 - x1,x2 - 8, 8 - x2,x3 - 4, 4 - x3 ], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)

    # # Unsafe set constraints
    for x in 0:10
        model, _ = add_psatz!(model, -B, vars, [x1 - 2, 2 - x1,x2 - 10, 10 - x2,x3 - x, x - x3], [], div(deg+sos_tol,2),
                              QUIET=true, CS=false, TS=false, Groebnerbasis=true)
        model, _ = add_psatz!(model, -B, vars, [x1 - 4, 4 - x1,x2 - 7, 7 - x2,x3 - x, x - x3], [], div(deg+sos_tol,2),
                              QUIET=true, CS=false, TS=false, Groebnerbasis=true)
    end

    # # # Define strictly positive τ variables
    # @variable(model, τ1 ≥ eps)
    # @variable(model, τ2 ≥ eps)
    f1 = [x1 + 1, x2 + 1, x3]
    Bf1 = B(vars => f1)
    # # Lyapunov-type constraints
    model, _ = add_psatz!(model, Bf1 - 0.7 * B, vars, [x1 - 0, 1 - x1,x2 - 5, 6 - x2,x3 - 2, 2 - x3], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)
    f2 = [x1 + 3, x2 + 1, x3]
    Bf2 = B(vars => f2)
    model, _ = add_psatz!(model, Bf2 - 0.9 * B, vars, [x1 - 0, 0 - x1,x2 - 8, 8 - x2,x3 - 4, 4 - x3], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)
    model, _ = add_psatz!(model, Bf2 - 0.9 * B, vars, [x1 - 3, 3 - x1,x2 - 9, 9 - x2,x3 - 4, 4 - x3], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)
    # model, _ = add_psatz!(model, B_poly(vars => [2,4,2]) - τ2 * B_poly(vars => [0,3,2]), vars, [], [], div(deg+sos_tol,2),
    #                       QUIET=true, CS=false, TS=false, Groebnerbasis=true)

    optimize!(model)
    status = termination_status(model)

    Bc = value.(Bc)
    for i = eachindex(Bc)
        Bc[i] = round(Bc[i]; digits = error) # round to order of error
    end

    B_final = sum(Bc[i] * Bb[i] for i in eachindex(Bc))

    if status == MOI.OPTIMAL
        println("\nOptimized Barrier Certificate B(x1, x2, x3):")
        println(B_final)
    else
        println("\nWarning: Optimization did not converge to an optimal solution.")
        println("Status: ", status)
    end

    return status, B_final, Bc
end

function bc_standard_custom1(deg)
    @polyvar x1 x2 x3 x4
    vars = [x1, x2, x3, x4]

    # Define optimization model
    model = Model(optimizer_with_attributes(Mosek.Optimizer))
    set_optimizer_attribute(model, MOI.Silent(), true)

    B, Bc, Bb = add_poly!(model, vars, deg)  # Generate polynomial template

    # Ensure B is treated as a polynomial
    # B_poly = B
    
    
    model, _ = add_psatz!(model, B - eps, vars, [x1 - 0, 0 - x1,x2 - 4, 4 - x2,x3 - 1, 1 - x3, x4 - 3, 3-x4 ], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)

    model, _ = add_psatz!(model, B - eps, vars,  [x1 - 0, 0 - x1,x2 - 6, 6 - x2,x3 - 2, 2 - x3, x4 - 3, 3-x4 ], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)

    # # Unsafe set constraints
    for x in 0:8
        for y in 0:8
        model, _ = add_psatz!(model, -B, vars, [x1 - 1, 1 - x1,x2 - 7, 7 - x2,x3 - x, x - x3, y - x4, x4 - y], [], div(deg+sos_tol,2),
                              QUIET=true, CS=false, TS=false, Groebnerbasis=true)
        model, _ = add_psatz!(model, -B, vars, [x1 - 2, 2 - x1,x2 - 5, 5 - x2,x3 - x, x - x3, y - x4, x4 - y], [], div(deg+sos_tol,2),
                              QUIET=true, CS=false, TS=false, Groebnerbasis=true)
        end
    end

    # # # Define strictly positive τ variables
    # @variable(model, τ1 ≥ eps)
    # @variable(model, τ2 ≥ eps)
    f1 = [x1 + 1, x2 + 1, x3, x4]
    Bf1 = B(vars => f1)
    # # Lyapunov-type constraints
    model, _ = add_psatz!(model, B - 1.2 * Bf1, vars, [x1 - 0, 0 - x1,x2 - 4, 4 - x2,x3 - 1, 1 - x3, x4-3,3-x4], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)
    f2 = [x1 + 2, x2 + 3, x3, x4]
    Bf2 = B(vars => f2)
    model, _ = add_psatz!(model, B - 1.0 * Bf2, vars, [x1 - 1, 1 - x1,x2 - 5, 5 - x2,x3 - 1, 1 - x3, 3-x4, x4-3], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)

    f3 = [x1 + 2, x2 + 1, x3, x4]
    Bf3 = B(vars => f3)
    model, _ = add_psatz!(model, B - 1.0 * Bf3, vars, [x1 - 0, 0 - x1,x2 - 6, 6 - x2,x3 - 2, 2 - x3, 3-x4, x4-3], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)


    f4 = [x1 + 1, x2 + 1, x3, x4]
    Bf4 = B(vars => f4)
    model, _ = add_psatz!(model, B - 1.0 * Bf4, vars, [x1 - 2, 2 - x1,x2 - 7, 7 - x2,x3 - 2, 2 - x3, 3-x4, x4-3], [], div(deg+sos_tol,2),
                          QUIET=true, CS=false, TS=false, Groebnerbasis=true)
    # model, _ = add_psatz!(model, B_poly(vars => [2,4,2]) - τ2 * B_poly(vars => [0,3,2]), vars, [], [], div(deg+sos_tol,2),
    #                       QUIET=true, CS=false, TS=false, Groebnerbasis=true)

    optimize!(model)
    status = termination_status(model)

    Bc = value.(Bc)
    for i = eachindex(Bc)
        Bc[i] = round(Bc[i]; digits = error) # round to order of error
    end

    B_final = sum(Bc[i] * Bb[i] for i in eachindex(Bc))

    if status == MOI.OPTIMAL
        println("\nOptimized Barrier Certificate B(x1, x2, x3, x4):")
        println(B_final)
    else
        println("\nWarning: Optimization did not converge to an optimal solution.")
        println("Status: ", status)
    end

    return status, B_final, Bc
end

bc_standard_custom(3)
# bc_standard_custom1(3)