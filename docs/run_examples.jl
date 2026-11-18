#!/usr/bin/env julia
# docs/run_examples.jl — smoke-test every runnable script under examples/.
#
# Run:  julia --startup-file=no --threads=1 --heap-size-hint=500M --project=. docs/run_examples.jl
# Exit: 0 = all scripts completed, 1 = failures.

const EXAMPLES_DIR = joinpath(dirname(@__DIR__), "examples")
const REPO_DIR = dirname(@__DIR__)
const PER_SCRIPT_TIMEOUT_S = 240
const WORKLOAD_TIMEOUT_S = 900

"""
    example_scripts(dir = EXAMPLES_DIR) -> Vector{String}

Every runnable script under `examples/`, excluding `example_utils.jl`.
"""
function example_scripts(dir = EXAMPLES_DIR)
    return sort([f for f in readdir(dir) if endswith(f, ".jl") && f != "example_utils.jl"])
end

function run_with_timeout(cmd, timeout_s; dir, log)
    runcmd = Cmd(setenv(cmd, "LBM_EXAMPLE_STEPS" => "2"); dir = dir)
    proc = run(pipeline(runcmd; stdout = log, stderr = log); wait = false)
    t0 = time()
    timed_out = false
    while !process_exited(proc)
        if time() - t0 > timeout_s
            timed_out = true
            kill(proc)
            sleep(0.5)
            break
        end
        sleep(0.2)
    end
    elapsed = time() - t0
    output = isfile(log) ? read(log, String) : ""
    ok = !timed_out && success(proc)
    return (; ok, timed_out, elapsed, output)
end

function main()
    julia = Base.julia_cmd()
    scripts = example_scripts()
    tmp = mktempdir()

    println(
        "Running $(length(scripts)) example scripts in smoke mode " *
            "(LBM_EXAMPLE_STEPS=2, timeout $(PER_SCRIPT_TIMEOUT_S) s each)",
    )
    println()
    println(rpad("script", 38), rpad("status", 12), "seconds")

    failures = String[]
    t_start = time()
    for script in scripts
        path = joinpath(EXAMPLES_DIR, script)
        cmd = `$julia --startup-file=no --threads=1 --heap-size-hint=500M --project=$(REPO_DIR) $path`
        log = joinpath(tmp, replace(script, ".jl" => ".log"))
        result = run_with_timeout(cmd, PER_SCRIPT_TIMEOUT_S; dir = tmp, log = log)
        status = result.timed_out ? "TIMEOUT" : (result.ok ? "ok" : "FAILED")
        println(rpad(script, 38), rpad(status, 12), round(result.elapsed; digits = 1))
        if !result.ok
            push!(failures, script)
            println("---- output of $script ----")
            println(last(result.output, min(length(result.output), 4000)))
            println("---------------------------")
        end
        if time() - t_start > WORKLOAD_TIMEOUT_S
            println("\nworkload budget of $(WORKLOAD_TIMEOUT_S) s exceeded after $script")
            append!(failures, setdiff(scripts, vcat(failures, [script])))
            break
        end
    end

    rm(tmp; force = true, recursive = true)
    println()
    return if isempty(failures)
        println(
            "run_examples: OK — $(length(scripts)) scripts completed in ",
            round(time() - t_start; digits = 1),
            " s",
        )
        exit(0)
    else
        println("run_examples: $(length(failures)) script(s) failed: ", join(failures, ", "))
        exit(1)
    end
end

main()
