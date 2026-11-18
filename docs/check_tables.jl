#!/usr/bin/env julia
# docs/check_tables.jl — "every published number has a source" gate.
#
# Run:  julia docs/check_tables.jl
# Exit: 0 = pass, 1 = problems.

const _TABLES_DOCS = @__DIR__
const _TABLES_ROOT = dirname(_TABLES_DOCS)
const _VERIFICATION_PAGE = joinpath(_TABLES_DOCS, "src", "numerical_verification.md")
const _BENCHMARK_DIR = joinpath(_TABLES_ROOT, "benchmark")

"""
    reproduction_section(path = _VERIFICATION_PAGE) -> String

Extract `## 8. Reproducing every number` up to the next `##` heading.
"""
function reproduction_section(path = _VERIFICATION_PAGE)
    lines = readlines(path)
    start = findfirst(l -> startswith(l, "## 8."), lines)
    start === nothing && error("no `## 8.` section found in $path")
    stop = length(lines)
    for i in (start + 1):length(lines)
        if startswith(lines[i], "## ")
            stop = i - 1
            break
        end
    end
    return join(lines[start:stop], '\n')
end

"""
    source_paths(section) -> Vector{String}

Repo-relative `.jl` paths cited in backticks inside `section`.
"""
function source_paths(section)
    paths = String[]
    for m in eachmatch(r"`([^`]+\.jl)`", section)
        push!(paths, replace(m.captures[1], '\\' => '/'))
    end
    return unique(paths)
end

"""
    check_source_paths() -> Vector{String}

Verify every `.jl` file cited in §8 exists on disk.
"""
function check_source_paths()
    problems = String[]
    for path in source_paths(reproduction_section())
        if !isfile(joinpath(_TABLES_ROOT, path))
            push!(problems, "reproduction table cites `$path`, which does not exist")
        end
    end
    return problems
end

"""
    check_benchmark_coverage() -> Vector{String}

Verify every benchmark `.jl` script under `benchmark/` is cited in `numerical_verification.md` §8.
"""
function check_benchmark_coverage()
    isdir(_BENCHMARK_DIR) || return String[]
    section = reproduction_section()
    problems = String[]
    for script in readdir(_BENCHMARK_DIR)
        endswith(script, ".jl") || continue
        if !occursin(script, section)
            push!(
                problems,
                "benchmark/$script produces numbers that no page cites; add it to numerical_verification.md §8",
            )
        end
    end
    return problems
end

check_tables() = vcat(check_source_paths(), check_benchmark_coverage())

if abspath(PROGRAM_FILE) == @__FILE__
    problems = check_tables()
    if isempty(problems)
        println(
            "check_tables: OK — $(length(source_paths(reproduction_section()))) cited sources, all present",
        )
        exit(0)
    else
        println("check_tables: $(length(problems)) problem(s):")
        foreach(p -> println("  • ", p), problems)
        exit(1)
    end
end
