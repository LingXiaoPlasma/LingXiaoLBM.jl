#!/usr/bin/env julia
# docs/check_api_coverage.jl — exported docstring coverage gate.
#
# Run:  julia --project=. docs/check_api_coverage.jl
#       julia --project=. docs/check_api_coverage.jl --list
# Exit: 0 = pass, 1 = missing docstrings or allowlist ceiling exceeded.

using LingXiaoLBM
using REPL

const ALLOWLIST_CEILING = 0
const ALLOWLIST_PATH = joinpath(@__DIR__, "api_allowlist.txt")

"""
    exported_names() -> Vector{Symbol}

All exported names of `LingXiaoLBM` (excluding root `:LingXiaoLBM`).
"""
exported_names() = sort([n for n in names(LingXiaoLBM) if Base.isexported(LingXiaoLBM, n) && n !== :LingXiaoLBM])

has_docstring(name::Symbol) =
    !occursin("no documentation found", lowercase(string(REPL.doc(Docs.Binding(LingXiaoLBM, name)))))

"""
    undocumented() -> Vector{Symbol}

Exported names whose docstring lookup resolves to the missing stub.
"""
undocumented() = [n for n in exported_names() if !has_docstring(n)]

"""
    read_allowlist(path = ALLOWLIST_PATH) -> Vector{Symbol}

Parse `name  # justification`. Absent file means an empty allowlist.
"""
function read_allowlist(path = ALLOWLIST_PATH)
    isfile(path) || return Symbol[]
    syms = Symbol[]
    for line in readlines(path)
        stripped = strip(line)
        (isempty(stripped) || startswith(stripped, "#")) && continue
        m = match(r"^([A-Za-z_][A-Za-z0-9_!]*)\s*#\s*(\S.*)$", stripped)
        m === nothing && error("malformed allowlist entry (needs `name # justification`): \"$stripped\"")
        push!(syms, Symbol(m.captures[1]))
    end
    return syms
end

"""
    explicit_docs_symbols(path = "docs/src/api.md") -> Vector{Symbol}

Every symbol explicitly named inside `@docs` blocks in `api.md`.
"""
function explicit_docs_symbols(path = joinpath(@__DIR__, "src", "api.md"))
    isfile(path) || return Symbol[]
    text = read(path, String)
    syms = Symbol[]
    for block in eachmatch(r"```@docs\s*\n(.*?)```"s, text)
        for line in split(block.captures[1], '\n')
            entry = strip(line)
            (isempty(entry) || startswith(entry, "#")) && continue
            occursin(r"^[A-Za-z_][A-Za-z0-9_!]*$", entry) || continue
            push!(syms, Symbol(entry))
        end
    end
    return syms
end

"""
    check_api_coverage() -> Vector{String}

Return docstring coverage problems (empty = pass).
"""
function check_api_coverage()
    problems = String[]
    covered = exported_names()
    missing_syms = undocumented()
    allow = read_allowlist()

    if length(allow) > ALLOWLIST_CEILING
        push!(problems, "api_allowlist.txt has $(length(allow)) entries, ceiling is $ALLOWLIST_CEILING")
    end

    for n in setdiff(missing_syms, allow)
        push!(problems, "exported without a docstring and not allowlisted: `$n`")
    end
    for n in setdiff(allow, missing_syms)
        push!(problems, "allowlisted but already documented (remove it): `$n`")
    end

    for n in explicit_docs_symbols()
        if !(n in covered)
            push!(problems, "`@docs` in api.md names `$n`, which is not an exported symbol")
        elseif !has_docstring(n)
            push!(problems, "`@docs` in api.md names `$n`, which has no docstring")
        end
    end

    return problems
end

if abspath(PROGRAM_FILE) == @__FILE__
    if "--list" in ARGS
        miss = undocumented()
        println("undocumented exported names ($(length(miss))):")
        foreach(n -> println("  ", n), miss)
        println("\nexported: $(length(exported_names()))")
        exit(0)
    else
        problems = check_api_coverage()
        if isempty(problems)
            n_exp = length(exported_names())
            n_miss = length(undocumented())
            println("check_api_coverage: OK — $(n_exp - n_miss) of $(n_exp) exported names documented")
            exit(0)
        else
            println("check_api_coverage: $(length(problems)) problem(s):")
            foreach(p -> println("  • ", p), problems)
            exit(1)
        end
    end
end
