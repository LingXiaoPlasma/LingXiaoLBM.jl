#!/usr/bin/env julia
# docs/check_pages.jl — page- and module-registry gate.
#
# Run:  julia docs/check_pages.jl
# Exit: 0 = pass, 1 = problems.

const _PAGES_DIR = @__DIR__
const _REPO_ROOT = dirname(_PAGES_DIR)
const _SRC_ROOT = joinpath(_REPO_ROOT, "src")
const _DOCS_SRC = joinpath(_PAGES_DIR, "src")

"""
    documented_modules(path = "docs/src/api.md") -> Vector{String}

All `LingXiaoLBM.<Submodule>` entries listed across all `@autodocs` blocks in `api.md` (sorted, may
preserve duplicates if caller checks for them; see `documented_modules_raw`).
"""
function documented_modules_raw(path = joinpath(_DOCS_SRC, "api.md"))
    text = read(path, String)
    blocks = collect(eachmatch(r"```@autodocs\s*\n\s*Modules\s*=\s*\[(.*?)\]"s, text))
    isempty(blocks) && error("no `@autodocs ... Modules = [...]` block found in $path")
    mods = String[]
    for m in blocks
        for raw in split(m.captures[1], ',')
            entry = strip(raw)
            isempty(entry) && continue
            entry == "LingXiaoLBM" && continue
            startswith(entry, "LingXiaoLBM.") || continue
            push!(mods, entry[(length("LingXiaoLBM.") + 1):end])
        end
    end
    return mods
end

documented_modules(path = joinpath(_DOCS_SRC, "api.md")) = sort(unique(documented_modules_raw(path)))

"""
    source_modules(path = "src/LingXiaoLBM.jl") -> Vector{String}

Submodules imported via `using .<Name>` in `src/LingXiaoLBM.jl`.
"""
function source_modules(path = joinpath(_SRC_ROOT, "LingXiaoLBM.jl"))
    text = read(path, String)
    return sort(unique([m.captures[1] for m in eachmatch(r"^using \.([A-Za-z0-9_]+)\b"m, text)]))
end

"""
    registered_pages(path = "docs/make.jl") -> Vector{String}

Every `\"...md\"` target listed inside `pages = [...]` of `docs/make.jl`.
"""
function registered_pages(path = joinpath(_PAGES_DIR, "make.jl"))
    text = read(path, String)
    start = findfirst("pages = [", text)
    start === nothing && error("no `pages = [` block found in $path")
    block = text[first(start):end]
    return sort([m.captures[1] for m in eachmatch(r"\"([^\"]+\.md)\"", block)])
end

"""
    existing_pages(dir = "docs/src") -> Vector{String}

Every markdown page under `docs/src/`, relative to `docs/src/`.
"""
function existing_pages(dir = _DOCS_SRC)
    pages = String[]
    for (root, _, files) in walkdir(dir)
        for file in files
            endswith(file, ".md") || continue
            push!(pages, replace(relpath(joinpath(root, file), dir), '\\' => '/'))
        end
    end
    return sort(pages)
end

"""
    check_api_modules() -> Vector{String}

Verify `@autodocs` submodule list in `api.md` equals `source_modules()` with zero duplicates.
"""
function check_api_modules()
    problems = String[]
    raw_mods = documented_modules_raw()
    for name in unique(raw_mods)
        if count(==(name), raw_mods) > 1
            push!(problems, "module `LingXiaoLBM.$name` appears multiple times in docs/src/api.md `@autodocs` blocks")
        end
    end
    documented = sort(unique(raw_mods))
    actual = source_modules()
    for name in setdiff(actual, documented)
        push!(problems, "module `LingXiaoLBM.$name` is used in `src/LingXiaoLBM.jl` but missing from `docs/src/api.md`")
    end
    for name in setdiff(documented, actual)
        push!(problems, "module `LingXiaoLBM.$name` is listed in `docs/src/api.md` but not a submodule in `src/LingXiaoLBM.jl`")
    end
    return problems
end

"""
    check_page_registry() -> Vector{String}

Verify every markdown file under `docs/src/` is registered once in `docs/make.jl`.
"""
function check_page_registry()
    problems = String[]
    registered = registered_pages()
    existing = existing_pages()
    for page in setdiff(existing, registered)
        push!(problems, "page `docs/src/$page` exists but is not registered in `docs/make.jl`")
    end
    for page in setdiff(registered, existing)
        push!(problems, "page `$page` is registered in `docs/make.jl` but `docs/src/$page` does not exist")
    end
    for page in unique(registered)
        if count(==(page), registered) > 1
            push!(problems, "page `$page` is registered more than once in `docs/make.jl`")
        end
    end
    return problems
end

check_pages() = vcat(check_api_modules(), check_page_registry())

if abspath(PROGRAM_FILE) == @__FILE__
    problems = check_pages()
    if isempty(problems)
        println(
            "check_pages: OK — $(length(source_modules())) submodules documented, " *
                "$(length(existing_pages())) pages registered",
        )
        exit(0)
    else
        println("check_pages: $(length(problems)) problem(s):")
        foreach(p -> println("  • ", p), problems)
        exit(1)
    end
end
