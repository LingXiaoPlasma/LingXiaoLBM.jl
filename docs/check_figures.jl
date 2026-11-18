#!/usr/bin/env julia
# docs/check_figures.jl — figure provenance verification gate.
#
# Run:  julia --project=. docs/check_figures.jl
# Exit: 0 = pass, 1 = problems.

include(joinpath(@__DIR__, "figure_manifest.jl"))

const REGENERATE_COMMAND = "julia --project=docs docs/generate_figures.jl"

"""
    declared_pngs() -> Vector{String}

PNG basenames (without extension) currently present under `docs/src/assets/figures/`.
"""
function declared_pngs()
    isdir(FIGURES_DIR) || return String[]
    return sort([replace(f, ".png" => "") for f in readdir(FIGURES_DIR) if endswith(f, ".png")])
end

"""
    check_figures() -> Vector{String}

Run all figure provenance checks and return any problems (empty = pass).
"""
function check_figures()
    problems = String[]
    data = read_manifest()
    figures = data["figures"]

    if isempty(figures)
        return ["docs/figures.toml has no entries — run: $REGENERATE_COMMAND"]
    end

    for name in sort(collect(keys(figures)))
        entry = figures[name]
        png = joinpath(FIGURES_DIR, name * ".png")

        if !isfile(png)
            push!(
                problems,
                "$name: manifest entry exists but $(relpath(png, REPO_ROOT)) is missing — run: $REGENERATE_COMMAND",
            )
            continue
        end

        actual_png = file_sha(png)
        if string(entry["png_sha"]) != actual_png
            push!(
                problems,
                "$name: PNG hash differs from manifest (edited or truncated) — run: $REGENERATE_COMMAND",
            )
        end

        sources = Vector{String}(entry["sources"])
        for src in sources
            if !isfile(repo_path(src))
                push!(
                    problems,
                    "$name: declared source `$src` no longer exists — update figure or manifest",
                )
            end
        end
        if sources_hash(sources) != string(entry["sources_hash"])
            recorded = get(entry, "source_shas", Dict{String, Any}())
            changed = [
                s for s in sources if !isfile(repo_path(s)) || source_sha(repo_path(s)) != get(recorded, s, "")
            ]
            detail = isempty(changed) ? join(sources, ", ") : join(changed, ", ")
            push!(
                problems,
                "$name: stale — inputs changed since generation ($detail). Re-run: $REGENERATE_COMMAND",
            )
        end
    end

    for png in declared_pngs()
        if !haskey(figures, png)
            push!(
                problems,
                "$(png).png has no manifest entry, so nothing proves it matches current code — " *
                    "add it to generate_figures.jl and run: $REGENERATE_COMMAND",
            )
        end
    end

    recorded = get(data["meta"], "fingerprints_sha", "missing")
    current = source_sha(FINGERPRINT_FILE)
    if recorded != current
        push!(
            problems,
            "test/reference_fingerprints.jl changed since figures were generated — re-run: $REGENERATE_COMMAND",
        )
    end

    return problems
end

if abspath(PROGRAM_FILE) == @__FILE__
    problems = check_figures()
    if isempty(problems)
        println(
            "check_figures: OK — $(length(read_manifest()["figures"])) figures, " *
                "$(length(declared_pngs())) PNGs, all inputs unchanged",
        )
        exit(0)
    else
        println("check_figures: $(length(problems)) problem(s):")
        foreach(p -> println("  • ", p), problems)
        exit(1)
    end
end
