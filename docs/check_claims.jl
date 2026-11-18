#!/usr/bin/env julia
# docs/check_claims.jl — claim, lattice-contract, and support-matrix audit.
#
# Run:  julia docs/check_claims.jl
# Exit: 0 = pass, 1 = problems.

const _DOCS_DIR = @__DIR__
const _DOC_SRC = joinpath(_DOCS_DIR, "src")
const _REPO = dirname(_DOCS_DIR)
const _SRC_DIR = joinpath(_REPO, "src")

# ---------------------------------------------------------------------------
# 1. Forbidden phrasing
# ---------------------------------------------------------------------------

const FORBIDDEN = Tuple{Regex, String}[
    (
        r"arbitrary[-\s]lattice"i,
        "compile-time VelocitySet{D,Q,FT} lattices listed in support_matrix.md §1",
    ),
    (
        r"unconditionally\s+stable"i,
        "explicit LBM subject to acoustic/fast-magnetosonic CFL and positivity bounds (compressible_and_shocks.md)",
    ),
    (
        r"exact\s+div\s*B\s*=\s*0\s+everywhere"i,
        "hyperbolic-parabolic Lattice-Dedner GLM damping or exact 1D Bx constancy (compressible_and_shocks.md §4)",
    ),
    (
        r"\badaptive\s+mesh\s+refinement\b"i,
        "uniform Cartesian grids UniformGrid{D,FT} in v0.1 (support_matrix.md §5)",
    ),
]

const CLAIM_SCAN_EXEMPT = ("support_matrix.md",)

"""
    check_forbidden_phrases() -> Vector{String}

Scan markdown documentation (excluding `support_matrix.md`) for overbroad claims.
"""
function check_forbidden_phrases()
    problems = String[]
    for (root, _, files) in walkdir(_DOC_SRC)
        for file in files
            endswith(file, ".md") || continue
            path = joinpath(root, file)
            rel = relpath(path, _DOC_SRC)
            any(rel == e || endswith(rel, e) for e in CLAIM_SCAN_EXEMPT) && continue
            for (i, line) in enumerate(readlines(path))
                for (re, instead) in FORBIDDEN
                    m = match(re, line)
                    m === nothing && continue
                    push!(
                        problems,
                        "$(rel):$(i): forbidden claim \"$(m.match)\"\n      write instead: $instead",
                    )
                end
            end
        end
    end
    return problems
end

# ---------------------------------------------------------------------------
# 2. Lattice contract
# ---------------------------------------------------------------------------

const LATTICE_CONTRACT_MARKER = r"<!--\s*LATTICE_CONTRACT:\s*([A-Za-z0-9_,\s]+)\s*-->"

"""
    parse_lattice_contract(path = "docs/src/support_matrix.md") -> Vector{String}

Read the machine-readable `LATTICE_CONTRACT` marker from `support_matrix.md`.
"""
function parse_lattice_contract(path = joinpath(_DOC_SRC, "support_matrix.md"))
    text = read(path, String)
    m = match(LATTICE_CONTRACT_MARKER, text)
    m === nothing && error("no LATTICE_CONTRACT marker found in $path")
    return sort(unique(strip.(split(m.captures[1], ','))))
end

"""
    instantiated_lattices(src_dir = "src") -> Vector{String}

Lattice constructor functions implemented in `src/core/Lattices.jl`.
"""
function instantiated_lattices(src_dir = _SRC_DIR)
    lpath = joinpath(src_dir, "core", "Lattices.jl")
    isfile(lpath) || error("missing $lpath")
    text = read(lpath, String)
    return sort(
        unique([m.captures[1] for m in eachmatch(r"^(?:function\s+)?(D\dQ\d+(?:_mag)?)\s*\("m, text)])
    )
end

"""
    check_lattice_contract() -> Vector{String}

Verify `support_matrix.md` publishes the exact lattice constructor set implemented in `src/`.
"""
function check_lattice_contract()
    problems = String[]
    published = parse_lattice_contract()
    actual = instantiated_lattices()
    isempty(actual) && return ["no lattice constructors found in src/core/Lattices.jl"]
    if published != actual
        push!(
            problems,
            "lattice contract mismatch: support_matrix.md publishes $(published), src/ implements $(actual)",
        )
    end
    return problems
end

# ---------------------------------------------------------------------------
# 3. Verified cells in support_matrix.md
# ---------------------------------------------------------------------------

is_table_row(line::AbstractString) = startswith(strip(line), "|")
split_cells(line::AbstractString) = split(strip(line), '|'; keepempty = true)[begin:(end - 1)]

"""
    check_verified_cells(path = "docs/src/support_matrix.md") -> Vector{String}

Every row of every table in `support_matrix.md` that has a `Verified` column must fill it.
"""
function check_verified_cells(path = joinpath(_DOC_SRC, "support_matrix.md"))
    problems = String[]
    lines = readlines(path)
    i = 1
    while i <= length(lines)
        is_table_row(lines[i]) || (i += 1; continue)
        header = split_cells(lines[i])
        verified_col = findfirst(c -> occursin("Verified", c), header)
        if verified_col === nothing
            i += 1
            continue
        end
        j = i + 2
        while j <= length(lines) && is_table_row(lines[j])
            cells = split_cells(lines[j])
            if verified_col > length(cells) || isempty(strip(cells[verified_col]))
                push!(
                    problems,
                    "$(relpath(path, _DOC_SRC)):$(j): row has empty `Verified` cell -> \"$(strip(lines[j]))\"",
                )
            end
            j += 1
        end
        i = j
    end
    return problems
end

check_claims() = vcat(check_forbidden_phrases(), check_lattice_contract(), check_verified_cells())

if abspath(PROGRAM_FILE) == @__FILE__
    problems = check_claims()
    if isempty(problems)
        println("check_claims: OK — 0 problems")
        exit(0)
    else
        println("check_claims: $(length(problems)) problem(s):")
        foreach(p -> println("  • ", p), problems)
        exit(1)
    end
end
