# docs/figure_manifest.jl — provenance bookkeeping for the committed figures.
#
# Figures under docs/src/assets/figures/ are committed to git and are NOT
# regenerated in CI: running full physics demos on every docs build is expensive.
# Each figure carries a manifest entry recording:
#
#   * which repository files determine it (`sources`),
#   * SHA-256 hashes of those inputs at generation time (`source_shas`, `sources_hash`),
#   * the SHA-256 hash of the PNG itself (`png_sha`),
#
# so `docs/check_figures.jl` proves in milliseconds that every figure still matches
# the current code. Never hand-edit `docs/figures.toml`.

using SHA: sha256
using TOML

const FIGURES_DIR = joinpath(@__DIR__, "src", "assets", "figures")
const FIGURE_MANIFEST = joinpath(@__DIR__, "figures.toml")
const REPO_ROOT = dirname(@__DIR__)

# Fingerprint regression lock: if this file moves, numerical results changed.
const FINGERPRINT_FILE = joinpath(REPO_ROOT, "test", "reference_fingerprints.jl")

"Absolute path for a repository-relative path used in the manifest."
repo_path(rel::AbstractString) = normpath(joinpath(REPO_ROOT, rel))

"SHA-256 of a file's raw bytes, or `\"missing\"` if absent. Used for PNGs."
function file_sha(path::AbstractString)
    isfile(path) || return "missing"
    return bytes2hex(sha256(read(path)))
end

"""
    source_sha(path) -> String

SHA-256 of a text source with CRLF line endings normalized to LF, or `"missing"`.
"""
function source_sha(path::AbstractString)
    isfile(path) || return "missing"
    text = read(path, String)
    return bytes2hex(sha256(replace(text, "\r\n" => "\n")))
end

"""
    sources_hash(sources) -> String

Order-independent combined hash over the manifest's `sources` list.
"""
function sources_hash(sources)
    parts = sort(["$(rel):$(source_sha(repo_path(rel)))" for rel in sources])
    return bytes2hex(sha256(join(parts, '\n')))
end

"""
    figure_entry(; sources, params)

Build one manifest record before writing the PNG hash.
"""
function figure_entry(; sources::Vector{String}, params::AbstractString)
    shas = Dict{String, String}(rel => source_sha(repo_path(rel)) for rel in sources)
    return (;
        sources,
        source_shas = shas,
        sources_hash = sources_hash(sources),
        params,
        png_sha = "missing",
    )
end

"""
    read_manifest() -> Dict

Return parsed `docs/figures.toml`, or an empty skeleton when absent.
"""
function read_manifest()
    if !isfile(FIGURE_MANIFEST)
        return Dict{String, Any}("meta" => Dict{String, Any}(), "figures" => Dict{String, Any}())
    end
    data = TOML.parsefile(FIGURE_MANIFEST)
    haskey(data, "figures") || (data["figures"] = Dict{String, Any}())
    haskey(data, "meta") || (data["meta"] = Dict{String, Any}())
    return data
end

"""
    record_figure!(figures, name, sources, params)

Record or update one figure entry with its on-disk PNG hash.
"""
function record_figure!(
        figures::AbstractDict, name::AbstractString, sources::Vector{String}, params::AbstractString
    )
    entry = figure_entry(; sources, params)
    png = joinpath(FIGURES_DIR, name * ".png")
    entry = merge(entry, (; png_sha = file_sha(png)))
    figures[name] = Dict(string(k) => v for (k, v) in pairs(entry))
    return entry
end

"""
    write_manifest!(figures; generated_by)

Merge `figures` into `docs/figures.toml` and record generation environment metadata.
"""
function write_manifest!(figures::AbstractDict; generated_by::AbstractString)
    data = read_manifest()
    for (name, entry) in figures
        data["figures"][name] = entry
    end
    data["meta"]["generated_by"] = generated_by
    data["meta"]["julia"] = string(VERSION)
    data["meta"]["fingerprints_sha"] = source_sha(FINGERPRINT_FILE)
    open(FIGURE_MANIFEST, "w") do io
        TOML.print(io, data; sorted = true)
    end
    println(
        "  manifest updated: ",
        relpath(FIGURE_MANIFEST, REPO_ROOT),
        " (",
        length(data["figures"]),
        " figures)",
    )
    return FIGURE_MANIFEST
end
