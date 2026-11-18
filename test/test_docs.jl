using REPL
using Test

const DOCS_CHECK_DIR = joinpath(@__DIR__, "..", "docs")
const DOCS_SRC_DIR = joinpath(DOCS_CHECK_DIR, "src")
const EXAMPLES_DIR = joinpath(@__DIR__, "..", "examples")

include(joinpath(DOCS_CHECK_DIR, "check_claims.jl"))
include(joinpath(DOCS_CHECK_DIR, "check_pages.jl"))
include(joinpath(DOCS_CHECK_DIR, "check_api_coverage.jl"))
include(joinpath(DOCS_CHECK_DIR, "check_tables.jl"))
include(joinpath(DOCS_CHECK_DIR, "check_figures.jl"))

"""
    julia_code_blocks(dir = DOCS_SRC_DIR) -> Vector{NamedTuple}

Every fenced block under `docs/src/` whose info string starts with `julia`.
"""
function julia_code_blocks(dir = DOCS_SRC_DIR)
    blocks = NamedTuple[]
    for (root, _, files) in walkdir(dir)
        for file in files
            endswith(file, ".md") || continue
            path = joinpath(root, file)
            rel = replace(relpath(path, dir), '\\' => '/')
            in_block = false
            is_julia = false
            start_line = 0
            buf = String[]
            for (i, line) in enumerate(readlines(path))
                if startswith(lstrip(line), "```")
                    if in_block
                        in_block = false
                        if is_julia
                            push!(blocks, (; file = rel, line = start_line, code = join(buf, '\n')))
                        end
                        buf = String[]
                    else
                        in_block = true
                        info = strip(replace(lstrip(line), "```" => ""; count = 1))
                        is_julia = startswith(info, "julia")
                        start_line = i
                        buf = String[]
                    end
                elseif in_block
                    push!(buf, line)
                end
            end
        end
    end
    return blocks
end

"""
    unparsable_blocks() -> Vector{String}

Detect `julia` documentation code blocks containing syntax errors.
"""
function unparsable_blocks()
    problems = String[]
    for block in julia_code_blocks()
        code = block.code
        occursin(r"(?m)^\s*pkg>", code) && continue
        isempty(strip(code)) && continue
        try
            Meta.parseall(code)
        catch err
            push!(problems, "$(block.file):$(block.line): snippet does not parse — " * sprint(showerror, err))
        end
    end
    return problems
end

"""
    unreferenced_examples() -> Vector{String}

Check that every runnable script under `examples/` is referenced from `docs/src/`.
"""
function unreferenced_examples()
    sources = String[]
    for (root, _, files) in walkdir(DOCS_SRC_DIR)
        for file in files
            endswith(file, ".md") && push!(sources, read(joinpath(root, file), String))
        end
    end
    readme = joinpath(dirname(DOCS_SRC_DIR), "..", "README.md")
    isfile(readme) && push!(sources, read(readme, String))

    problems = String[]
    for script in readdir(EXAMPLES_DIR)
        endswith(script, ".jl") || continue
        script == "example_utils.jl" && continue
        if !any(text -> occursin(script, text), sources)
            push!(problems, "examples/$script is not referenced by any page under docs/src/")
        end
    end
    return problems
end

"""
    missing_images(dir = DOCS_SRC_DIR) -> Vector{String}

Verify every local markdown image link `![alt](path)` resolves to a real file.
"""
function missing_images(dir = DOCS_SRC_DIR)
    problems = String[]
    for (root, _, files) in walkdir(dir)
        for file in files
            endswith(file, ".md") || continue
            path = joinpath(root, file)
            rel = replace(relpath(path, dir), '\\' => '/')
            for (i, line) in enumerate(readlines(path))
                for m in eachmatch(r"!\[[^\]]*\]\(([^)\s]+)\)", line)
                    target = m.captures[1]
                    (startswith(target, "http") || startswith(target, "#")) && continue
                    resolved = normpath(joinpath(root, target))
                    if !isfile(resolved)
                        push!(problems, "$rel:$i: image `$target` does not exist")
                    end
                end
            end
        end
    end
    return problems
end

@testset "Documentation Integrity" begin
    @testset "Claims match the code" begin
        problems = check_claims()
        isempty(problems) || foreach(p -> @error("claim audit", p), problems)
        @test isempty(problems)
    end

    @testset "API and page registry" begin
        problems = check_pages()
        isempty(problems) || foreach(p -> @error("registry", p), problems)
        @test isempty(problems)
    end

    @testset "Exported names are documented" begin
        problems = check_api_coverage()
        isempty(problems) || foreach(p -> @error("docstring coverage", p), problems)
        @test isempty(problems)
        @test length(exported_names()) >= 200
    end

    @testset "Documentation snippets parse" begin
        problems = unparsable_blocks()
        isempty(problems) || foreach(p -> @error("snippet", p), problems)
        @test isempty(problems)
        @test length(julia_code_blocks()) >= 15
    end

    @testset "Examples are reachable from the docs" begin
        problems = unreferenced_examples()
        isempty(problems) || foreach(p -> @error("example", p), problems)
        @test isempty(problems)
    end

    @testset "Every published number has a source" begin
        problems = check_tables()
        isempty(problems) || foreach(p -> @error("tables", p), problems)
        @test isempty(problems)
    end

    @testset "Committed figures match the code" begin
        problems = check_figures()
        isempty(problems) || foreach(p -> @error("figure", p), problems)
        @test isempty(problems)
        @test length(read_manifest()["figures"]) >= 8
    end

    @testset "Source hashes are line-ending independent" begin
        mktempdir() do dir
            lf, crlf = joinpath(dir, "lf.jl"), joinpath(dir, "crlf.jl")
            write(lf, "a = 1\nb = 2\n")
            write(crlf, "a = 1\r\nb = 2\r\n")
            @test source_sha(lf) == source_sha(crlf)
            @test file_sha(lf) != file_sha(crlf)
        end
    end

    @testset "Embedded images exist" begin
        problems = missing_images()
        isempty(problems) || foreach(p -> @error("image", p), problems)
        @test isempty(problems)
    end
end
