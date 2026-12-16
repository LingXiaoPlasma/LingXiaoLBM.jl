using Documenter
using DocumenterVitepress
using LingXiaoLBM

# Figures under docs/src/assets/figures/ are committed and checked via SHA-256
# in `docs/check_figures.jl` rather than regenerated on every docs build.
# Regenerate explicitly via:
#   julia --project=docs docs/generate_figures.jl
if get(ENV, "GENERATE_DOCS_FIGURES", "false") == "true"
    @info "GENERATE_DOCS_FIGURES=true: regenerating documentation figures with CairoMakie..."
    include(joinpath(@__DIR__, "generate_figures.jl"))
end

figures_dir = joinpath(@__DIR__, "src", "assets", "figures")
if !isdir(figures_dir) || isempty(readdir(figures_dir))
    @warn "docs/src/assets/figures is empty; embedded images will not resolve. Run docs/generate_figures.jl."
end

makedocs(;
    modules = [LingXiaoLBM],
    authors = "Hongyang Zhou <hyzhou@umich.edu> and contributors",
    repo = Documenter.Remotes.GitHub("LingXiaoPlasma", "LingXiaoLBM.jl"),
    sitename = "LingXiaoLBM.jl",
    format = DocumenterVitepress.MarkdownVitepress(
        repo = "github.com/LingXiaoPlasma/LingXiaoLBM.jl",
        devbranch = "main",
        devurl = "dev",
    ),
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting_started.md",
        "Support Matrix" => "support_matrix.md",
        "Mathematical Formulation" => "mathematical_formulation.md",
        "Compressible & Shocks" => "compressible_and_shocks.md",
        "Boundaries & Obstacles" => "boundaries_and_obstacles.md",
        "Distributed MPI & GPU" => "distributed_and_gpu.md",
        "Visualization & I/O" => "visualization.md",
        "Numerical Verification" => "numerical_verification.md",
        "Physical Validations" => "physical_validations.md",
        "Computational Performance" => "performance.md",
        "API Reference" => "api.md",
    ],
    checkdocs = :exports,
    warnonly = false,
)

if get(ENV, "CI", "false") == "true"
    deploydocs(;
        repo = "github.com/LingXiaoPlasma/LingXiaoLBM.jl.git",
        target = "build",
        branch = "gh-pages",
        devbranch = "main",
        push_preview = true,
    )
end
