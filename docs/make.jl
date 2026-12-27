using RadonKA, Documenter, DocumenterCitations

bib = CitationBibliography(
    joinpath(@__DIR__, "src", "ref.bib");
    style=:numeric
)

DocMeta.setdocmeta!(RadonKA, :DocTestSetup, :(using RadonKA); recursive=true)
makedocs(modules = [RadonKA], 
         sitename = "RadonKA.jl", 
         pages = Any[
            "Home" => "index.md",
            "Quick start" => "quickstart.md",
            "Manual" => [
                "Tutorial" => "tutorial.md",
                "Geometries, Weights and Absorption" => "geometries.md",
                "Mathematical Background" => "mathematical.md",
            ],
            "Notebooks" => "notebooks.md",
            "Benchmark" => "benchmark.md",
            "Developer guide" => [
                "Overview" => "developer/overview.md",
                "How the kernels work" => "developer/algorithms.md",
                "What we learned" => "developer/findings.md",
                "Contributing" => "developer/contributing.md",
            ],
            "Function Docstrings" => "functions.md"
         ],
         warnonly=[:missing_docs],
         plugins=[bib,]
        )

deploydocs(repo = "github.com/roflmaostc/RadonKA.jl.git", devbranch="main")

