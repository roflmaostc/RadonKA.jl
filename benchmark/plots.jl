# Creates the figures of the documentation from the tables in `docs/src/benchmark.md` and `docs/src/developer/findings.md`,
# so the figures and the tables always show the same numbers. Requires no packages:
#     julia plots.jl

const DOCS = joinpath(@__DIR__, "..", "docs", "src")
const BLUE, GRAY, INK, MUTED = "#2a78d6", "#b4b2ab", "#191919", "#666666"

"""
    read_table(file, start)

Return the rows of the first Markdown table after the line which starts with `start`, without the header.
This line can also be the header of the table.
"""
function read_table(file, start)
    lines = readlines(joinpath(DOCS, file))
    i = findfirst(startswith(start), lines)
    isnothing(i) && error("`$start` not found in $file")
    i = findnext(startswith("|:--"), lines, i)
    rows = Iterators.takewhile(startswith("|"), Iterators.drop(lines, i))
    return [strip.(split(strip(row, '|'), '|')) for row in rows]
end

"Time in ms of an entry like `**28.6 ms**` or `1.42 s`."
function milliseconds(entry)
    value, unit = split(strip(entry, '*'))
    return parse(Float64, value) * (unit == "s" ? 1000 : unit == "ms" ? 1 : error("unknown unit $unit"))
end

escape(s) = replace(s, "&" => "&amp;", "<" => "&lt;", ">" => "&gt;")

text(x, y, s; size=13, color=INK, anchor="start", weight="normal") =
    """<text x="$x" y="$y" font-size="$size" fill="$color" text-anchor="$anchor" font-weight="$weight">$(escape(s))</text>\n"""

"Horizontal bar with round corners at its end, and its value next to it."
function bar(x, y, width, label, color; height=14)
    w = round(max(width, 4); digits=1)
    return """<path d="M$x,$y h$(round(w - 4; digits=1)) a4,4 0 0 1 4,4 v$(height - 8) a4,4 0 0 1 -4,4 H$x Z" fill="$color"/>\n""" *
           text(x + w + 6, y + height - 2.5, label; size=12)
end

axis(x, y1, y2) = """<path d="M$x,$y1 V$y2" stroke="#c9c8c3" stroke-width="1"/>\n"""

function save_svg(name, width, height, content)
    open(joinpath(DOCS, "assets", name), "w") do io
        print(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $width $height" width="$width" height="$height" font-family="Helvetica, Arial, sans-serif">\n""",
              """<rect width="$width" height="$height" fill="#ffffff"/>\n""", content, "</svg>\n")
    end
    println("docs/src/assets/", name)
end

"All libraries for the 3D volume on a GPU. The columns are the ones of the tables."
function plot_libraries()
    panels = [("Parallel beam", "### GPU, parallel beam", 4, 5, 6),
              ("Fan beam", "### GPU, fan beam", 4, 5, 6),
              ("Cone beam", "### GPU, cone beam", 2, 3, 6)]
    x1, x2, bar_width, step = 130, 470, 250, 21
    svg = text(16, 28, "Time for a volume of size (512, 512, 100) and 500 angles, NVIDIA RTX 3060"; size=15, weight="bold") *
          text(16, 48, "Shorter is better. Each geometry has its own scale."; color=MUTED) *
          text(x1, 78, "Radon transform"; weight="bold") * text(x2, 78, "Backprojection"; weight="bold")
    y = 104
    for (title, heading, forward, backward, mismatch) in panels
        # the interpolated version of TIGRE is only in the table
        rows = filter(row -> !occursin("interpolated", row[1]), read_table("benchmark.md", heading))
        scale = bar_width / maximum(row -> max(milliseconds(row[forward]), milliseconds(row[backward])), rows)
        svg *= text(16, y, title; weight="bold")
        y += 10
        svg *= axis(x1, y - 2, y + step * length(rows) - 5) * axis(x2, y - 2, y + step * length(rows) - 5)
        for row in rows
            name = first(split(row[1]))
            color = name == "RadonKA.jl" ? BLUE : GRAY
            # an entry is for example `< 0.01 %` or `6.4 %`
            approximate = parse(Float64, strip(row[mismatch], ['<', '%', ' '])) > 1
            svg *= text(x1 - 8, y + 11.5, name; anchor="end")
            svg *= bar(x1, y, scale * milliseconds(row[forward]), strip(row[forward], '*'), color)
            svg *= bar(x2, y, scale * milliseconds(row[backward]), strip(row[backward], '*') * (approximate ? " *" : ""), color)
            y += step
        end
        y += 24
    end
    svg *= text(16, y - 4, "* approximation, differs by more than 1 % from the exact adjoint of the Radon transform"; size=12, color=MUTED)
    save_svg("bench_gpu.svg", 800, y + 12, svg)
end

"Time after each step of the optimization."
function plot_steps()
    panels = [("radon, parallel beam", "| `radon`, `(512, 512, 100)`, parallel"),
              ("backproject, parallel beam", "| `backproject`, `(512, 512, 100)`, parallel"),
              ("backproject, fan beam", "| `backproject`, `(512, 512, 100)`, fan beam")]
    tables = [read_table("developer/findings.md", header) for (_, header) in panels]
    x, step = 390, 21
    scale = 330 / maximum(row -> milliseconds(row[2]), Iterators.flatten(tables))
    svg = text(16, 28, "Time after each step, (512, 512, 100) and 500 angles, NVIDIA RTX 3060"; size=15, weight="bold")
    y = 58
    for ((title, _), rows) in zip(panels, tables)
        svg *= text(16, y, title; weight="bold")
        y += 10
        svg *= axis(x, y - 2, y + step * length(rows) - 5)
        for (i, (label, time)) in enumerate(rows)
            svg *= text(x - 8, y + 11.5, replace(label, "(*)" => "*"); anchor="end", size=12)
            svg *= bar(x, y, scale * milliseconds(time), time, i == length(rows) ? BLUE : GRAY)
            y += step
        end
        y += 24
    end
    svg *= text(16, y - 4, "* measured with 96 slices"; size=12, color=MUTED)
    save_svg("bench_steps.svg", 800, y + 12, svg)
end

plot_libraries()
plot_steps()
