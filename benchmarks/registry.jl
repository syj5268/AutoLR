const BENCHMARKS_DIR = normpath(@__DIR__)

function external_benchmark_dirs()
    raw = get(ENV, "AUTOLR_BENCHMARK_PATH", "")
    sep = Sys.iswindows() ? ';' : ':'
    dirs = String[]
    for part in split(raw, sep)
        part = strip(part)
        isempty(part) && continue
        dir = normpath(abspath(expanduser(String(part))))
        isdir(dir) || error("AUTOLR_BENCHMARK_PATH lists \"$part\", which is not a folder")
        dir in dirs || push!(dirs, dir)
    end
    return dirs
end

function benchmark_model_files()
    files = String[]
    for split in sort(readdir(BENCHMARKS_DIR; join=true))
        isdir(split) || continue
        for dir in sort(readdir(split; join=true))
            model = joinpath(dir, "model.jl")
            if isfile(model)
                push!(files, model)
            end
        end
    end
    for dir in external_benchmark_dirs()
        startswith(dir, BENCHMARKS_DIR * Base.Filesystem.path_separator) && continue
        if isfile(joinpath(dir, "model.jl"))
            push!(files, joinpath(dir, "model.jl"))
            continue
        end
        for sub in sort(readdir(dir; join=true))
            model = joinpath(sub, "model.jl")
            isfile(model) && push!(files, model)
        end
    end
    return files
end

for _model_file in benchmark_model_files()
    try
        include(_model_file)
    catch err
        @warn "benchmarks/registry.jl: skipping $(_model_file)" exception = (err, catch_backtrace())
    end
end
