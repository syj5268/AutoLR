const DEFAULT_HMETIS_CONFIG_PATH_SD = joinpath(@__DIR__, "hmetis_config.json")
const DEFAULT_BUNDLED_HMETIS_PATH_SD = joinpath(@__DIR__, "hmetis")


struct HMetisUnavailableError <: Exception
    message::String
end

Base.showerror(io::IO, err::HMetisUnavailableError) = print(io, err.message)


struct HMetisResolution
    executable::Union{Nothing, String}
    source::String
    config_path::String
end


function _normalize_hmetis_candidate_path_sd(raw::AbstractString)::String
    stripped = strip(String(raw))
    isempty(stripped) && return stripped
    return expanduser(stripped)
end


function _resolve_hmetis_candidate_sd(
    raw::Union{Nothing, AbstractString},
    source::String,
)::Union{Nothing, Tuple{String, String}}
    raw === nothing && return nothing
    candidate = _normalize_hmetis_candidate_path_sd(raw)
    isempty(candidate) && return nothing

    if occursin("/", candidate) || startswith(candidate, ".") || isabspath(candidate)
        absolute = abspath(candidate)
        isfile(absolute) || throw(HMetisUnavailableError(
            "Configured hMETIS executable from $(source) does not exist: $(absolute)"
        ))
        return (absolute, source)
    end

    resolved = Sys.which(candidate)
    resolved === nothing && throw(HMetisUnavailableError(
        "Configured hMETIS executable from $(source) was not found on PATH: $(candidate)"
    ))
    return (resolved, source)
end


function _load_hmetis_config_sd(config_path::String)::Dict{String, Any}
    if !isfile(config_path)
        return Dict{String, Any}()
    end

    parsed = JSON.parsefile(config_path)
    parsed isa AbstractDict || throw(HMetisUnavailableError(
        "Invalid hMETIS config file (expected a JSON object): $(config_path)"
    ))
    return Dict{String, Any}(string(key) => value for (key, value) in pairs(parsed))
end


function _hmetis_unavailable_message_sd(config_path::String)::String
    lines = [
        "hMETIS-backed decomposition requires an external `hmetis` executable.",
        "Configure it with one of the following methods:",
        "  1. export HMETIS_EXECUTABLE=/absolute/path/to/hmetis",
        "  2. export HMETIS_BIN=/absolute/path/to/hmetis",
        "  3. put `hmetis` on PATH",
        "  4. write {\"HMETIS_EXECUTABLE\": \"/path/to/hmetis\"} to $(config_path)",
        "Expected local config file: $(config_path)",
    ]
    if Sys.isapple()
        push!(lines,
            "On macOS, the configured path may point to a compatibility helper/wrapper executable",
        )
        push!(lines,
            "if the official hMETIS binary does not accept the newer `-seed/-ptype/-ufactor` CLI.",
        )
    end
    return join(lines, "\n")
end


function _resolve_hmetis_executable_sd(;
    requested::Union{Nothing, AbstractString} = nothing,
    config_path::Union{Nothing, AbstractString} = nothing,
)::HMetisResolution
    resolved_config_path = abspath(expanduser(String(something(config_path, DEFAULT_HMETIS_CONFIG_PATH_SD))))

    direct = _resolve_hmetis_candidate_sd(requested, "--hmetis-bin")
    direct !== nothing && return HMetisResolution(direct[1], direct[2], resolved_config_path)

    for env_name in ("HMETIS_EXECUTABLE", "HMETIS_BIN")
        env_value = get(ENV, env_name, "")
        resolved = _resolve_hmetis_candidate_sd(env_value, "ENV[$(env_name)]")
        resolved !== nothing && return HMetisResolution(resolved[1], resolved[2], resolved_config_path)
    end

    config_payload = _load_hmetis_config_sd(resolved_config_path)
    resolved = _resolve_hmetis_candidate_sd(get(config_payload, "HMETIS_EXECUTABLE", nothing), "config file $(resolved_config_path)")
    resolved !== nothing && return HMetisResolution(resolved[1], resolved[2], resolved_config_path)

    isfile(DEFAULT_BUNDLED_HMETIS_PATH_SD) && return HMetisResolution(
        abspath(DEFAULT_BUNDLED_HMETIS_PATH_SD), "lr_engine/structure_detection/algorithm/hmetis",
        resolved_config_path)

    local_bin = joinpath(homedir(), ".local", "bin", "hmetis")
    isfile(local_bin) && return HMetisResolution(abspath(local_bin), "~/.local/bin/hmetis", resolved_config_path)

    which_hmetis = Sys.which("hmetis")
    which_hmetis !== nothing && return HMetisResolution(which_hmetis, "PATH", resolved_config_path)

    return HMetisResolution(nothing, "unresolved", resolved_config_path)
end


function _require_hmetis_executable_sd(;
    requested::Union{Nothing, AbstractString} = nothing,
    config_path::Union{Nothing, AbstractString} = nothing,
)::HMetisResolution
    resolution = _resolve_hmetis_executable_sd(; requested=requested, config_path=config_path)
    resolution.executable !== nothing && return resolution
    throw(HMetisUnavailableError(_hmetis_unavailable_message_sd(resolution.config_path)))
end


function _write_hmetis_row_hypergraph_sd(
    inc::IncidenceMatrix,
    output_path::AbstractString;
    consweight::Int = 5,
    dummynodes::Float64 = 0.2,
)::NamedTuple{(:n_edges, :n_vertices, :n_dummy_vertices), Tuple{Int, Int, Int}}
    n_edges = count(!isempty, inc.vars_in_con)
    n_dummy_vertices = ceil(Int, max(0.0, dummynodes) * inc.n_variables)

    open(output_path, "w") do io
        println(io, "$(n_edges) $(inc.n_variables + n_dummy_vertices) 1")
        for con_idx in 1:inc.n_constraints
            vars = inc.vars_in_con[con_idx]
            isempty(vars) && continue
            print(io, consweight)
            for var_idx in vars
                print(io, " ", var_idx)
            end
            print(io, "\n")
        end
    end

    return (
        n_edges = n_edges,
        n_vertices = inc.n_variables,
        n_dummy_vertices = n_dummy_vertices,
    )
end


function _run_hmetis_command_sd(
    executable::AbstractString,
    hypergraph_path::AbstractString,
    nblocks::Int;
    randomseed::Int = 1,
    ptype::AbstractString = "rb",
    ufactor::Float64 = 5.0,
    verbose::Bool = false,
)::String
    cmd = `$(executable) $(hypergraph_path) $(string(nblocks)) -seed $(string(randomseed)) -ptype $(String(ptype)) -ufactor $(string(ufactor))`
    pipeline_cmd = verbose ? cmd : pipeline(cmd, stdout=devnull, stderr=devnull)

    try
        run(pipeline_cmd)
    catch err
        message = [
            "Failed to run external hMETIS executable.",
            "Command: $(cmd)",
            "Executable source must support the flag-based CLI used by GCG's hrgpartition integration.",
        ]
        if Sys.isapple()
            push!(message,
                "On macOS, configure HMETIS_EXECUTABLE to a compatibility wrapper/helper if the official hMETIS binary only supports the legacy positional CLI.",
            )
        end
        push!(message, "Underlying error: $(sprint(showerror, err))")
        throw(ErrorException(join(message, "\n")))
    end

    partition_path = string(hypergraph_path, ".part.", nblocks)
    isfile(partition_path) || throw(ErrorException(
        "hMETIS completed without producing the expected partition file: $(partition_path)"
    ))
    return partition_path
end


function _read_hmetis_partition_sd(
    partition_path::AbstractString,
    n_real_vertices::Int,
)::Vector{Int}
    assignments = Int[]
    for raw_line in eachline(partition_path)
        stripped = strip(raw_line)
        isempty(stripped) && continue
        push!(assignments, parse(Int, stripped))
    end
    length(assignments) >= n_real_vertices || throw(ErrorException(
        "Partition file $(partition_path) contains $(length(assignments)) assignments, expected at least $(n_real_vertices)."
    ))
    return assignments[1:n_real_vertices]
end


function _relaxed_constraints_from_assignments_sd(
    inc::IncidenceMatrix,
    assignments::Vector{Int},
)::Vector{Int}
    relaxed = Int[]
    for con_idx in 1:inc.n_constraints
        vars = inc.vars_in_con[con_idx]
        length(vars) <= 1 && continue
        touched_partitions = Set{Int}()
        for var_idx in vars
            1 <= var_idx <= length(assignments) || continue
            push!(touched_partitions, assignments[var_idx])
        end
        length(touched_partitions) > 1 && push!(relaxed, con_idx)
    end
    return relaxed
end


function run_hmetis(
    inc::IncidenceMatrix;
    hmetis_bin::Union{Nothing,String} = nothing,
    hmetis_config_path::Union{Nothing,String} = nothing,
    max_partitions::Int = 8,
    randomseed::Int = 1,
    ptype::String = "rb",
    ufactor::Float64 = 5.0,
    consweight::Int = 5,
    dummynodes::Float64 = 0.2,
    tidy::Bool = true,
    verbose::Bool = false,
)::Vector{Vector{Int}}
    inc.n_constraints == 0 && return Vector{Int}[]
    inc.n_variables == 0   && return Vector{Int}[]

    ptype in ("rb", "kway") || throw(ArgumentError("hMETIS ptype must be `rb` or `kway`, got: $(ptype)"))
    max_partitions >= 2 || throw(ArgumentError("hMETIS max_partitions must be at least 2"))

    resolution = _require_hmetis_executable_sd(;
        requested=hmetis_bin,
        config_path=hmetis_config_path,
    )
    executable = something(resolution.executable)

    candidates = Vector{Vector{Int}}()
    seen_borders = Set{Tuple{Vararg{Int}}}()
    max_k = max(2, min(max_partitions, inc.n_variables))

    for requested_partitions in 2:max_k
        tempdir = mktempdir(prefix="hmetis_row_")
        hypergraph_path = joinpath(tempdir, "row_hypergraph.hgr")

        try
            _write_hmetis_row_hypergraph_sd(
                inc,
                hypergraph_path;
                consweight = consweight,
                dummynodes = dummynodes,
            )
            partition_path = _run_hmetis_command_sd(
                executable,
                hypergraph_path,
                requested_partitions;
                randomseed = randomseed,
                ptype = ptype,
                ufactor = ufactor,
                verbose = verbose,
            )
            assignments = _read_hmetis_partition_sd(partition_path, inc.n_variables)
            border = sort(_relaxed_constraints_from_assignments_sd(inc, assignments))
            border_key = Tuple(border)
            border_key in seen_borders && continue
            push!(seen_borders, border_key)
            push!(candidates, border)
        finally
            if tidy
                rm(tempdir; recursive=true, force=true)
            else
                @info "hMETIS temp artifacts kept at $(tempdir)"
            end
        end
    end

    if isempty(candidates)
        @warn "hMETIS generator produced no unique candidates."
    else
        @info "hMETIS generator: $(length(candidates)) unique candidates using $(executable) [$(resolution.source)]"
    end

    return candidates
end
