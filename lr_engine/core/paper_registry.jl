const PAPER_REGISTRY = Dict{String, Tuple{Function, Function}}()
const PAPER_REGISTRY_SOURCE = Dict{String, String}()
const PAPER_REGISTRY_BROKEN = Dict{String, String}()

_registry_path(path::AbstractString) = isempty(path) ? "" : normpath(abspath(path))

function _registry_where(paper_id::AbstractString)
    source = get(PAPER_REGISTRY_SOURCE, paper_id, "")
    return isempty(source) ? "benchmark \"$paper_id\"" : "benchmark \"$paper_id\" ($source)"
end

function _registry_convention(paper_id::AbstractString)
    return "name them load_$(paper_id)_npz and build_$(paper_id)_model (docs/new_formulation.md)"
end

function _registry_foreign_files(f::Function, source::AbstractString)
    isempty(source) && return String[]
    files = String[]
    for m in methods(f)
        file = _registry_path(string(m.file))
        file != source && !(file in files) && push!(files, file)
    end
    return files
end

function _registry_problem(paper_id::AbstractString)
    haskey(PAPER_REGISTRY_BROKEN, paper_id) && return PAPER_REGISTRY_BROKEN[paper_id]
    haskey(PAPER_REGISTRY, paper_id) || return nothing
    source = get(PAPER_REGISTRY_SOURCE, paper_id, "")
    for f in PAPER_REGISTRY[paper_id]
        others = _registry_foreign_files(f, source)
        isempty(others) && continue
        return "$(_registry_where(paper_id)): its function `$(nameof(f))` was redefined by " *
               "$(join(others, ", ")), which defines a function of the same name; every model.jl is " *
               "included into one Julia session, so the last definition wins. Give each benchmark its own " *
               "function names: $(_registry_convention(paper_id))."
    end
    return nothing
end

function register_benchmark!(paper_id::String, loader::Function, builder::Function)
    source = _registry_path(something(Base.source_path(nothing), ""))
    for (role, f) in (("loader", loader), ("builder", builder))
        for (other_id, functions) in PAPER_REGISTRY
            other_id == paper_id && continue
            any(g -> g === f, functions) || continue
            msg = "register_benchmark!(\"$paper_id\"): the $role `$(nameof(f))` is already registered for " *
                  "$(_registry_where(other_id)); both model.jl files define `$(nameof(f))`, so the file " *
                  "included last replaced the other's code and \"$other_id\" would build \"$paper_id\"'s " *
                  "model. Give each benchmark its own function names: $(_registry_convention(paper_id)) " *
                  "(and load_$(other_id)_npz, build_$(other_id)_model)."
            delete!(PAPER_REGISTRY, other_id)
            PAPER_REGISTRY_BROKEN[other_id] = msg
            PAPER_REGISTRY_BROKEN[paper_id] = msg
            error(msg)
        end
    end
    if !isempty(source)
        for other_id in collect(keys(PAPER_REGISTRY))
            other_id == paper_id && continue
            functions = PAPER_REGISTRY[other_id]
            any(f -> source in _registry_foreign_files(f, get(PAPER_REGISTRY_SOURCE, other_id, "")), functions) ||
                continue
            msg = _registry_problem(other_id)
            msg === nothing && continue
            delete!(PAPER_REGISTRY, other_id)
            PAPER_REGISTRY_BROKEN[other_id] = msg
            @warn msg
        end
    end
    for f in (loader, builder)
        occursin(lowercase(paper_id), lowercase(string(nameof(f)))) && continue
        @warn "register_benchmark!(\"$paper_id\"): `$(nameof(f))` does not contain the id \"$paper_id\"; another " *
              "model.jl defining the same name would silently replace it. $(uppercasefirst(_registry_convention(paper_id)))."
    end
    PAPER_REGISTRY[paper_id] = (loader, builder)
    PAPER_REGISTRY_SOURCE[paper_id] = source
    delete!(PAPER_REGISTRY_BROKEN, paper_id)
    return PAPER_REGISTRY[paper_id]
end

const register_paper! = register_benchmark!

function build_paper_model(paper_id::String, npz_path::String;
                           name_constraints::Bool=true, optimizer=nothing)
    problem = _registry_problem(paper_id)
    problem === nothing || error("Benchmark '$paper_id' cannot be built: $problem")
    if !haskey(PAPER_REGISTRY, paper_id)
        supported = join(sort(collect(keys(PAPER_REGISTRY))), ", ")
        error("Unknown paper_id '$paper_id'. Registered: $supported")
    end
    loader, builder = PAPER_REGISTRY[paper_id]
    data = loader(npz_path)
    return builder(data; name_constraints=name_constraints, optimizer=optimizer)
end
