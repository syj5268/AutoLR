using Logging


function _write_model(dir::String, file::String, body::String)
    path = joinpath(dir, file)
    mkpath(dirname(path))
    write(path, body)
    return path
end

_model_body(loader::String, builder::String, id::String) = """
$loader(path) = (; id="$id")
$builder(data; name_constraints=true, optimizer=nothing) = (data.id, Dict{Symbol,Vector{Any}}())
register_benchmark!("$id", $loader, $builder)
"""

@testset "paper registry: two model.jl files with the same function names" begin
    dir = mktempdir()
    tag = string(rand(UInt32); base=16)
    a, b = "tst_a_$tag", "tst_b_$tag"
    loader, builder = "load_npz_$tag", "build_model_$tag"
    file_a = _write_model(dir, "a/model.jl", _model_body(loader, builder, a))
    file_b = _write_model(dir, "b/model.jl", _model_body(loader, builder, b))

    @test_logs (:warn, r"does not contain the id") (:warn, r"does not contain the id") Base.include(Main, file_a)
    @test build_paper_model(a, "x.npz")[1] == a
    err = try
        Base.include(Main, file_b)
        nothing
    catch e
        e
    end
    @test err !== nothing
    msg = sprint(showerror, err)
    @test occursin(a, msg) && occursin(b, msg) && occursin(loader, msg)
    @test occursin("load_$(b)_npz", msg)
    for id in (a, b)
        built = try
            build_paper_model(id, "x.npz")
            nothing
        catch e
            sprint(showerror, e)
        end
        @test built !== nothing && occursin("cannot be built", built) && occursin(loader, built)
    end
end

@testset "paper registry: names that follow load_<id>_npz / build_<id>_model" begin
    dir = mktempdir()
    tag = string(rand(UInt32); base=16)
    c, d = "tst_c_$tag", "tst_d_$tag"
    file_c = _write_model(dir, "c/model.jl", _model_body("load_$(c)_npz", "build_$(c)_model", c))
    @test_logs min_level=Logging.Warn Base.include(Main, file_c)
    @test build_paper_model(c, "x.npz")[1] == c
    @test_logs min_level=Logging.Warn Base.include(Main, file_c)

    body_d = "load_$(c)_npz(path, extra) = nothing\n" * _model_body("load_$(d)_npz", "build_$(d)_model", d)
    file_d = _write_model(dir, "d/model.jl", body_d)
    @test_logs (:warn, Regex("redefined by .*d/model.jl")) Base.include(Main, file_d)
    @test build_paper_model(d, "x.npz")[1] == d
    @test_throws ErrorException build_paper_model(c, "x.npz")
    msg = try
        build_paper_model(c, "x.npz")
    catch e
        sprint(showerror, e)
    end
    @test occursin("load_$(c)_npz", msg) && occursin("cannot be built", msg)
end

@testset "the 20 paper benchmarks follow the naming convention" begin
    root = normpath(joinpath(@__DIR__, "..", "..", "benchmarks"))
    for split in ("validation", "heldout"), folder in readdir(joinpath(root, split); join=true)
        model = joinpath(folder, "model.jl")
        isfile(model) || continue
        m = match(r"register_benchmark!\(\"([^\"]+)\",\s*(\w+),\s*(\w+)\)", read(model, String))
        @test m !== nothing
        id, loader, builder = m.captures
        @test loader == "load_$(id)_npz"
        @test builder == "build_$(id)_model"
    end
end
