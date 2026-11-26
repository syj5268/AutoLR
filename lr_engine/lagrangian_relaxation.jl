function run_lagrangian_relaxation(config::AbstractDict)
    algorithm = lowercase(string(get(config, "algorithm", "bundle")))
    algorithm == "bundle" ||
        error("Unknown Lagrangian relaxation algorithm \"$algorithm\": only \"bundle\" is supported")
    return run_bundle_relaxation(config)
end
