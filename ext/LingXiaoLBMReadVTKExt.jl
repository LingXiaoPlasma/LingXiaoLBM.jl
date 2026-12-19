module LingXiaoLBMReadVTKExt

using LingXiaoIO: LingXiaoIO
using LingXiaoLBM: LingXiaoLBM, VTKFieldData
using LingXiaoLBM.SimulationIO: SimulationIO, _add_vec_component_aliases!
using ReadVTK: get_coordinates, get_data, get_point_data

function _load_pvtr_fields(pvtr_path::String)
    xml = read(pvtr_path, String)
    m_whole = match(r"WholeExtent=\"([^\"]+)\"", xml)
    whole_cap = m_whole === nothing ? nothing : m_whole.captures[1]
    whole_cap === nothing && throw(ArgumentError("Invalid .pvtr file (missing WholeExtent): $pvtr_path"))
    we = parse.(Int, split(strip(whole_cap)))
    length(we) == 6 || throw(ArgumentError("Invalid WholeExtent in $pvtr_path"))
    dims = (we[2] - we[1] + 1, we[4] - we[3] + 1, we[6] - we[5] + 1)
    n_spatial_dims = dims[3] > 1 ? 3 : (dims[2] > 1 ? 2 : 1)
    spatial_shape = dims[1:n_spatial_dims]

    x_glob = zeros(Float64, dims[1])
    y_glob = zeros(Float64, dims[2])
    z_glob = zeros(Float64, dims[3])
    fields = Dict{String, Array{Float64}}()
    base_dir = dirname(pvtr_path)

    for m_piece in eachmatch(r"<Piece\b([^>]*)/>", xml)
        attrs = m_piece.captures[1]
        attrs === nothing && continue
        m_src = match(r"Source=\"([^\"]+)\"", attrs)
        m_ext = match(r"Extent=\"([^\"]+)\"", attrs)
        src_cap = m_src === nothing ? nothing : m_src.captures[1]
        ext_cap = m_ext === nothing ? nothing : m_ext.captures[1]
        (src_cap === nothing || ext_cap === nothing) && continue
        pe = parse.(Int, split(strip(ext_cap)))
        rx = (pe[1] - we[1] + 1):(pe[2] - we[1] + 1)
        ry = (pe[3] - we[3] + 1):(pe[4] - we[3] + 1)
        rz = (pe[5] - we[5] + 1):(pe[6] - we[5] + 1)
        p_ranges = (rx, ry, rz)[1:n_spatial_dims]

        rel_src = replace(String(src_cap), '\\' => '/')
        piece_path = isabspath(rel_src) ? rel_src : joinpath(base_dir, rel_src)
        vtk = LingXiaoIO.read_vtk_rectilinear(piece_path)
        rc = get_coordinates(vtk)
        x_glob[rx] .= Float64.(rc[1])
        y_glob[ry] .= Float64.(rc[2])
        z_glob[rz] .= Float64.(rc[3])

        p_dims = (length(rx), length(ry), length(rz))
        p_shape = p_dims[1:n_spatial_dims]
        n_pts = prod(p_dims)
        pd = get_point_data(vtk)
        for name in keys(pd)
            raw = Float64.(get_data(pd[name]))
            if length(raw) == n_pts
                arr = get!(fields, name) do
                    zeros(Float64, spatial_shape...)
                end
                arr[p_ranges...] .= reshape(raw, p_shape...)
            elseif length(raw) == 3 * n_pts
                arr = get!(fields, name) do
                    zeros(Float64, spatial_shape..., 3)
                end
                v3 = reshape(raw, 3, p_shape...)
                perm = (ntuple(d -> d + 1, n_spatial_dims)..., 1)
                arr[p_ranges..., :] .= permutedims(v3, perm)
            end
        end
    end

    _add_vec_component_aliases!(fields, n_spatial_dims)
    return VTKFieldData((x = x_glob, y = y_glob, z = z_glob), fields)
end

"""
    load_vtk_fields(filepath::AbstractString) -> VTKFieldData

Load macroscopic fields and spatial coordinates from a `.vtr` or parallel `.pvtr` rectilinear
VTK file exported by `write_vtk_fields`.
"""
function SimulationIO._load_vtk_fields_impl(filepath::String)
    if endswith(filepath, ".pvtr")
        !isfile(filepath) && Base.systemerror(:open, true; extrainfo = "VTK file not found: $filepath")
        return _load_pvtr_fields(String(filepath))
    end
    if !isfile(filepath) && !isfile(String(filepath) * ".vtr") && isfile(String(filepath) * ".pvtr")
        return _load_pvtr_fields(String(filepath) * ".pvtr")
    end
    clean_path = endswith(filepath, ".vtr") ? String(filepath) : String(filepath) * ".vtr"
    !isfile(clean_path) && Base.systemerror(:open, true; extrainfo = "VTK file not found: $clean_path")

    vtk = LingXiaoIO.read_vtk_rectilinear(clean_path)
    raw_coords = get_coordinates(vtk)
    x = Float64.(raw_coords[1])
    y = Float64.(raw_coords[2])
    z = Float64.(raw_coords[3])
    dims = (length(x), length(y), length(z))
    n_spatial_dims = dims[3] > 1 ? 3 : (dims[2] > 1 ? 2 : 1)
    spatial_shape = dims[1:n_spatial_dims]
    n_pts = prod(dims)

    pd = get_point_data(vtk)
    fields = Dict{String, Array{Float64}}()
    for name in keys(pd)
        raw = Float64.(get_data(pd[name]))
        if length(raw) == n_pts
            fields[name] = reshape(raw, spatial_shape...)
        elseif length(raw) == 3 * n_pts
            v3 = reshape(raw, 3, spatial_shape...)
            perm = (ntuple(d -> d + 1, n_spatial_dims)..., 1)
            fields[name] = permutedims(v3, perm)
        else
            fields[name] = raw
        end
    end

    _add_vec_component_aliases!(fields, n_spatial_dims)
    return VTKFieldData((x = x, y = y, z = z), fields)
end



end # module LingXiaoLBMReadVTKExt
